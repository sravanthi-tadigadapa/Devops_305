import asyncio
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from agents.requirement_agent import RequirementAgent
from agents.requirement_agent import (
    is_skip_answer,
    merge_updates,
    next_field,
    choose_product_candidate,
    question_for,
    required_fields_for,
)
from integrations.google_sheets import GoogleSheetsStore
from integrations.telegram_bot import (
    EDIT_MODE_KEY,
    ORDER_ID_KEY,
    ORDER_KEY,
    OPTIONAL_KEY,
    PRODUCT_SCHEMA_KEY,
    handle_confirmation,
    handle_text,
)
from models.requirements_model import OrderRequirements
from main import SecretRedactionFilter


def test_notebook_flow_requires_pages_but_packaging_does_not() -> None:
    assert "pages" in required_fields_for("Books and notebooks")
    assert "pages" in required_fields_for("Exercise notebook")
    assert "pages" not in required_fields_for("Packaging products")
    assert "specifications" in required_fields_for("Packaging products")


def test_product_schema_drives_relevant_fields_and_published_choices() -> None:
    order = OrderRequirements(
        customer_name="Ravi",
        phone_number="+919876543210",
        product_category="Books",
        product_name="Exercise Notebook",
    )
    product_fields = ["pages", "ruling"]

    assert next_field(order, set(), product_fields) == "pages"
    assert "72" in question_for(
        "pages",
        {
            "published_options": {"pages": ["72", "152"]},
            "verification_fields": [],
        },
    )
    assert "verify" in question_for(
        "gsm",
        {"published_options": {}, "verification_fields": ["gsm"]},
    ).casefold()


def test_product_match_requires_clarification_for_ambiguous_names() -> None:
    exercise = {
        "id": "exercise",
        "product_name": "Exercise Notebook",
        "aliases": ["exercise notebook", "notebook"],
        "distance": 0.1,
    }
    spiral = {
        "id": "spiral",
        "product_name": "Spiral Pad",
        "aliases": ["notebook"],
        "distance": 0.12,
    }

    assert choose_product_candidate("I need an exercise notebook", [exercise, spiral]) is exercise
    assert choose_product_candidate("I need a notebook", [exercise, spiral]) is None


def test_website_catalogue_records_products_with_source_and_valid_fields() -> None:
    catalogue_path = (
        Path(__file__).resolve().parents[1]
        / "knowledge_base"
        / "product_catalogue.json"
    )
    records = json.loads(catalogue_path.read_text(encoding="utf-8"))
    products = [record for record in records if record["record_type"] == "product"]
    model_fields = set(OrderRequirements.model_fields)

    assert len(products) >= 30
    assert all(product["source_url"].startswith("https://bangstationery.in/") for product in products)
    assert all(
        set(product["required_fields"]) <= model_fields
        for product in products
    )
    assert all(
        set(product.get("verification_fields", []))
        <= set(product["required_fields"])
        for product in products
    )
    assert all(
        set(product.get("published_options", {})) <= model_fields
        for product in products
    )


def test_secret_redaction_filter_hides_configured_and_token_shaped_values(
    monkeypatch,
) -> None:
    secret = "123456789:abcdefghijklmnopqrstuvwxyzABCDEF"
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", secret)
    record = logging.LogRecord(
        "test",
        logging.ERROR,
        __file__,
        1,
        "Telegram rejected token %s",
        (secret,),
        None,
    )

    SecretRedactionFilter().filter(record)

    assert secret not in record.getMessage()
    assert "[REDACTED]" in record.getMessage()


def test_merge_keeps_known_answers_when_new_extraction_is_empty() -> None:
    current = OrderRequirements(product_name="Exercise notebook", quantity=500)

    updated = merge_updates(current, {"quantity": None, "size": "A4"})

    assert updated.product_name == "Exercise notebook"
    assert updated.quantity == 500
    assert updated.size == "A4"


def test_category_edit_clears_stale_product_specific_answers() -> None:
    class FakeExtractor:
        async def extract_update(self, message, current, focus_field):
            return {"product_category": "Packaging products"}

    order = OrderRequirements(
        product_category="Books and notebooks",
        pages=200,
        size="A4",
        product_name="Notebook",
    )

    updated = asyncio.run(
        RequirementAgent(FakeExtractor()).update("change category", order, None)
    )

    assert updated.product_category == "Packaging products"
    assert updated.pages is None
    assert updated.size is None
    assert updated.product_name == "Notebook"


def test_invalid_phone_and_nonpositive_quantity_are_rejected() -> None:
    with pytest.raises(ValidationError):
        OrderRequirements(phone_number="12")
    with pytest.raises(ValidationError):
        OrderRequirements(quantity=0)


def test_optional_questions_are_not_repeated_after_skip() -> None:
    order = OrderRequirements(
        customer_name="Ravi",
        phone_number="+919876543210",
        product_category="Packaging products",
        product_name="Printed carton",
        specifications="Carton packaging",
        printing_requirements="One colour",
        customisation="Logo",
        quantity=100,
        delivery_location="Rajahmundry",
    )

    assert next_field(order, set()) == "expected_delivery_date"
    assert next_field(order, {"expected_delivery_date"}) == "additional_instructions"
    assert next_field(order, {"expected_delivery_date", "additional_instructions"}) is None
    assert is_skip_answer("No preference")


def test_telegram_message_updates_order_and_asks_next_question() -> None:
    class FakeRequirementAgent:
        async def update(self, message, order, focus_field):
            return order.model_copy(
                update={
                    "product_category": "Books",
                    "product_name": "Exercise Notebook",
                }
            )

    product = {
        "id": "exercise",
        "category": "Books",
        "product_name": "Exercise Notebook",
        "aliases": ["exercise notebook"],
        "required_fields": ["pages"],
        "verification_fields": [],
        "published_options": {"pages": ["72", "152"]},
        "source_url": "https://bangstationery.in/exercise.html",
        "distance": 0.1,
    }

    class FakeKnowledge:
        def find_products(self, query, category):
            return [product]

    message = SimpleNamespace(
        text="exercise notebook",
        reply_text=AsyncMock(),
    )
    update = SimpleNamespace(effective_message=message)
    user_data = {
        ORDER_KEY: OrderRequirements().model_dump(mode="json"),
        "focus_field": "product_category",
        "completed_optional": [],
    }
    context = SimpleNamespace(
        user_data=user_data,
        application=SimpleNamespace(
            bot_data={
                "requirement_agent": FakeRequirementAgent(),
                "knowledge_base": FakeKnowledge(),
            }
        ),
    )

    asyncio.run(handle_text(update, context))

    assert user_data[ORDER_KEY]["product_category"] == "Books"
    assert user_data[ORDER_KEY]["product_name"] == "Exercise Notebook"
    assert user_data["focus_field"] == "customer_name"
    message.reply_text.assert_awaited_once_with("May I have your name for the order?")


def test_neworder_reply_identifies_product_and_uses_its_schema() -> None:
    class FakeRequirementAgent:
        async def update(self, message, order, focus_field):
            return order.model_copy(
                update={
                    "product_category": "Books",
                    "product_name": "Exercise Notebook",
                    "size": "A4",
                    "pages": 200,
                    "quantity": 100,
                }
            )

    product = {
        "id": "exercise-notebook",
        "record_type": "product",
        "category": "Books",
        "product_name": "Exercise Notebook",
        "aliases": ["exercise notebook"],
        "description": "Exercise books.",
        "required_fields": ["size", "pages", "gsm", "cover_type", "ruling"],
        "verification_fields": [],
        "published_options": {"gsm": ["54", "58"], "cover_type": ["Duplex"]},
        "source_url": "https://bangstationery.in/exercise.html",
        "distance": 0.1,
    }

    class FakeKnowledge:
        def find_products(self, query, category):
            return [product]

    message = SimpleNamespace(
        text="I want an exercise notebook, A4, 200 pages, 100 copies",
        reply_text=AsyncMock(),
    )
    user_data = {
        ORDER_KEY: OrderRequirements().model_dump(mode="json"),
        "focus_field": "product_category",
        OPTIONAL_KEY: [],
    }
    context = SimpleNamespace(
        user_data=user_data,
        application=SimpleNamespace(
            bot_data={
                "requirement_agent": FakeRequirementAgent(),
                "knowledge_base": FakeKnowledge(),
            }
        ),
    )

    asyncio.run(handle_text(SimpleNamespace(effective_message=message), context))

    order = OrderRequirements.model_validate(user_data[ORDER_KEY])
    assert order.product_name == "Exercise Notebook"
    assert user_data[PRODUCT_SCHEMA_KEY]["required_fields"] == product["required_fields"]
    message.reply_text.assert_awaited_once_with("May I have your name for the order?")


def test_confirm_callback_saves_once_and_edit_callback_reopens_order() -> None:
    class FakeSheetsStore:
        def __init__(self):
            self.saved_ids = set()
            self.calls = 0

        def save_confirmed_order(self, order_id, timestamp, user_id, order):
            self.calls += 1
            if order_id in self.saved_ids:
                return False
            self.saved_ids.add(order_id)
            return True

    async def invoke(data, context):
        query = SimpleNamespace(
            data=data,
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
            message=SimpleNamespace(reply_text=AsyncMock()),
            from_user=SimpleNamespace(id=123),
        )
        await handle_confirmation(
            SimpleNamespace(callback_query=query),
            context,
        )
        return query

    order = OrderRequirements(
        customer_name="Ravi",
        phone_number="+919876543210",
        product_category="Packaging products",
        product_name="Printed carton",
        specifications="Carton packaging",
        printing_requirements="One colour",
        customisation="Logo",
        quantity=100,
        delivery_location="Rajahmundry",
        expected_delivery_date="No preference",
        additional_instructions="None",
        status="awaiting_confirmation",
    )
    store = FakeSheetsStore()
    user_data = {
        ORDER_KEY: order.model_dump(mode="json"),
        ORDER_ID_KEY: "YG-20261204-ABC12345",
        OPTIONAL_KEY: ["expected_delivery_date", "additional_instructions"],
    }
    context = SimpleNamespace(
        user_data=user_data,
        application=SimpleNamespace(bot_data={"sheets_store": store}),
    )

    confirm = asyncio.run(invoke("requirements:confirm", context))
    duplicate = asyncio.run(invoke("requirements:confirm", context))
    assert user_data[ORDER_KEY]["status"] == "confirmed"
    assert store.calls == 1
    confirm.edit_message_text.assert_awaited_once()
    duplicate.edit_message_text.assert_awaited_once()

    user_data[ORDER_KEY] = order.model_dump(mode="json")
    edit = asyncio.run(invoke("requirements:edit", context))
    assert user_data[ORDER_KEY]["status"] == "collecting"
    assert user_data[EDIT_MODE_KEY] is True
    edit.message.reply_text.assert_awaited_once()


def test_google_sheets_store_prevents_duplicate_order_rows() -> None:
    class FakeWorksheet:
        def __init__(self):
            self.order_ids = set()
            self.rows = []

        def find(self, order_id, in_column):
            return order_id if order_id in self.order_ids else None

        def append_row(self, row, value_input_option):
            self.rows.append(row)
            self.order_ids.add(row[0])

    store = GoogleSheetsStore("sheet-id", Path("unused.json"))
    store._worksheet = FakeWorksheet()
    order = OrderRequirements()

    first = store.save_confirmed_order("YG-ORDER-1", "timestamp", 123, order)
    second = store.save_confirmed_order("YG-ORDER-1", "timestamp", 123, order)

    assert first is True
    assert second is False
    assert len(store._worksheet.rows) == 1
