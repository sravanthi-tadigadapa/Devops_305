import asyncio
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from groq import AsyncGroq
from pydantic import ValidationError
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    PicklePersistence,
    filters,
)

from agents.extraction_agent import ExtractionError, RequirementExtractor
from agents.requirement_agent import (
    OPTIONAL_FIELDS,
    RequirementAgent,
    choose_product_candidate,
    is_order_request,
    is_skip_answer,
    merge_updates,
    next_field,
    question_for,
)
from config import Settings
from integrations.chroma_db import ChromaKnowledgeBase
from integrations.google_sheets import GoogleSheetsStore
from models.requirements_model import OrderRequirements

logger = logging.getLogger(__name__)
ORDER_KEY = "current_order"
OPTIONAL_KEY = "completed_optional"
ORDER_ID_KEY = "order_id"
EDIT_MODE_KEY = "edit_mode"
PRODUCT_SCHEMA_KEY = "product_schema"
PRODUCT_CANDIDATES_KEY = "product_candidates"
PRODUCT_CLARIFICATION_KEY = "awaiting_product_clarification"

FIELD_LABELS = {
    "size": "size",
    "pages": "page count",
    "gsm": "GSM",
    "cover_type": "cover type",
    "ruling": "ruling",
    "specifications": "specifications",
    "customisation": "customisation",
    "printing_requirements": "printing requirements",
    "paper_type": "paper type",
    "form_parts": "number of parts",
}


def _order_from_user_data(user_data: dict) -> OrderRequirements | None:
    raw_order = user_data.get(ORDER_KEY)
    if raw_order is None:
        return None
    return OrderRequirements.model_validate(raw_order)


def _activate_product(
    user_data: dict, order: OrderRequirements, product: dict
) -> OrderRequirements:
    previous_product = user_data.get(PRODUCT_SCHEMA_KEY)
    if previous_product and previous_product.get("id") != product["id"]:
        values = order.model_dump()
        for field in (
            "size",
            "pages",
            "gsm",
            "paper_type",
            "specifications",
            "printing_requirements",
            "customisation",
            "cover_type",
            "ruling",
            "form_parts",
        ):
            values[field] = None
        order = OrderRequirements.model_validate(values)

    values = order.model_dump()
    values["product_category"] = product["category"]
    values["product_name"] = product["product_name"]
    values["verification_notes"] = product.get("verification_fields", [])
    order = OrderRequirements.model_validate(values)
    user_data[PRODUCT_SCHEMA_KEY] = {
        key: product.get(key)
        for key in (
            "id",
            "category",
            "product_name",
            "required_fields",
            "verification_fields",
            "published_options",
            "source_url",
            "aliases",
        )
    }
    user_data.pop(PRODUCT_CANDIDATES_KEY, None)
    user_data.pop(PRODUCT_CLARIFICATION_KEY, None)
    user_data[EDIT_MODE_KEY] = False
    _save_order(user_data, order)
    return order


def _product_choices(candidates: list[dict]) -> str:
    if not candidates:
        return (
            "I couldn’t confidently match that to a product on the website. "
            "Please clarify the product name or category. For a product not shown "
            "in the catalogue, reply “custom product: name” and I’ll flag it for "
            "the Yash Graphix team to verify."
        )
    lines = [
        "I found a few possible products. Which one do you mean? "
        "Reply with a number or product name:"
    ]
    lines.extend(
        f"{index}. {product['product_name']} ({product['category']})"
        for index, product in enumerate(candidates, start=1)
    )
    return "\n".join(lines)


def _unlisted_product_from_message(message: str, category: str | None) -> dict | None:
    prefix = "custom product:"
    if not message.strip().casefold().startswith(prefix):
        return None
    product_name = message.strip()[len(prefix) :].strip()
    if not product_name:
        return None
    return {
        "id": "unlisted-customer-product",
        "category": category or "Other product",
        "product_name": product_name,
        "required_fields": ["specifications"],
        "verification_fields": ["specifications"],
        "published_options": {},
        "source_url": None,
        "aliases": [],
    }


async def _start_product_selection(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    order: OrderRequirements,
    query: str,
) -> None:
    knowledge: ChromaKnowledgeBase = context.application.bot_data["knowledge_base"]
    candidates = await asyncio.to_thread(
        knowledge.find_products, query, order.product_category
    )
    product = choose_product_candidate(query, candidates)
    if product:
        order = _activate_product(context.user_data, order, product)
        context.user_data[OPTIONAL_KEY] = context.user_data.get(OPTIONAL_KEY, [])
        await _ask_next_or_confirm(update, context, order)
        return

    if order.product_category:
        choices = candidates[:4]
    else:
        choices = [
            item for item in candidates[:4] if item.get("distance", 1.0) <= 0.75
        ]
    context.user_data[PRODUCT_CANDIDATES_KEY] = choices
    context.user_data[PRODUCT_CLARIFICATION_KEY] = True
    values = order.model_dump()
    values["product_name"] = None
    order = OrderRequirements.model_validate(values)
    _save_order(context.user_data, order)
    await update.effective_message.reply_text(_product_choices(choices))


async def _continue_product_selection(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    message_text: str,
) -> None:
    user_data = context.user_data
    order = _order_from_user_data(user_data)
    if order is None:
        user_data.pop(PRODUCT_CLARIFICATION_KEY, None)
        return

    product = _unlisted_product_from_message(message_text, order.product_category)
    if product:
        order = _activate_product(user_data, order, product)
        user_data[OPTIONAL_KEY] = user_data.get(OPTIONAL_KEY, [])
        await _ask_next_or_confirm(update, context, order)
        return

    candidates = user_data.get(PRODUCT_CANDIDATES_KEY, [])
    product = None
    cleaned = message_text.strip()
    if cleaned.isdigit():
        position = int(cleaned) - 1
        if 0 <= position < len(candidates):
            product = candidates[position]
    if product is None:
        product = choose_product_candidate(cleaned, candidates)
    if product is None:
        knowledge: ChromaKnowledgeBase = context.application.bot_data["knowledge_base"]
        refreshed = await asyncio.to_thread(
            knowledge.find_products, cleaned, order.product_category
        )
        product = choose_product_candidate(cleaned, refreshed)
        if product is None:
            if order.product_category:
                candidates = refreshed[:4]
            else:
                candidates = [
                    item
                    for item in refreshed[:4]
                    if item.get("distance", 1.0) <= 0.75
                ]
            user_data[PRODUCT_CANDIDATES_KEY] = candidates
            await update.effective_message.reply_text(_product_choices(candidates))
            return

    order = _activate_product(user_data, order, product)
    user_data[OPTIONAL_KEY] = user_data.get(OPTIONAL_KEY, [])
    await _ask_next_or_confirm(update, context, order)


def _save_order(user_data: dict, order: OrderRequirements) -> None:
    user_data[ORDER_KEY] = order.model_dump(mode="json")


def _summary(
    order: OrderRequirements, order_id: str, product: dict | None = None
) -> str:
    lines = [
        "YASH GRAPHIX – ORDER REQUIREMENTS",
        f"Reference: {order_id}",
        "",
        f"Customer: {order.customer_name}",
        f"Phone: {order.phone_number}",
        f"Product Category: {order.product_category}",
        f"Product: {order.product_name}",
    ]
    displayed_fields = (
        ("Specifications", order.specifications),
        ("Paper Type", order.paper_type),
        ("Size", order.size),
        ("GSM", f"{order.gsm} GSM" if order.gsm else None),
        ("Pages", str(order.pages) if order.pages else None),
        ("Printing Requirements", order.printing_requirements),
        ("Customisation", order.customisation),
        ("Cover Type", order.cover_type),
        ("Ruling", order.ruling),
        ("Form Parts", order.form_parts),
        ("Quantity", str(order.quantity) if order.quantity else None),
        ("Delivery Location", order.delivery_location),
        ("Expected Delivery Date", order.expected_delivery_date),
        ("Additional Instructions", order.additional_instructions),
    )
    lines.extend(f"{label}: {value}" for label, value in displayed_fields if value)
    if product and product.get("source_url"):
        lines.extend(["", f"Product information: {product['source_url']}"])
    if order.verification_notes:
        labels = [
            FIELD_LABELS.get(field, field.replace("_", " "))
            for field in order.verification_notes
        ]
        lines.extend(
            [
                "",
                "Yash Graphix team to verify: " + ", ".join(labels),
            ]
        )
    lines.extend(["", "Is all the above information correct?"])
    return "\n".join(lines)


def _confirmation_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "Confirm Requirements", callback_data="requirements:confirm"
                ),
                InlineKeyboardButton(
                    "Edit Requirements", callback_data="requirements:edit"
                ),
            ]
        ]
    )


async def _ask_next_or_confirm(
    update: Update, context: ContextTypes.DEFAULT_TYPE, order: OrderRequirements
) -> None:
    user_data = context.user_data
    completed_optional = set(user_data.get(OPTIONAL_KEY, []))
    product = user_data.get(PRODUCT_SCHEMA_KEY)
    product_fields = product.get("required_fields") if product else None
    field = next_field(order, completed_optional, product_fields)
    if field is not None:
        user_data["focus_field"] = field
        _save_order(user_data, order)
        await update.effective_message.reply_text(question_for(field, product))
        return

    order_id = user_data.get(ORDER_ID_KEY)
    if not order_id:
        order_id = f"YG-{datetime.now(timezone.utc):%Y%m%d}-{uuid.uuid4().hex[:8].upper()}"
        user_data[ORDER_ID_KEY] = order_id
    order = order.model_copy(update={"status": "awaiting_confirmation"})
    user_data.pop("focus_field", None)
    user_data[EDIT_MODE_KEY] = False
    _save_order(user_data, order)
    await update.effective_message.reply_text(
        _summary(order, order_id, product),
        reply_markup=_confirmation_keyboard(),
    )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "Welcome to Yash Graphix! I can help collect your product and printing "
        "requirements. Describe what you need, or use /neworder to start. "
        "I’ll ask a few relevant questions and show you a summary before anything "
        "is submitted."
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "I can answer product questions using the available Yash Graphix knowledge "
        "base and collect order requirements, one question at a time.\n\n"
        "/neworder — start a new order\n"
        "/cancel — cancel your current collection\n"
        "/status — learn how to ask the Yash Graphix team about an existing order\n"
        "/help — show these instructions"
    )


async def new_order(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    context.user_data.clear()
    order = OrderRequirements()
    _save_order(context.user_data, order)
    await update.effective_message.reply_text(
        "Let’s get your requirements together. What product would you like?"
    )
    context.user_data["focus_field"] = "product_category"


async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    context.user_data.clear()
    await update.effective_message.reply_text(
        "Your current requirement collection has been cancelled. "
        "Nothing was submitted. Use /neworder whenever you’re ready."
    )


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "I can record confirmed requirements, but this bot does not have access to "
        "live production or delivery status. Please contact the Yash Graphix team "
        "directly and share your order reference."
    )


async def _answer_product_question(
    update: Update,
    question: str,
    knowledge: ChromaKnowledgeBase,
    groq_client: AsyncGroq,
    model: str,
) -> None:
    matches = knowledge.retrieve(question)
    if not matches:
        await update.effective_message.reply_text(
            "I don’t have that information in my available product details. "
            "The Yash Graphix team can clarify it for you."
        )
        return
    context_text = "\n\n".join(
        f"{item['text']}\nSource: {item['source']}" for item in matches
    )
    try:
        response = await groq_client.chat.completions.create(
            model=model,
            temperature=0.1,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer the customer's question as a professional Yash Graphix "
                        "support employee using only the supplied knowledge snippets. "
                        "Do not infer prices, stock, specifications, delivery dates, or "
                        "promises. If the snippets do not answer the question, say the "
                        "team will clarify it."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Knowledge snippets:\n{context_text}\n\nQuestion: {question}",
                },
            ],
        )
        answer = response.choices[0].message.content
        if not answer:
            raise RuntimeError("Groq returned an empty answer.")
        await update.effective_message.reply_text(answer)
    except Exception:
        logger.exception("Could not answer product question using Groq")
        await update.effective_message.reply_text(
            "I’m unable to look that up right now. Please try again shortly, or "
            "contact the Yash Graphix team for clarification."
        )


def _looks_like_product_question(message: str) -> bool:
    normalized = message.strip().casefold()
    return normalized.endswith("?") or normalized.startswith(
        ("what ", "which ", "how ", "does ", "do you ", "can you ", "is ")
    )


async def handle_text(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    message = update.effective_message
    if message is None or not message.text:
        return
    user_data = context.user_data
    try:
        order = _order_from_user_data(user_data)
    except ValidationError:
        logger.exception("Persisted order state was invalid for Telegram user")
        await message.reply_text(
            "I couldn’t read the saved requirements. Your current collection is "
            "still available; please use /neworder to start a fresh one if needed."
        )
        return

    if user_data.get(PRODUCT_CLARIFICATION_KEY):
        await _continue_product_selection(update, context, message.text)
        return

    if order is None:
        if message.text.strip().casefold() in {
            "hi",
            "hello",
            "hey",
            "good morning",
            "good afternoon",
            "good evening",
        }:
            await message.reply_text(
                "Hello! Welcome to Yash Graphix. What product or service can I help "
                "you with today?"
            )
            return
        if _looks_like_product_question(message.text):
            await _answer_product_question(
                update,
                message.text,
                context.application.bot_data["knowledge_base"],
                context.application.bot_data["groq_client"],
                context.application.bot_data["groq_model"],
            )
            return
        candidate = OrderRequirements()
        try:
            updated = await context.application.bot_data["requirement_agent"].update(
                message.text, candidate, None
            )
        except (ExtractionError, ValidationError):
            logger.exception("Could not understand the incoming customer message")
            await message.reply_text(
                "I’m having trouble understanding that message right now. "
                "Please try again, or use /neworder to describe an order."
            )
            return
        if is_order_request(updated):
            order = updated
            _save_order(user_data, order)
            user_data[OPTIONAL_KEY] = []
            user_data[EDIT_MODE_KEY] = False
            await _start_product_selection(update, context, order, message.text)
            return
        await _answer_product_question(
            update,
            message.text,
            context.application.bot_data["knowledge_base"],
            context.application.bot_data["groq_client"],
            context.application.bot_data["groq_model"],
        )
        return

    if (
        order.status == "collecting"
        and not user_data.get(PRODUCT_SCHEMA_KEY)
        and not user_data.get(EDIT_MODE_KEY)
        and user_data.get("focus_field") in {"product_category", "product_name"}
    ):
        try:
            order = await context.application.bot_data["requirement_agent"].update(
                message.text, order, user_data.get("focus_field")
            )
        except (ExtractionError, ValidationError):
            logger.warning("Could not identify product from customer's reply")
            await message.reply_text(
                "I couldn’t identify the product yet. Please describe the product "
                "name or category again."
            )
            return
        _save_order(user_data, order)
        if order.product_category or order.product_name:
            await _start_product_selection(update, context, order, message.text)
            return
        await message.reply_text(question_for("product_category"))
        return

    if order.status == "awaiting_confirmation":
        await message.reply_text(
            "Please choose Confirm Requirements or Edit Requirements using the "
            "buttons below. Nothing is saved until you confirm."
        )
        return
    if order.status == "confirmed":
        await message.reply_text(
            "This order has already been submitted. Use /neworder to collect another."
        )
        return

    focus_field = user_data.get("focus_field")
    edit_mode = bool(user_data.get(EDIT_MODE_KEY))
    previous_values = order.model_dump()
    previous_product_name = order.product_name
    previous_category = order.product_category
    if focus_field in OPTIONAL_FIELDS and is_skip_answer(message.text):
        user_data[OPTIONAL_KEY] = sorted(
            set(user_data.get(OPTIONAL_KEY, [])) | {focus_field}
        )
        skip_value = (
            "No preference"
            if focus_field == "expected_delivery_date"
            else "None"
        )
        order = merge_updates(order, {focus_field: skip_value})
    else:
        try:
            order = await context.application.bot_data["requirement_agent"].update(
                message.text, order, None if edit_mode else focus_field
            )
        except (ExtractionError, ValidationError):
            logger.exception("Could not apply customer requirement update")
            if edit_mode:
                await message.reply_text(
                    "I couldn’t validate that change. Please state the field and its "
                    "new value, for example: “quantity 300”."
                )
            else:
                await message.reply_text(
                    "I couldn’t validate that answer. "
                    + question_for(focus_field)
                )
            return

    _save_order(user_data, order)
    if edit_mode:
        changed = order.model_dump() != previous_values
        if not changed:
            await message.reply_text(
                "I didn’t detect a change. Please tell me which requirement to edit "
                "and its new value, such as “size A4” or “quantity 300”."
            )
            return
        if (
            order.product_name != previous_product_name
            or order.product_category != previous_category
        ):
            await _start_product_selection(update, context, order, message.text)
            return
        user_data[EDIT_MODE_KEY] = False
        user_data[OPTIONAL_KEY] = list(OPTIONAL_FIELDS)
    await _ask_next_or_confirm(update, context, order)


async def handle_confirmation(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    query = update.callback_query
    await query.answer()
    order = _order_from_user_data(context.user_data)
    if order is None:
        await query.edit_message_text(
            "There is no active order to confirm. Use /neworder to start again."
        )
        return

    if query.data == "requirements:edit":
        if order.status != "awaiting_confirmation":
            await query.edit_message_text("This confirmation is no longer active.")
            return
        order = order.model_copy(update={"status": "collecting"})
        _save_order(context.user_data, order)
        context.user_data[EDIT_MODE_KEY] = True
        context.user_data.pop("focus_field", None)
        await query.message.reply_text(
            "What would you like to change? Please include the field and its new "
            "value, for example: “quantity 300” or “delivery location Kakinada”."
        )
        return

    if query.data != "requirements:confirm":
        return
    if order.status == "confirmed":
        await query.edit_message_text(
            f"Order {context.user_data.get(ORDER_ID_KEY)} was already submitted."
        )
        return
    if order.status != "awaiting_confirmation":
        await query.edit_message_text("This order is not ready for confirmation.")
        return

    product = context.user_data.get(PRODUCT_SCHEMA_KEY)
    missing_field = next_field(
        order,
        set(context.user_data.get(OPTIONAL_KEY, [])),
        product.get("required_fields") if product else None,
    )
    if missing_field is not None:
        order = order.model_copy(update={"status": "collecting"})
        _save_order(context.user_data, order)
        context.user_data["focus_field"] = missing_field
        await query.edit_message_text(
            "Some requirements are still missing, so nothing was submitted."
        )
        await query.message.reply_text(question_for(missing_field))
        return

    store: GoogleSheetsStore = context.application.bot_data["sheets_store"]
    order_id = context.user_data.get(ORDER_ID_KEY)
    if not order_id:
        await query.message.reply_text(
            "I can’t find the order reference. Please use /neworder to restart."
        )
        return
    try:
        saved = await asyncio.to_thread(
            store.save_confirmed_order,
            order_id,
            datetime.now(timezone.utc).isoformat(),
            query.from_user.id,
            order,
        )
        order = order.model_copy(update={"status": "confirmed"})
        _save_order(context.user_data, order)
        await query.edit_message_text(
            (
                f"Thank you. Your requirements have been submitted. "
                f"Order reference: {order_id}."
                if saved
                else f"Order {order_id} was already submitted; no duplicate was added."
            )
        )
    except Exception:
        logger.exception("Confirmed order could not be saved")
        await query.message.reply_text(
            "I couldn’t save your order because the Google Sheets connection failed. "
            "Your confirmation is retained; please try the Confirm Requirements "
            "button again later or contact the Yash Graphix team."
        )


async def error_handler(
    update: object, context: ContextTypes.DEFAULT_TYPE
) -> None:
    logger.error(
        "Unhandled Telegram bot error (%s)",
        type(context.error).__name__ if context.error else "unknown",
    )
    if isinstance(update, Update) and update.effective_message:
        await update.effective_message.reply_text(
            "Something went wrong while handling that message. Your order details "
            "have not been submitted unless you saw a submission confirmation."
        )


def create_application(settings: Settings) -> Application:
    root = Path(__file__).resolve().parents[1]
    client = AsyncGroq(api_key=settings.groq_api_key)
    extractor = RequirementExtractor(client, settings.groq_model)
    knowledge = ChromaKnowledgeBase(
        settings.chroma_persist_directory,
        root / "knowledge_base" / "product_catalogue.json",
    )
    knowledge.initialize()
    sheets_store = GoogleSheetsStore(
        settings.google_sheet_id, settings.google_service_account_file
    )
    settings.persistence_file.parent.mkdir(parents=True, exist_ok=True)
    persistence = PicklePersistence(filepath=str(settings.persistence_file))
    application = (
        ApplicationBuilder()
        .token(settings.telegram_bot_token)
        .persistence(persistence)
        .build()
    )
    application.bot_data.update(
        {
            "groq_client": client,
            "groq_model": settings.groq_model,
            "requirement_agent": RequirementAgent(extractor),
            "knowledge_base": knowledge,
            "sheets_store": sheets_store,
        }
    )
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("neworder", new_order))
    application.add_handler(CommandHandler("cancel", cancel))
    application.add_handler(CommandHandler("status", status_command))
    application.add_handler(
        CallbackQueryHandler(handle_confirmation, pattern=r"^requirements:")
    )
    application.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text)
    )
    application.add_error_handler(error_handler)
    return application
