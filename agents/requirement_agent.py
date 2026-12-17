import re
from typing import Any

from agents.extraction_agent import RequirementExtractor
from models.requirements_model import OrderRequirements

BASE_REQUIRED_FIELDS = (
    "customer_name",
    "phone_number",
    "product_category",
    "product_name",
)

CATEGORY_FIELDS = {
    "books and notebooks": (
        "size",
        "pages",
        "paper_type",
        "printing_requirements",
        "customisation",
    ),
    "writing and scribbling pads": (
        "size",
        "pages",
        "paper_type",
        "printing_requirements",
    ),
    "computer stationery": (
        "specifications",
        "size",
        "paper_type",
        "printing_requirements",
    ),
    "printing paper and speciality paper": ("size", "paper_type", "gsm"),
    "printed materials": (
        "specifications",
        "size",
        "printing_requirements",
        "customisation",
    ),
    "packaging products": (
        "specifications",
        "printing_requirements",
        "customisation",
    ),
}

FIELD_QUESTIONS = {
    "customer_name": "May I have your name for the order?",
    "phone_number": "What phone number should our team use to contact you?",
    "product_category": (
        "Which type of product do you need? You can describe it in your own words."
    ),
    "product_name": "What specific product do you need?",
    "specifications": "What key product specifications should we note?",
    "size": "What size do you require?",
    "paper_type": "What paper type or stock do you require?",
    "gsm": "What GSM do you require?",
    "pages": "How many pages should each item have?",
    "printing_requirements": "What printing do you need, if any?",
    "customisation": "Do you need customisation, such as a logo or special design?",
    "quantity": "What quantity do you need?",
    "delivery_location": "Where should the order be delivered?",
    "expected_delivery_date": (
        "Do you have an expected delivery date? Reply “no preference” if not."
    ),
    "additional_instructions": (
        "Would you like to add any other instructions? Reply “none” if not."
    ),
}

OPTIONAL_FIELDS = ("expected_delivery_date", "additional_instructions")


def required_fields_for(
    category: str | None,
    product_required_fields: list[str] | tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    if product_required_fields is not None:
        product_fields = tuple(
            field
            for field in product_required_fields
            if field not in BASE_REQUIRED_FIELDS
            and field not in {"quantity", "delivery_location"}
        )
        return BASE_REQUIRED_FIELDS + product_fields + (
            "quantity",
            "delivery_location",
        )
    if not category:
        return BASE_REQUIRED_FIELDS
    normalized = category.strip().casefold()
    category_fields = CATEGORY_FIELDS.get(normalized)
    if category_fields is None:
        category_matches = (
            (("book", "notebook", "exercise"), "books and notebooks"),
            (("writing pad", "scribbling", "writing"), "writing and scribbling pads"),
            (("computer stationery", "continuous", "dot matrix"), "computer stationery"),
            (("speciality paper", "specialty paper", "printing paper"), "printing paper and speciality paper"),
            (("printed material", "brochure", "flyer", "poster"), "printed materials"),
            (("packaging", "carton", "box", "wrapper"), "packaging products"),
        )
        for terms, known_category in category_matches:
            if any(term in normalized for term in terms):
                category_fields = CATEGORY_FIELDS[known_category]
                break
    if category_fields is None:
        category_fields = ("specifications",)
    return BASE_REQUIRED_FIELDS + category_fields + (
        "quantity",
        "delivery_location",
    )


def next_field(
    order: OrderRequirements,
    completed_optional: set[str],
    product_required_fields: list[str] | tuple[str, ...] | None = None,
) -> str | None:
    for field in required_fields_for(order.product_category, product_required_fields):
        value = getattr(order, field)
        if value is None or value == "":
            return field
    for field in OPTIONAL_FIELDS:
        if field not in completed_optional:
            return field
    return None


def merge_updates(
    current: OrderRequirements, updates: dict[str, Any]
) -> OrderRequirements:
    values = current.model_dump()
    for field, value in updates.items():
        if value is not None and value != "":
            values[field] = value
    return OrderRequirements.model_validate(values)


def is_skip_answer(message: str) -> bool:
    return message.strip().casefold() in {
        "no",
        "none",
        "no preference",
        "not applicable",
        "skip",
        "n/a",
    }


class RequirementAgent:
    def __init__(self, extractor: RequirementExtractor) -> None:
        self.extractor = extractor

    async def update(
        self,
        message: str,
        order: OrderRequirements,
        focus_field: str | None,
    ) -> OrderRequirements:
        updates = await self.extractor.extract_update(message, order, focus_field)
        new_category = updates.get("product_category")
        category_changed = (
            isinstance(new_category, str)
            and new_category.strip().casefold()
            != (order.product_category or "").strip().casefold()
        )
        if category_changed:
            for field in (
                "specifications",
                "size",
                "paper_type",
                "gsm",
                "pages",
                "printing_requirements",
                "customisation",
                "cover_type",
                "ruling",
                "form_parts",
            ):
                updates.setdefault(field, None)
            values = order.model_dump()
            for field in (
                "specifications",
                "size",
                "paper_type",
                "gsm",
                "pages",
                "printing_requirements",
                "customisation",
                "cover_type",
                "ruling",
                "form_parts",
            ):
                values[field] = None
            order = OrderRequirements.model_validate(values)
        return merge_updates(order, updates)


def question_for(field: str, product: dict[str, Any] | None = None) -> str:
    prompt = FIELD_QUESTIONS[field]
    if product:
        options = product.get("published_options", {}).get(field, [])
        if options:
            prompt += (
                " The website lists: "
                + ", ".join(options)
                + ". I’ll have the Yash Graphix team verify your requested option."
            )
        elif field in product.get("verification_fields", []):
            prompt += (
                " This detail is not listed on the product page, so I’ll flag your "
                "answer for the Yash Graphix team to verify."
            )
    return prompt


def choose_product_candidate(
    query: str, candidates: list[dict[str, Any]]
) -> dict[str, Any] | None:
    if not candidates:
        return None

    normalized_query = re.sub(r"[^a-z0-9]+", " ", query.casefold()).strip()
    padded_query = f" {normalized_query} "
    phrase_matches: list[tuple[int, dict[str, Any]]] = []
    for product in candidates:
        phrases = [product.get("product_name", "")]
        phrases.extend(product.get("aliases", []))
        for phrase in phrases:
            normalized_phrase = re.sub(
                r"[^a-z0-9]+", " ", phrase.casefold()
            ).strip()
            if normalized_phrase and f" {normalized_phrase} " in padded_query:
                phrase_matches.append((len(normalized_phrase), product))
    if phrase_matches:
        longest_match = max(length for length, _ in phrase_matches)
        best_products = {
            product["id"]: product
            for length, product in phrase_matches
            if length == longest_match
        }
        if len(best_products) == 1:
            return next(iter(best_products.values()))
        return None

    ranked = sorted(candidates, key=lambda product: product.get("distance", 1.0))
    first_distance = ranked[0].get("distance", 1.0)
    if len(ranked) == 1 and first_distance <= 0.30:
        return ranked[0]
    return None


def is_order_request(order: OrderRequirements) -> bool:
    return bool(order.product_category or order.product_name or order.quantity)
