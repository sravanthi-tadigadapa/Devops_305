import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class OrderRequirements(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_name: str | None = None
    phone_number: str | None = None
    product_category: str | None = None
    product_name: str | None = None
    specifications: str | None = None
    size: str | None = None
    paper_type: str | None = None
    gsm: int | None = Field(default=None, gt=0)
    pages: int | None = Field(default=None, gt=0)
    printing_requirements: str | None = None
    customisation: str | None = None
    cover_type: str | None = None
    ruling: str | None = None
    form_parts: str | None = None
    quantity: int | None = Field(default=None, gt=0)
    delivery_location: str | None = None
    expected_delivery_date: str | None = None
    additional_instructions: str | None = None
    verification_notes: list[str] = Field(default_factory=list)
    status: Literal["collecting", "awaiting_confirmation", "confirmed"] = "collecting"

    @field_validator(
        "customer_name",
        "product_category",
        "product_name",
        "specifications",
        "size",
        "paper_type",
        "printing_requirements",
        "customisation",
        "cover_type",
        "ruling",
        "form_parts",
        "delivery_location",
        "expected_delivery_date",
        "additional_instructions",
        mode="before",
    )
    @classmethod
    def normalize_text(cls, value: object) -> object:
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned or None
        return value

    @field_validator("phone_number", mode="before")
    @classmethod
    def validate_phone_number(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Phone number must be provided as text.")
        cleaned = value.strip()
        digits = re.sub(r"\D", "", cleaned)
        if not 7 <= len(digits) <= 15:
            raise ValueError("Phone number must contain 7 to 15 digits.")
        return cleaned
