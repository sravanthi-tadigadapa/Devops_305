import json
import logging
from typing import Any

from groq import AsyncGroq
from pydantic import ValidationError

from models.requirements_model import OrderRequirements

logger = logging.getLogger(__name__)


class ExtractionError(Exception):
    """Raised when Groq cannot return a valid requirement update."""


class RequirementExtractor:
    def __init__(self, client: AsyncGroq, model: str) -> None:
        self.client = client
        self.model = model

    async def extract_update(
        self, message: str, current: OrderRequirements, focus_field: str | None
    ) -> dict[str, Any]:
        fields = [
            field
            for field in OrderRequirements.model_fields
            if field not in {"status", "verification_notes"}
        ]
        field_types = {
            "pages": "positive integer",
            "gsm": "positive integer",
            "quantity": "positive integer",
        }
        schema_description = {
            field: field_types.get(field, "string or null")
            for field in fields
        }
        system_prompt = (
            "You extract customer-provided order details for Yash Graphix. "
            "Return a JSON object containing only fields that the latest customer "
            "message explicitly provides or clearly corrects. Never guess, infer "
            "a phone number, fill blanks, or invent specifications. If the customer "
            "gives a short answer to the current question, apply it to focus_field. "
            "Use null for a field only if the customer explicitly asks to remove it. "
            "For a yes/no customization or printing answer, record the answer in "
            "plain language. Do not include status or missing_information. "
            f"Allowed fields and types: {json.dumps(schema_description)}."
        )
        user_prompt = json.dumps(
            {
                "latest_message": message,
                "focus_field": focus_field,
                "known_requirements": current.model_dump(mode="json"),
            },
            ensure_ascii=False,
        )
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = response.choices[0].message.content
            if not content:
                raise ExtractionError("Groq returned an empty extraction response.")
            updates = json.loads(content)
            if not isinstance(updates, dict):
                raise ExtractionError("Groq extraction response was not a JSON object.")

            unknown_fields = set(updates) - set(fields)
            if unknown_fields:
                raise ExtractionError(
                    "Groq returned unsupported fields: "
                    + ", ".join(sorted(unknown_fields))
                )
            parsed = OrderRequirements.model_validate(updates)
            return {
                field: getattr(parsed, field)
                for field in updates
            }
        except (json.JSONDecodeError, ValidationError, IndexError, AttributeError) as exc:
            logger.warning("Could not validate Groq extraction response: %s", exc)
            raise ExtractionError(
                "The assistant could not validate the extracted requirements."
            ) from exc
        except ExtractionError:
            raise
        except Exception as exc:
            logger.exception("Groq requirement extraction failed")
            raise ExtractionError("The requirement extraction service is unavailable.") from exc
