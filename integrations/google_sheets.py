import logging
import threading
from pathlib import Path

import gspread
from google.oauth2.service_account import Credentials

from models.requirements_model import OrderRequirements

logger = logging.getLogger(__name__)

HEADERS = [
    "Order_ID",
    "Timestamp",
    "Telegram_User_ID",
    "Customer_Name",
    "Phone_Number",
    "Product_Category",
    "Product_Name",
    "Specifications",
    "Size",
    "GSM",
    "Pages",
    "Printing_Requirements",
    "Customisation",
    "Quantity",
    "Delivery_Location",
    "Expected_Delivery_Date",
    "Additional_Instructions",
    "Requirement_Status",
]


class GoogleSheetsStore:
    def __init__(
        self,
        spreadsheet_id: str | None,
        service_account_file: Path,
    ) -> None:
        self.spreadsheet_id = spreadsheet_id
        self.service_account_file = service_account_file
        self._client: gspread.Client | None = None
        self._worksheet: gspread.Worksheet | None = None
        self._lock = threading.Lock()

    def _get_worksheet(self) -> gspread.Worksheet:
        if self._worksheet is not None:
            return self._worksheet
        if not self.spreadsheet_id:
            raise RuntimeError("GOOGLE_SHEET_ID is not configured.")
        if not self.service_account_file.is_file():
            raise FileNotFoundError(
                f"Google service account file not found: {self.service_account_file}"
            )

        scopes = ["https://www.googleapis.com/auth/spreadsheets"]
        credentials = Credentials.from_service_account_file(
            str(self.service_account_file), scopes=scopes
        )
        self._client = gspread.authorize(credentials)
        spreadsheet = self._client.open_by_key(self.spreadsheet_id)
        try:
            worksheet = spreadsheet.worksheet("Customer_Requirements")
        except gspread.WorksheetNotFound:
            worksheet = spreadsheet.add_worksheet(
                title="Customer_Requirements", rows=1000, cols=len(HEADERS)
            )
        first_row = worksheet.row_values(1)
        if not first_row:
            worksheet.append_row(HEADERS, value_input_option="RAW")
        elif first_row != HEADERS:
            raise RuntimeError(
                "Customer_Requirements row 1 does not match the required column headers."
            )
        self._worksheet = worksheet
        return worksheet

    def save_confirmed_order(
        self,
        order_id: str,
        timestamp: str,
        telegram_user_id: int,
        order: OrderRequirements,
    ) -> bool:
        """Append once per order ID; return False when that ID is already present."""
        with self._lock:
            try:
                worksheet = self._get_worksheet()
                if worksheet.find(order_id, in_column=1):
                    logger.info("Order %s is already present in Google Sheets", order_id)
                    return False
                specification_parts = [
                    part
                    for part in (
                        order.specifications,
                        order.paper_type,
                        order.cover_type,
                        order.ruling,
                        order.form_parts,
                    )
                    if part
                ]
                if order.verification_notes:
                    specification_parts.append(
                        "Owner verification required: "
                        + ", ".join(order.verification_notes)
                    )
                row = [
                    order_id,
                    timestamp,
                    str(telegram_user_id),
                    order.customer_name or "",
                    order.phone_number or "",
                    order.product_category or "",
                    order.product_name or "",
                    "; ".join(specification_parts),
                    order.size or "",
                    order.gsm or "",
                    order.pages or "",
                    order.printing_requirements or "",
                    order.customisation or "",
                    order.quantity or "",
                    order.delivery_location or "",
                    order.expected_delivery_date or "",
                    order.additional_instructions or "",
                    "confirmed",
                ]
                worksheet.append_row(row, value_input_option="USER_ENTERED")
                logger.info("Saved confirmed order %s to Google Sheets", order_id)
                return True
            except Exception:
                logger.exception("Could not save order %s to Google Sheets", order_id)
                raise
