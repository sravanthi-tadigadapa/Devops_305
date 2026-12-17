import logging
import os
import re

from config import Settings, load_settings
from integrations.telegram_bot import create_application


class SecretRedactionFilter(logging.Filter):
    _secret_pattern = re.compile(
        r"(?i)\bgsk_[a-z0-9_-]+|\b\d{5,}:[a-z0-9_-]{20,}\b|\b[a-z0-9_-]{32,}\b"
    )

    def _redact(self, value: str) -> str:
        for name, secret in os.environ.items():
            if secret and any(
                marker in name.upper()
                for marker in ("TOKEN", "API_KEY", "PRIVATE_KEY")
            ):
                value = value.replace(secret, "[REDACTED]")
        return self._secret_pattern.sub("[REDACTED]", value)

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = self._redact(record.getMessage())
        record.args = ()
        if record.exc_info:
            record.exc_text = self._redact(
                logging.Formatter().formatException(record.exc_info)
            )
            record.exc_info = None
        return True


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    redaction_filter = SecretRedactionFilter()
    for handler in logging.getLogger().handlers:
        handler.addFilter(redaction_filter)
    settings: Settings = load_settings()
    application = create_application(settings)
    logging.getLogger(__name__).info("Starting Yash Graphix Telegram bot")
    application.run_polling(allowed_updates=["message", "callback_query"])


if __name__ == "__main__":
    main()

print("hii i am from Yash grapixs")

