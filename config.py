import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    telegram_bot_token: str
    groq_api_key: str
    groq_model: str
    google_sheet_id: str | None
    google_service_account_file: Path
    chroma_persist_directory: Path
    persistence_file: Path


def load_settings() -> Settings:
    load_dotenv()
    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
    missing = [
        name
        for name, value in (
            ("TELEGRAM_BOT_TOKEN", telegram_token),
            ("GROQ_API_KEY", groq_api_key),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            "Missing required environment variable(s): " + ", ".join(missing)
        )

    return Settings(
        telegram_bot_token=telegram_token,
        groq_api_key=groq_api_key,
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
        google_sheet_id=os.getenv("GOOGLE_SHEET_ID", "").strip() or None,
        google_service_account_file=Path(
            os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", "credentials/service_account.json")
        ),
        chroma_persist_directory=Path(
            os.getenv("CHROMA_PERSIST_DIRECTORY", "data/chroma")
        ),
        persistence_file=Path(os.getenv("BOT_PERSISTENCE_FILE", "data/bot_state.pickle")),
    )
