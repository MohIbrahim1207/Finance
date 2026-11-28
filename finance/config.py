from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "Vendor Leakage Intelligence")
    api_prefix: str = os.getenv("API_PREFIX", "/api")
    db_path: str = os.getenv("DB_PATH", "vendor_leakage.db")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")


settings = Settings()
