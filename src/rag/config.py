"""Settings read from environment variables and the `.env` file.

LLM settings and the PDF folder; later tasks add index paths and retrieval settings.
"""

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
    # SecretStr hides the key when settings are printed or logged (NFR-7).
    gemini_api_key: SecretStr = SecretStr("")
    # Folder with the IRIG 106 chapter PDFs (FR-1). Relative to where commands run (repo root).
    raw_dir: Path = Path("data/raw")


def get_settings() -> Settings:
    """Load settings fresh from the environment and `.env`."""
    return Settings()
