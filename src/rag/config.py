"""Settings read from environment variables and the `.env` file.

LLM and embedding settings and the PDF folder; later tasks add index paths and retrieval settings.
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
    # Model that turns text into vectors for search (FR-12). Also decides how tokens are counted.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # Folder with the IRIG 106 chapter PDFs (FR-1). Relative to where commands run (repo root).
    raw_dir: Path = Path("data/raw")


def get_settings() -> Settings:
    """Load settings fresh from the environment and `.env`."""
    return Settings()
