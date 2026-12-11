"""Settings read from environment variables and the `.env` file.

Only the LLM settings exist so far; later tasks add paths and retrieval settings.
"""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
    # SecretStr hides the key when settings are printed or logged (NFR-7).
    gemini_api_key: SecretStr = SecretStr("")


def get_settings() -> Settings:
    """Load settings fresh from the environment and `.env`."""
    return Settings()
