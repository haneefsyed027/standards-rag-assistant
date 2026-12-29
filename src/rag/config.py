"""Settings read from environment variables and the `.env` file.

LLM and embedding settings, the "not found" threshold, the chapter margin and the data folders.
"""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# The one command that prepares the PDFs for search (FR-3). Messages tell the user to run it.
REBUILD_COMMAND = "uv run python -m rag.ingest"

DEFAULT_CHAPTER_MARGIN = 0.10
DEFAULT_LLM_TIMEOUT = 30  # seconds


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
    # SecretStr hides the key when settings are printed or logged (NFR-7).
    gemini_api_key: SecretStr = SecretStr("")
    # Seconds to wait for the LLM before giving up, so a question never hangs (ADR 0015).
    # Gemini refuses a limit under 10 seconds.
    llm_timeout_seconds: int = Field(default=DEFAULT_LLM_TIMEOUT, ge=10)
    # Model that turns text into vectors for search (FR-12). Also decides how tokens are counted.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # If the best passage is less similar to the question than this, the answer is "Not found in
    # IRIG 106" (FR-6, ADR 0013). Cosine similarity; the value only suits the embedding model above.
    not_found_threshold: float = Field(default=0.60, ge=0, le=1)
    # Chapters whose search scores (0 to 1) are at most this far below the best one are too close to
    # call, so the answer has them in chapter-number order (FR-15, ADR 0014).
    multi_chapter_margin: float = Field(default=DEFAULT_CHAPTER_MARGIN, ge=0, le=1)
    # Folder with the IRIG 106 chapter PDFs (FR-1). Relative to where commands run (repo root).
    raw_dir: Path = Path("data/raw")
    # Folder where the chunks and their vectors are saved for search (FR-3). Git-ignored.
    index_dir: Path = Path("data/index")
    # Folder where the embedding model is saved after its first download. Git-ignored.
    embedding_cache_dir: Path = Path("data/models")


def get_settings() -> Settings:
    """Load settings fresh from the environment and `.env`."""
    return Settings()
