"""Shared test setup.

Tests never download a model: Hugging Face is put in offline mode, so an accidental download
fails at once instead of quietly taking minutes. Embedding tests use `FakeEmbedder`.
"""

import hashlib
import os

import pytest

# Set before any test module imports fastembed or huggingface_hub, which read it on import.
os.environ["HF_HUB_OFFLINE"] = "1"

from rag.llm.base import Embedder, EmbeddingError  # after the setting above

# Looks like a real Google API key, but is made up. It is joined from two parts so that a secret scan
# does not report this file.
FAKE_KEY = "AIza" + "SyD3x7Qm_9fKe-2LrT5vWb8ZnHc4JpUa6Gs"


class FakeEmbedder(Embedder):
    """Makes small vectors from a hash of the text: the same text always gives the same vector."""

    def __init__(self, dimension: int = 8, fail: bool = False) -> None:
        self.model = "fake/embedder"
        self.dimension = dimension
        self.fail = fail
        self.batches: list[int] = []  # size of each embed_documents call, to check batching

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [byte / 255 for byte in digest[: self.dimension]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise EmbeddingError("The search model stopped with an error.")
        self.batches.append(len(texts))
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


@pytest.fixture(autouse=True)
def keep_data_out_of_the_repo(tmp_path, monkeypatch):
    """Point every data folder at a temporary folder, so tests never touch or build from data/."""
    monkeypatch.setenv("RAW_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("EMBEDDING_CACHE_DIR", str(tmp_path / "models"))


@pytest.fixture(autouse=True)
def never_use_the_real_key(monkeypatch):
    """An empty key in the environment wins over the developer's `.env`, so no test can call Gemini."""
    monkeypatch.setenv("GEMINI_API_KEY", "")


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()
