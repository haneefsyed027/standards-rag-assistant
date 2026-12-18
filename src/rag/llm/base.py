"""The interfaces every model provider implements (FR-12).

The rest of the app talks only to `LLM` and `Embedder`, so switching model is a settings change.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator


class LLMError(Exception):
    """Raised by any provider when a call fails. The message is plain language (NFR-10)."""


class LLM(ABC):
    """A text-generation model."""

    @abstractmethod
    def generate(self, prompt: str, system: str | None = None) -> str:
        """Return the model's full reply to `prompt`, following the `system` instructions."""

    @abstractmethod
    def stream(self, prompt: str, system: str | None = None) -> Iterator[str]:
        """Yield the model's reply piece by piece, as it is generated (UI-2)."""


class EmbeddingError(Exception):
    """Raised when text cannot be turned into vectors. The message is plain language (NFR-10)."""


class Embedder(ABC):
    """A model that turns text into a vector: a list of numbers, close for similar meanings."""

    model: str  # the model's name, e.g. "BAAI/bge-small-en-v1.5"
    dimension: int  # how many numbers are in each vector, e.g. 384

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text, in the same order. Used for the chunks of the standard."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Return the vector for a question. Some models expect questions to start with a prefix."""
