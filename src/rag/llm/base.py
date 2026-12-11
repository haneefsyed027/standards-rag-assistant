"""The one interface every LLM provider implements (FR-12).

The rest of the app talks only to `LLM`, so switching provider is a settings change.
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
