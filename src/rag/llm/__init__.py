"""LLM providers behind one interface. Pick one with `get_llm` (FR-12)."""

from rag.llm.base import LLM, LLMError
from rag.llm.gemini import GeminiLLM

PROVIDERS: dict[str, type[LLM]] = {
    "gemini": GeminiLLM,
}


def get_llm(provider: str, model: str, api_key: str) -> LLM:
    """Return the LLM for `provider` (e.g. "gemini"), set up with `model` and `api_key`."""
    cls = PROVIDERS.get(provider.strip().lower())
    if cls is None:
        valid = ", ".join(sorted(PROVIDERS))
        raise LLMError(f"Unknown LLM_PROVIDER '{provider}' in .env. Use one of: {valid}.")
    return cls(model=model, api_key=api_key)


__all__ = ["LLM", "PROVIDERS", "GeminiLLM", "LLMError", "get_llm"]
