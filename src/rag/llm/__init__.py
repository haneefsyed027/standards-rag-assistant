"""Model providers behind one interface each (FR-12).

Pick an LLM with `get_llm` and an embedding model with `get_embedder`.
"""

from rag.llm.base import LLM, Embedder, EmbeddingError, LLMError
from rag.llm.embed import FastEmbedEmbedder, get_embedder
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


__all__ = [
    "LLM",
    "PROVIDERS",
    "Embedder",
    "EmbeddingError",
    "FastEmbedEmbedder",
    "GeminiLLM",
    "LLMError",
    "get_embedder",
    "get_llm",
]
