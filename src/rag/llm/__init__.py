"""Model providers behind one interface each (FR-12).

Pick an LLM with `get_llm` and an embedding model with `get_embedder`.
"""

from rag.config import DEFAULT_LLM_TIMEOUT
from rag.llm.base import LLM, Embedder, EmbeddingError, LLMError
from rag.llm.embed import FastEmbedEmbedder, get_embedder
from rag.llm.gemini import GeminiLLM

PROVIDERS: dict[str, type[LLM]] = {
    "gemini": GeminiLLM,
}


def get_llm(
    provider: str, model: str, api_key: str, timeout_seconds: float = DEFAULT_LLM_TIMEOUT
) -> LLM:
    """Return the LLM for `provider` (e.g. "gemini"), set up with `model` and `api_key`.

    A call that gets no response for `timeout_seconds` fails with an LLMError.
    """
    cls = PROVIDERS.get(provider.strip().lower())
    if cls is None:
        valid = ", ".join(sorted(PROVIDERS))
        raise LLMError(f"Unknown LLM_PROVIDER '{provider}' in .env. Use one of: {valid}.")
    return cls(model=model, api_key=api_key, timeout_seconds=timeout_seconds)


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
