"""Local embedding model, run on the CPU with fastembed (FR-12, ADR 0007).

fastembed runs models in the ONNX format with ONNX Runtime, which Chroma installs anyway, so it
adds little to the install. PyTorch, which `sentence-transformers` needs, is about 1 GB.
"""

import os
from pathlib import Path

# On Windows, Hugging Face warns that it copies the model files instead of linking them. That is
# harmless, so the warning is turned off. This must be set before fastembed is imported.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from fastembed import TextEmbedding  # must come after the setting above

from rag.config import REBUILD_COMMAND
from rag.llm.base import Embedder, EmbeddingError

# Some models were trained to see questions with a prefix, and the passages they search without
# one. The bge v1.5 models recommend this prefix for short questions (from their model card).
# Models not listed here get no prefix.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": BGE_QUERY_PREFIX,
    "BAAI/bge-base-en-v1.5": BGE_QUERY_PREFIX,
    "BAAI/bge-large-en-v1.5": BGE_QUERY_PREFIX,
}


class FastEmbedEmbedder(Embedder):
    """Runs an embedding model on this computer. The first use downloads it (bge-small: 67 MB)."""

    def __init__(self, model: str, cache_dir: Path, model_class: type | None = None) -> None:
        # `model_class` can be passed in by tests, so no model is downloaded.
        model_class = model_class or TextEmbedding
        supported = {m["model"].lower() for m in model_class.list_supported_models()}
        if model.lower() not in supported:
            raise EmbeddingError(
                f"The search model '{model}' is not one this app can run. Set EMBEDDING_MODEL "
                "in your .env file to a supported model, such as BAAI/bge-small-en-v1.5, "
                "then restart the app."
            )
        try:
            self._model = model_class(model_name=model, cache_dir=str(cache_dir))
        except Exception as exc:  # no network, disk full, damaged download, ...
            raise EmbeddingError(
                "Could not download the search model the first time. Check your internet "
                f"connection, then run {REBUILD_COMMAND}."
            ) from exc
        self.model = model
        self.dimension = self._model.embedding_size
        self.query_prefix = QUERY_PREFIXES.get(model, "")

    def _embed(self, texts: list[str]) -> list[list[float]]:
        try:
            # fastembed returns numpy arrays; plain lists are what Chroma and the tests expect.
            return [vector.tolist() for vector in self._model.embed(texts)]
        except Exception as exc:
            raise EmbeddingError(
                f"The search model stopped with an error. Run {REBUILD_COMMAND}; if it fails "
                "again, delete the data/models folder so the model is downloaded fresh."
            ) from exc

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        # The prefix is added here, not by fastembed, so it is never added twice.
        return self._embed([self.query_prefix + text])[0]


def get_embedder(model: str, cache_dir: Path) -> Embedder:
    """Return the embedder for `model` (EMBEDDING_MODEL in .env), saving it in `cache_dir`."""
    return FastEmbedEmbedder(model=model, cache_dir=cache_dir)
