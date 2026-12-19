"""Save the chunks for search: vectors in Chroma (ADR 0007), keywords beside it (ADR 0008).

Both are built in one step from the same chunks, so they always have the same chunk ids (FR-3).

Every build starts from scratch: the old chunks are replaced, never added to. A `chunk_id` is a
position (e.g. "c4-0132"), so adding to an old build could leave chunks that no longer exist.
"""

from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError

from rag.chunk import MAX_TOKENS, OVERLAP_TOKENS, Chunk
from rag.keyword import KEYWORDS_FILE, KeywordIndex
from rag.llm.base import Embedder

COLLECTION = "irig106"  # Chroma's name for the set of chunks; one per build
CHROMA_SUBDIR = "chroma"  # Chroma's files go in data/index/chroma, beside KEYWORDS_FILE
EMBED_BATCH = 100  # chunks embedded at a time, so progress can be shown between batches

ProgressCallback = Callable[[int, int], None]  # called with (chunks done, chunks in total)


class IndexBuildError(Exception):
    """Raised when the chunks cannot be saved for search. The message is plain language."""


def open_client(index_dir: Path) -> ClientAPI:
    """Open (or create) the Chroma database in `index_dir`."""
    # Chroma sends anonymous usage statistics unless told not to.
    settings = ChromaSettings(anonymized_telemetry=False)
    return chromadb.PersistentClient(path=str(index_dir / CHROMA_SUBDIR), settings=settings)


def chunk_metadata(chunk: Chunk) -> dict[str, str | int]:
    """The fields saved with a chunk, used for citations and the chapter filter.

    Chroma cannot store an empty value (None), so missing fields are left out.
    """
    metadata: dict[str, str | int] = {
        "source": chunk.source,
        "chapter": chunk.chapter,
        "page_index": chunk.page_index,
    }
    optional = {"section": chunk.section, "title": chunk.title, "page_label": chunk.page_label}
    metadata.update({key: value for key, value in optional.items() if value is not None})
    return metadata


def embed_chunks(
    chunks: list[Chunk], embedder: Embedder, on_progress: ProgressCallback | None = None
) -> list[list[float]]:
    """Return one vector per chunk, made from its text with the context line (ADR 0006)."""
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), EMBED_BATCH):
        batch = chunks[start : start + EMBED_BATCH]
        vectors.extend(embedder.embed_documents([chunk.embedding_text for chunk in batch]))
        if on_progress is not None:
            on_progress(len(vectors), len(chunks))
    return vectors


def build_index(
    chunks: list[Chunk],
    embedder: Embedder,
    index_dir: Path,
    on_progress: ProgressCallback | None = None,
) -> int:
    """Save the vectors and keywords of `chunks` in `index_dir`, replacing any earlier build.

    Returns the number of chunks saved. All chunks are embedded and the keywords are written to a
    temporary file before anything is replaced, so if either fails, the earlier build is still
    there. Both parts store the same `built_at`, so a half-finished build can be noticed.
    """
    if not chunks:
        raise IndexBuildError(
            "No text was found in the PDFs to prepare for search. Check that data/raw holds "
            "the IRIG 106 chapter PDFs, then run this command again."
        )
    ids = [chunk.chunk_id for chunk in chunks]
    if repeated := sorted(chunk_id for chunk_id, n in Counter(ids).items() if n > 1):
        # A bug in chunking, not something the user can fix, so the message names the ids.
        raise IndexBuildError(f"Some passages have the same id: {', '.join(repeated)}.")

    vectors = embed_chunks(chunks, embedder, on_progress)
    built_at = datetime.now(UTC).isoformat(timespec="seconds")
    keywords = KeywordIndex.build(chunks, built_at)

    try:
        new_keywords = index_dir / f"{KEYWORDS_FILE}.tmp"
        keywords.save(new_keywords)
        client = open_client(index_dir)
        try:
            client.delete_collection(COLLECTION)
        except NotFoundError:
            pass  # first build: nothing to replace
        collection = client.create_collection(
            COLLECTION,
            embedding_function=None,  # we always pass our own vectors; Chroma must not make any
            configuration={"hnsw": {"space": "cosine"}},  # compare vectors by angle
            metadata={
                # Retrieval checks these, so a different model is never mixed with this build.
                "embedding_model": embedder.model,
                "dimension": embedder.dimension,
                "max_tokens": MAX_TOKENS,
                "overlap_tokens": OVERLAP_TOKENS,
                "chunk_count": len(chunks),
                "built_at": built_at,
            },
        )
        batch = client.get_max_batch_size()  # Chroma limits how many items one call can add
        for start in range(0, len(chunks), batch):
            part = chunks[start : start + batch]
            collection.add(
                ids=ids[start : start + batch],
                embeddings=vectors[start : start + batch],
                documents=[chunk.text for chunk in part],  # shown to the user, no context line
                metadatas=[chunk_metadata(chunk) for chunk in part],
            )
        new_keywords.replace(index_dir / KEYWORDS_FILE)  # overwrites the earlier file
        return collection.count()
    except Exception as exc:  # disk full, folder locked by another program, ...
        raise IndexBuildError(
            f"Could not save the passages in {index_dir}. Close any other program using that "
            "folder and check there is free disk space, then run this command again."
        ) from exc
