"""Save the chunks for search: vectors in Chroma (ADR 0007), keywords beside it (ADR 0008).

Both are built in one step from the same chunks, so they always have the same chunk ids (FR-3).

Every build starts from scratch: the old chunks are replaced, never added to. A `chunk_id` is a
position (e.g. "c4-0132"), so adding to an old build could leave chunks that no longer exist.
"""

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import UUID

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError

from rag.chunk import MAX_TOKENS, OVERLAP_TOKENS, Chunk
from rag.config import REBUILD_COMMAND
from rag.keyword import KEYWORDS_FILE, KeywordIndex, KeywordIndexError
from rag.llm.base import Embedder
from rag.safe_log import error_for_log

COLLECTION = "irig106"  # Chroma's name for the set of chunks; one per build
CHROMA_SUBDIR = "chroma"  # Chroma's files go in data/index/chroma, beside KEYWORDS_FILE
EMBED_BATCH = 100  # chunks embedded at a time, so progress can be shown between batches

logger = logging.getLogger(__name__)
_client_lock = Lock()  # the API answers requests in several threads; they open Chroma in turn

ProgressCallback = Callable[[int, int], None]  # called with (chunks done, chunks in total)


class IndexBuildError(Exception):
    """Raised when the chunks cannot be saved for search. The message is plain language."""


def open_client(index_dir: Path) -> ClientAPI:
    """Open (or create) the Chroma database in `index_dir`."""
    # Chroma sends anonymous usage statistics unless told not to.
    settings = ChromaSettings(anonymized_telemetry=False)
    with _client_lock:
        return chromadb.PersistentClient(path=str(index_dir / CHROMA_SUBDIR), settings=settings)


@dataclass(frozen=True)
class SearchData:
    """Both halves of one build, checked to belong together."""

    keywords: KeywordIndex
    collection: Collection


def check_search_data(index_dir: Path, embedding_model: str) -> SearchData | None:
    """Open the saved search data, or return None if it is not ready to search (FR-8, ADR 0009).

    Ready means that both halves exist, come from the same build, have the same number of chunks,
    and were made with `embedding_model`. A rebuild replaces the collection, and the old one stops
    working, so keep the result only while `current_build_id` stays the same (ADR 0015).
    """
    try:
        # Keywords first: opening Chroma creates its folder, so don't when nothing is built.
        keywords = KeywordIndex.load(index_dir)
        collection = open_client(index_dir).get_collection(COLLECTION, embedding_function=None)
        saved = collection.metadata or {}
        count = collection.count()
    except KeywordIndexError as exc:
        logger.info("Search data not ready: keywords cannot be used (%r)", exc.__cause__)
        return None
    except Exception as exc:  # noqa: BLE001 - no collection, damaged database, being replaced, ...
        logger.info("Search data not ready: Chroma cannot be used (%s)", error_for_log(exc))
        return None

    if keywords.built_at != saved.get("built_at"):
        reason = "the keywords and Chroma are from different builds"
    elif not len(keywords.chunk_ids) == saved.get("chunk_count") == count:
        reason = "the keywords and Chroma have different numbers of chunks"
    elif saved.get("embedding_model") != embedding_model:
        reason = f"built with {saved.get('embedding_model')}, but the setting is {embedding_model}"
    else:
        return SearchData(keywords, collection)
    logger.info("Search data not ready: %s", reason)
    return None


def current_build_id(index_dir: Path) -> UUID | None:
    """The id of the saved Chroma collection, or None if there is none (ADR 0015).

    Chroma gives every new collection a new id, so a different id means the data was rebuilt. This
    takes about 0.01 s, but does not check the data: `check_search_data` does that.
    """
    if not (index_dir / KEYWORDS_FILE).exists():  # opening Chroma would create its folder
        return None
    try:
        return open_client(index_dir).get_collection(COLLECTION, embedding_function=None).id
    except Exception as exc:  # noqa: BLE001 - no collection, damaged database, being replaced, ...
        logger.info("Search data not ready: Chroma cannot be used (%s)", error_for_log(exc))
        return None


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
            f"the IRIG 106 chapter PDFs, then run {REBUILD_COMMAND}."
        )
    ids = [chunk.chunk_id for chunk in chunks]
    if repeated := sorted(chunk_id for chunk_id, n in Counter(ids).items() if n > 1):
        # A bug in chunking, not something the user can fix, so the ids only go to the log.
        logger.error("Some chunks have the same id: %s", ", ".join(repeated))
        raise IndexBuildError(
            "The standard could not be prepared because of a fault in the app. Update the app to "
            f"the latest version, then run {REBUILD_COMMAND}."
        )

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
            "Could not save the prepared passages. Close any other program using the data folder "
            f"and check there is free disk space, then run {REBUILD_COMMAND}."
        ) from exc
