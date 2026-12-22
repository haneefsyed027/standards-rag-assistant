"""Search the standard: vector search and keyword search, each on its own (FR-9, NFR-1).

Both return the same kind of result, best first, so the evaluation can score them the same way.
Merging the two lists (hybrid search) and the chapter filter come later (T14, T15).
"""

from dataclasses import dataclass

from chromadb.api.models.Collection import Collection

from rag.index import SearchData
from rag.llm.base import Embedder

TOP_K = 20  # chunks each method returns; the design merges two top-20 lists (docs/design.md)


@dataclass(frozen=True)
class SearchResult:
    """One chunk found for a question, with what a citation needs."""

    chunk_id: str
    chapter: int
    section: str | None  # None for text before a chapter's first heading
    title: str | None
    page_label: str | None
    text: str
    score: float  # higher is better; vector and keyword scores are on different scales


def to_result(chunk_id: str, text: str, metadata: dict, score: float) -> SearchResult:
    """Build a SearchResult from what Chroma stores for a chunk (see rag.index.chunk_metadata)."""
    return SearchResult(
        chunk_id=chunk_id,
        chapter=int(metadata["chapter"]),
        section=metadata.get("section"),
        title=metadata.get("title"),
        page_label=metadata.get("page_label"),
        text=text,
        score=score,
    )


def vector_search(
    question: str, collection: Collection, embedder: Embedder, k: int = TOP_K
) -> list[SearchResult]:
    """Return the `k` chunks whose meaning is closest to the question, best first."""
    vector = embedder.embed_query(question)
    found = collection.query(
        query_embeddings=[vector],
        n_results=min(k, collection.count()),  # Chroma refuses to return more than it has
        include=["documents", "metadatas", "distances"],
    )
    # Chroma answers for a list of questions; we asked one, so take the first list of each field.
    rows = zip(
        found["ids"][0],
        found["documents"][0],
        found["metadatas"][0],
        found["distances"][0],
        strict=True,
    )
    # The collection compares by cosine distance (0 = same direction); 1 - distance is similarity.
    return [to_result(id_, text, meta, 1 - distance) for id_, text, meta, distance in rows]


def keyword_search(question: str, data: SearchData, k: int = TOP_K) -> list[SearchResult]:
    """Return up to `k` chunks that best match the question's keywords (BM25), best first.

    The list is shorter when fewer chunks contain any keyword of the question.
    """
    ranked = data.keywords.search(question, k)
    if not ranked:
        return []
    ids = [chunk_id for chunk_id, _ in ranked]
    stored = data.collection.get(ids=ids, include=["documents", "metadatas"])
    # Chroma returns the chunks in its own order, so look each one up by id to keep BM25's order.
    by_id = dict(zip(stored["ids"], zip(stored["documents"], stored["metadatas"], strict=True)))
    return [to_result(chunk_id, *by_id[chunk_id], score) for chunk_id, score in ranked]
