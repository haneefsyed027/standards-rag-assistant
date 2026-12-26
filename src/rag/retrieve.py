"""Search the standard: vector search, keyword search, and both merged (FR-9, NFR-1).

`hybrid_search` is the one the app uses (ADR 0011). All three return the same kind of result, best
first, so the evaluation can score them the same way. The chapter filter comes later (T15).
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from chromadb.api.models.Collection import Collection

from rag.index import SearchData
from rag.llm.base import Embedder

TOP_K = 20  # chunks each method returns; the design merges two top-20 lists (docs/design.md)
RRF_K = 60  # the usual value for Reciprocal Rank Fusion; higher makes the top ranks count less


@dataclass(frozen=True)
class SearchResult:
    """One chunk found for a question, with what a citation needs."""

    chunk_id: str
    chapter: int
    section: str | None  # None for text before a chapter's first heading
    title: str | None
    page_label: str | None
    text: str
    # Higher is better, but only comparable within one method: cosine similarity for vector search,
    # BM25 for keyword search, and the sum of 1/(60 + rank) for hybrid search (at most 2/61, 0.033).
    # None if the method gives no score (only the LangChain comparison, rag.compare_langchain).
    score: float | None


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


def rrf_merge(lists: Sequence[Sequence[SearchResult]], k: int = RRF_K) -> list[SearchResult]:
    """Merge result lists with Reciprocal Rank Fusion, best first.

    A chunk's score is the sum of 1/(k + rank) over the lists it is in, with rank counted from 1.
    Only ranks are used, because the lists' own scores are on different scales.

    Chunks with equal scores stay in the order they are first seen, reading the first list from
    top to bottom, then the second, and so on. So the same input always gives the same order.
    """
    scores: dict[str, float] = {}
    first_seen: dict[str, SearchResult] = {}
    for results in lists:
        for rank, result in enumerate(results, start=1):
            scores[result.chunk_id] = scores.get(result.chunk_id, 0.0) + 1 / (k + rank)
            first_seen.setdefault(result.chunk_id, result)
    merged = [replace(result, score=scores[id_]) for id_, result in first_seen.items()]
    # Python's sort keeps equal items in their order, also with reverse=True.
    return sorted(merged, key=lambda result: result.score, reverse=True)


def hybrid_search(
    question: str, data: SearchData, embedder: Embedder, k: int = TOP_K
) -> list[SearchResult]:
    """Return the `k` best chunks from vector and keyword search together, best first.

    Each method gives its own top `k`. The vector list goes first, so it wins ties.
    """
    by_meaning = vector_search(question, data.collection, embedder, k)
    by_keyword = keyword_search(question, data, k)
    return rrf_merge([by_meaning, by_keyword])[:k]
