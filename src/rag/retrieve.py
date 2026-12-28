"""Search the standard: vector search, keyword search, and both merged (FR-9, FR-10, NFR-1).

`hybrid_search` is the one the app uses (ADR 0011). All three return the same kind of result, best
first, so the evaluation can score them the same way.

All three can be limited to one chapter. `choose_chapter` decides which one, from the question or
from the caller (FR-10, ADR 0012).
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from chromadb.api.models.Collection import Collection

from rag.index import SearchData
from rag.llm.base import Embedder

TOP_K = 20  # chunks each method returns; the design merges two top-20 lists (docs/design.md)
RRF_K = 60  # the usual value for Reciprocal Rank Fusion; higher makes the top ranks count less
MAX_RRF_SCORE = 2 / (RRF_K + 1)  # hybrid search's highest score: first in both lists (ADR 0011)

# A chapter named in a question: "Chapter 4", "Ch 10", "ch. 11", "Chapters 9, 10 and 11".
CHAPTER_NAME_RE = re.compile(
    r"""
    \bch(?:apter)?          # "ch" or "chapter", at the start of a word (not "batch 4")
    (?P<plural>s)?          # "chapters": every number that follows is a chapter
    \.?\s*                  # "ch. 11", "Ch 10" or "ch10"
    (?P<first>\d+)\b        # the number; \b leaves out the folder name "ch10dir001"
    (?P<more>               # further numbers, each after a separator:
        (?:
            (?: \s*,\s*(?:(?:and|or)\s+)?       # "9, 10" or "9, 10, and 11"
              | \s+(?:and|or|to|through)\s+     # "10 and 11", "9 to 11"
              | \s*[&/\u2013-]\s*               # "10 & 11", "10/11", "9-11" (\u2013: long dash)
            )
            \d+\b(?!\.\d)                      # not a section number such as "11.2.7"
        )*
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


@dataclass(frozen=True)
class ChapterChoice:
    """Which chapter to search, and which chapters were asked for that we don't have."""

    searched_chapter: int | None  # the only chapter searched, or None for all chapters
    unavailable: tuple[int, ...] = ()  # e.g. (6,), so the answer can say it isn't included (T19)


def available_chapters(collection: Collection) -> frozenset[int]:
    """The chapters in the built data, read from the metadata saved with every chunk."""
    stored = collection.get(include=["metadatas"])
    return frozenset(int(metadata["chapter"]) for metadata in stored["metadatas"])


def chapters_named(question: str, available: frozenset[int]) -> set[int]:
    """The chapters a question names, including ones that are not `available`.

    After "Chapter 10" (singular), another number counts only if it is an available chapter:
    "Chapter 10 and 11" names two, but the 16 in "in Chapter 4, 16 bit words" is not a chapter.
    """
    named: set[int] = set()
    for match in CHAPTER_NAME_RE.finditer(question):
        named.add(int(match["first"]))
        more = {int(number) for number in re.findall(r"\d+", match["more"])}
        named |= more if match["plural"] else more & available
    return named


def choose_chapter(
    question: str, available: frozenset[int], requested: int | None = None
) -> ChapterChoice:
    """Decide whether to search one chapter or all of them (FR-10, ADR 0012).

    `requested` is a chapter passed by the caller, such as the UI's dropdown; it wins over the
    question. One chapter is searched only if exactly one is asked for and it is `available`.
    """
    asked_for = chapters_named(question, available) if requested is None else {requested}
    unavailable = tuple(sorted(asked_for - available))
    if len(asked_for) == 1 and not unavailable:
        return ChapterChoice(searched_chapter=next(iter(asked_for)))
    return ChapterChoice(searched_chapter=None, unavailable=unavailable)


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
    question: str,
    collection: Collection,
    embedder: Embedder,
    k: int = TOP_K,
    chapter: int | None = None,
) -> list[SearchResult]:
    """Return the `k` chunks whose meaning is closest to the question, best first.

    With `chapter`, only that chapter is searched, so there are fewer if it has fewer chunks.
    """
    vector = embedder.embed_query(question)
    found = collection.query(
        query_embeddings=[vector],
        n_results=min(k, collection.count()),  # Chroma refuses to return more than it has
        where=None if chapter is None else {"chapter": chapter},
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


def keyword_search(
    question: str, data: SearchData, k: int = TOP_K, chapter: int | None = None
) -> list[SearchResult]:
    """Return up to `k` chunks that best match the question's keywords (BM25), best first.

    The list is shorter when fewer chunks contain any keyword of the question. With `chapter`,
    only that chapter is searched. The saved keywords don't say which chapter a chunk is in, so
    Chroma gives the ids; both come from the same build (see rag.index.check_search_data).
    """
    allowed = None
    if chapter is not None:
        allowed = set(data.collection.get(where={"chapter": chapter}, include=[])["ids"])
    ranked = data.keywords.search(question, k, allowed)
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


def hybrid_search_with_similarity(
    question: str,
    data: SearchData,
    embedder: Embedder,
    k: int = TOP_K,
    chapter: int | None = None,
) -> tuple[list[SearchResult], float | None]:
    """Return the results of `hybrid_search` and the best vector similarity (None if no results).

    The merged scores only say which chunk is first, not how close it is to the question. The
    answer step needs the similarity to notice that nothing relevant was found (ADR 0013).
    """
    by_meaning = vector_search(question, data.collection, embedder, k, chapter)
    by_keyword = keyword_search(question, data, k, chapter)
    similarity = by_meaning[0].score if by_meaning else None  # best first
    return rrf_merge([by_meaning, by_keyword])[:k], similarity


def hybrid_search(
    question: str,
    data: SearchData,
    embedder: Embedder,
    k: int = TOP_K,
    chapter: int | None = None,
) -> list[SearchResult]:
    """Return the `k` best chunks from vector and keyword search together, best first.

    Each method gives its own top `k`. The vector list goes first, so it wins ties.
    With `chapter`, both search only that chapter; `choose_chapter` picks it.
    """
    results, _ = hybrid_search_with_similarity(question, data, embedder, k, chapter)
    return results
