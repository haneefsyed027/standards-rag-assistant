"""Tests for rag.retrieve: vector, keyword and hybrid search, and the chapter filter
(FR-9, FR-10, NFR-1).

They build a few made-up chunks into a real Chroma database in a temporary folder, with
`FakeEmbedder`, so no model is downloaded. Only the last test reads the real search data, if there is any.
"""

from pathlib import Path

import pytest

from rag.chunk import Chunk
from rag.config import get_settings
from rag.index import build_index, check_search_data
from rag.retrieve import (
    ChapterChoice,
    SearchResult,
    available_chapters,
    chapters_named,
    choose_chapter,
    hybrid_search,
    hybrid_search_with_similarity,
    keyword_search,
    rrf_merge,
    vector_search,
)

TEXTS = [
    "The minor frame sync pattern is placed at the start of each minor frame.",
    "A recorder shall provide a data download port.",
    "The CRC check word is inserted at the end of each minor frame.",
]


def make_chunk(n: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"c4-{n:04d}",
        source="chapter04.pdf",
        chapter=4,
        section=f"4.{n + 1}",
        title=f"Title {n}",
        page_index=n + 1,
        page_label=f"4-{n + 1}",
        text=text,
    )


@pytest.fixture
def data(tmp_path, fake_embedder):
    chunks = [make_chunk(n, text) for n, text in enumerate(TEXTS)]
    build_index(chunks, fake_embedder, tmp_path)
    return check_search_data(tmp_path, fake_embedder.model)


def test_vector_search_returns_the_closest_chunk_first_with_its_metadata(data, fake_embedder):
    # FakeEmbedder gives the same vector for the same text, so asking with a chunk's own search
    # text (context line + text) must find that chunk first, as nearly the same direction.
    question = make_chunk(1, TEXTS[1]).embedding_text
    results = vector_search(question, data.collection, fake_embedder)

    assert len(results) == 3  # k=20, but only 3 chunks exist
    assert results[0] == SearchResult(
        chunk_id="c4-0001",
        chapter=4,
        section="4.2",
        title="Title 1",
        page_label="4-2",
        text=TEXTS[1],
        score=pytest.approx(1.0, abs=1e-4),
    )
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)


def test_vector_search_respects_k(data, fake_embedder):
    assert len(vector_search("frame", data.collection, fake_embedder, k=2)) == 2


def test_keyword_search_keeps_bm25_order_and_adds_metadata(data):
    results = keyword_search("CRC check word minor frame", data)

    # The CRC chunk has every word; the sync chunk only "minor frame"; the recorder chunk none.
    assert [result.chunk_id for result in results] == ["c4-0002", "c4-0000"]
    assert results[0].section == "4.3"
    assert results[0].page_label == "4-3"
    assert results[0].text == TEXTS[2]
    assert results[0].score > results[1].score
    assert [r.score for r in results] == [
        s for _, s in data.keywords.search("CRC check word minor frame")
    ]


def test_keyword_search_respects_k(data):
    assert len(keyword_search("minor frame", data, k=1)) == 1


def test_keyword_search_returns_nothing_when_no_word_matches(data):
    assert keyword_search("zebra", data) == []


# rrf_merge and hybrid_search


def found(*ids: str, score: float = 9.0) -> list[SearchResult]:
    return [SearchResult(id_, 4, "4.1", None, "4-1", f"text of {id_}", score) for id_ in ids]


def ids(results: list[SearchResult]) -> list[str]:
    return [result.chunk_id for result in results]


def test_rrf_merge_adds_one_over_60_plus_rank_for_each_list():
    merged = rrf_merge([found("a", "b", "c"), found("b", "d")])

    assert {result.chunk_id: result.score for result in merged} == {
        "b": pytest.approx(1 / 62 + 1 / 61),  # in both lists
        "a": pytest.approx(1 / 61),  # in one list: only that term
        "d": pytest.approx(1 / 62),
        "c": pytest.approx(1 / 63),
    }
    assert ids(merged) == ["b", "a", "d", "c"]


def test_rrf_merge_uses_ranks_not_the_lists_own_scores():
    # BM25 scores are much larger than cosine similarities; that must not matter.
    small = rrf_merge([found("a", "b", score=0.1), found("b", "c", score=0.1)])
    large = rrf_merge([found("a", "b", score=0.1), found("b", "c", score=50.0)])
    assert small == large


def test_rrf_merge_breaks_ties_by_first_list_then_rank():
    # a and c are both first in one list; b and d both second. The first list goes first.
    assert ids(rrf_merge([found("a", "b"), found("c", "d")])) == ["a", "c", "b", "d"]
    # Mirrored ranks also give equal scores: a is 1st and 2nd, b is 2nd and 1st.
    assert ids(rrf_merge([found("a", "b"), found("b", "a")])) == ["a", "b"]


def test_rrf_merge_respects_k():
    assert rrf_merge([found("a")], k=1)[0].score == pytest.approx(1 / 2)


def test_rrf_merge_with_empty_lists():
    assert rrf_merge([]) == []
    assert rrf_merge([[], []]) == []
    assert ids(rrf_merge([found("a", "b"), []])) == ["a", "b"]  # no keyword matched


def test_rrf_merge_leaves_its_input_unchanged():
    first = found("a")
    merged = rrf_merge([first, found("a")])
    assert first == found("a")
    assert merged[0].text == "text of a"


def test_hybrid_search_merges_the_vector_and_keyword_lists(data, fake_embedder):
    question = "CRC check word minor frame"
    by_meaning = vector_search(question, data.collection, fake_embedder)
    by_keyword = keyword_search(question, data)

    results = hybrid_search(question, data, fake_embedder)

    assert results == rrf_merge([by_meaning, by_keyword])
    # The recorder chunk has none of the words, so only vector search finds it.
    assert set(ids(results)) == {"c4-0000", "c4-0001", "c4-0002"}
    assert set(ids(by_keyword)) == {"c4-0000", "c4-0002"}


def test_hybrid_search_returns_at_most_k(data, fake_embedder):
    assert len(hybrid_search("minor frame", data, fake_embedder, k=2)) == 2


# choosing the chapter (FR-10, ADR 0012)

AVAILABLE = frozenset({4, 9, 10, 11})


@pytest.mark.parametrize(
    ("question", "named"),
    [
        # every spelling
        ("What is the sync pattern in Chapter 4?", {4}),
        ("CHAPTER 4 sync pattern", {4}),
        ("Ch 10 file names", {10}),
        ("ch. 11 packet header", {11}),
        ("ch10 file names", {10}),
        ("Chapter\n9", {9}),
        ("What does Chapter 4's frame look like?", {4}),
        ("I read that, in Chapter 4, a minor frame has a maximum length. What is it?", {4}),
        # still one chapter
        ("Chapter 4, Section 4.3.2", {4}),
        ("Chapter 4.3.2", {4}),
        ("Chapter 4 or ch. 4", {4}),
        ("In Chapter 4, 16 bit words", {4}),  # there is no Chapter 16
        ("Chapter 4 and 11.2.7", {4}),  # a section number, not a chapter
        # several chapters
        ("Chapter 4 and Chapter 9", {4, 9}),
        ("Chapters 10 and 11", {10, 11}),
        ("Chapters 9, 10, and 11", {9, 10, 11}),
        ("Chapters 9-11", {9, 11}),
        ("Chapters 9\u201311", {9, 11}),
        ("Chapter 10 and 11", {10, 11}),
        ("Chapter 10 & 11", {10, 11}),
        ("ch 10/11", {10, 11}),
        # chapters we don't have
        ("Chapter 6", {6}),
        ("Chapters 4 and 6", {4, 6}),
        ("Chapter 4 and Chapter 6", {4, 6}),
        # numbers that are not chapters
        ("Are 4 bits enough?", set()),
        ("Format 1 setup record", set()),
        ("Section 4.3.2", set()),
        ("the folder ch10dir001", set()),
        ("batch 4", set()),
        ("Which chapter has 4 bits?", set()),
        ("", set()),
    ],
)
def test_chapters_named(question, named):
    assert chapters_named(question, AVAILABLE) == named


@pytest.mark.parametrize(
    ("question", "requested", "expected"),
    [
        ("sync pattern", None, ChapterChoice(None)),
        ("sync pattern in Chapter 4", None, ChapterChoice(4)),
        ("Chapters 10 and 11", None, ChapterChoice(None)),
        ("Chapter 6", None, ChapterChoice(None, unavailable=(6,))),
        ("Chapter 4 and Chapter 6", None, ChapterChoice(None, unavailable=(6,))),
        ("Chapters 7 and 6", None, ChapterChoice(None, unavailable=(6, 7))),
        # a chapter passed by the caller wins over the question
        ("sync pattern", 9, ChapterChoice(9)),
        ("sync pattern in Chapter 4", 9, ChapterChoice(9)),
        ("Chapters 10 and 11", 9, ChapterChoice(9)),
        ("Chapter 6", 9, ChapterChoice(9)),
        ("sync pattern in Chapter 4", 6, ChapterChoice(None, unavailable=(6,))),
    ],
)
def test_choose_chapter(question, requested, expected):
    assert choose_chapter(question, AVAILABLE, requested) == expected


# searching one chapter


@pytest.fixture
def chapters_data(tmp_path, fake_embedder):
    """Three chunks in each of three chapters. Chapter 4 matches "sync" best, Chapter 11 least."""
    texts = {4: "sync sync sync", 10: "sync sync word", 11: "sync word word"}
    chunks = [
        Chunk(f"c{ch}-{n:04d}", f"{ch}.pdf", ch, f"{ch}.{n}", None, n, f"{ch}-{n}", f"{text} {n}")
        for ch, text in texts.items()
        for n in range(1, 4)
    ]
    build_index(chunks, fake_embedder, tmp_path)
    return check_search_data(tmp_path, fake_embedder.model)


def search_all_ways(question, data, embedder, k, chapter) -> dict[str, list[SearchResult]]:
    return {
        "vector": vector_search(question, data.collection, embedder, k, chapter),
        "keyword": keyword_search(question, data, k, chapter),
        "hybrid": hybrid_search(question, data, embedder, k, chapter),
    }


def test_available_chapters_come_from_the_built_data(chapters_data):
    assert available_chapters(chapters_data.collection) == {4, 10, 11}


@pytest.mark.parametrize("chapter", [4, 10, 11])
def test_every_search_returns_only_the_chosen_chapter_and_still_k(
    chapters_data, fake_embedder, chapter
):
    # k=3 of 9 chunks: filtering after the top 3 would leave too few for most chapters.
    for method, results in search_all_ways(
        "sync", chapters_data, fake_embedder, 3, chapter
    ).items():
        assert [result.chapter for result in results] == [chapter] * 3, method


def test_without_a_chapter_every_chapter_is_searched(chapters_data, fake_embedder):
    for method, results in search_all_ways("sync", chapters_data, fake_embedder, 20, None).items():
        assert {result.chapter for result in results} == {4, 10, 11}, method


def test_a_chapter_with_no_chunks_gives_no_results(chapters_data, fake_embedder):
    for method, results in search_all_ways("sync", chapters_data, fake_embedder, 3, 6).items():
        assert results == [], method


class StoredVector:
    """Gives a saved chunk's vector for any question, so the test needs no model."""

    def __init__(self, vector):
        self.vector = [float(value) for value in vector]

    def embed_query(self, text: str) -> list[float]:
        return self.vector


def test_the_filter_works_on_the_real_search_data():
    """Skipped on a computer where nothing has been built in data/index/."""
    data = check_search_data(Path("data/index"), get_settings().embedding_model)
    if data is None:
        pytest.skip("No search data built in data/index/; run `uv run python -m rag.ingest`.")
    embedder = StoredVector(data.collection.get(limit=1, include=["embeddings"])["embeddings"][0])
    available = available_chapters(data.collection)
    assert available == AVAILABLE

    for chapter in available:
        # "data" is a common word, so each chapter has at least 20 chunks for every method.
        for method, results in search_all_ways("data", data, embedder, 20, chapter).items():
            assert [result.chapter for result in results] == [chapter] * 20, (chapter, method)


def test_hybrid_search_with_similarity_embeds_once_and_keeps_the_vector_score(
    data, fake_embedder, monkeypatch
):
    asked = []
    embed = fake_embedder.embed_query
    monkeypatch.setattr(
        fake_embedder, "embed_query", lambda text: asked.append(text) or embed(text)
    )
    question = make_chunk(1, TEXTS[1]).embedding_text

    results, similarity = hybrid_search_with_similarity(question, data, fake_embedder)

    assert asked == [question]
    assert similarity == pytest.approx(1.0, abs=1e-4)  # cosine, not the RRF score (max 0.033)
    assert results == hybrid_search(question, data, fake_embedder)
