"""Tests for rag.retrieve: vector, keyword and hybrid search (FR-9, NFR-1).

They build a few made-up chunks into a real Chroma database in a temporary folder, with
`FakeEmbedder`, so no model is downloaded and the real search data is never touched.
"""

import pytest

from rag.chunk import Chunk
from rag.index import build_index, check_search_data
from rag.retrieve import (
    SearchResult,
    hybrid_search,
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
