"""Tests for rag.retrieve: vector and keyword search (FR-9, NFR-1).

They build a few made-up chunks into a real Chroma database in a temporary folder, with
`FakeEmbedder`, so no model is downloaded and the real search data is never touched.
"""

import pytest

from rag.chunk import Chunk
from rag.index import build_index, check_search_data
from rag.retrieve import SearchResult, keyword_search, vector_search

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
