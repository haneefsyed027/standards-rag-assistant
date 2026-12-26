"""Tests for rag.compare_langchain. Skipped unless the optional packages are installed:
`uv sync --group compare`.
"""

import pytest

from rag.eval import langchain_installed

if not langchain_installed():
    pytest.skip("needs `uv sync --group compare`", allow_module_level=True)

from rag.chunk import Chunk
from rag.compare_langchain import EmbedderAdapter, build_langchain_search, keyword_documents
from rag.index import build_index, check_search_data, chunk_metadata
from rag.llm.base import Embedder

TEXTS = [
    "The minor frame sync pattern is placed at the start of each minor frame.",
    "A recorder shall provide a data download port.",
    "The CRC check word is inserted at the end of each minor frame.",
    "Time words hold the time of day.",
]


@pytest.fixture
def data(tmp_path, fake_embedder):
    chunks = [
        Chunk(f"c4-{n:04d}", "chapter04.pdf", 4, f"4.{n + 1}", f"Title {n}", n, f"4-{n + 1}", text)
        for n, text in enumerate(TEXTS)
    ]
    build_index(chunks, fake_embedder, tmp_path)
    return check_search_data(tmp_path, fake_embedder.model)


def test_adapter_embeds_questions_as_questions():
    class Recorder(Embedder):
        model, dimension = "fake", 1

        def embed_documents(self, texts):
            return [[1.0] for _ in texts]

        def embed_query(self, text):
            return [2.0]  # stands for "with the question prefix"

    adapter = EmbedderAdapter(Recorder())
    assert adapter.embed_query("q") == [2.0]
    assert adapter.embed_documents(["a", "b"]) == [[1.0], [1.0]]


def test_langchain_search_returns_our_chunks_once_each(data, fake_embedder, tmp_path):
    results = build_langchain_search(data, fake_embedder, tmp_path)("CRC check word")

    ids = [result.chunk_id for result in results]
    assert sorted(ids) == ["c4-0000", "c4-0001", "c4-0002", "c4-0003"]  # no chunk twice
    crc = results[ids.index("c4-0002")]
    assert crc.text == TEXTS[2]  # the standard's own words, without the context line
    assert (crc.chapter, crc.section, crc.title, crc.page_label) == (4, "4.3", "Title 2", "4-3")
    assert crc.score is None


@pytest.mark.parametrize(("section", "title"), [("4.2", "Title 1"), (None, None)])
def test_keyword_documents_have_the_same_text_as_our_keyword_search(section, title):
    chunk = Chunk("c4-0001", "chapter04.pdf", 4, section, title, 1, "4-2", TEXTS[1])

    (document,) = keyword_documents({chunk.chunk_id: (chunk.text, chunk_metadata(chunk))})

    assert document.page_content == chunk.embedding_text  # what KeywordIndex.build reads
    assert document.metadata["chunk_id"] == "c4-0001"


def test_langchain_search_respects_k_and_changes_nothing(data, fake_embedder, tmp_path):
    before = data.collection.get(include=["documents", "metadatas", "embeddings"])
    metadata = dict(data.collection.metadata)

    results = build_langchain_search(data, fake_embedder, tmp_path, k=2)("minor frame")

    assert len(results) == 2
    after = check_search_data(tmp_path, fake_embedder.model).collection
    assert dict(after.metadata) == metadata
    now = after.get(include=["documents", "metadatas", "embeddings"])
    assert (now["ids"], now["documents"], now["metadatas"]) == (
        before["ids"],
        before["documents"],
        before["metadatas"],
    )
    assert (now["embeddings"] == before["embeddings"]).all()
