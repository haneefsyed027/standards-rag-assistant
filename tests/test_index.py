"""Tests for rag.index (FR-3, ADR 0007, ADR 0008).

They use a real Chroma database in a temporary folder (local, no network) and `FakeEmbedder`, so
no model is downloaded.
"""

import json

import pytest

from rag import index
from rag.chunk import MAX_TOKENS, OVERLAP_TOKENS, Chunk
from rag.index import (
    COLLECTION,
    IndexBuildError,
    build_index,
    check_search_data,
    chunk_metadata,
    embed_chunks,
    open_client,
)
from rag.keyword import KEYWORDS_FILE, KeywordIndex
from rag.llm.base import EmbeddingError


def make_chunk(n: int, chapter: int = 4, section: str | None = "4.1", **changes) -> Chunk:
    fields = {
        "chunk_id": f"c{chapter}-{n:04d}",
        "source": f"chapter{chapter:02d}.pdf",
        "chapter": chapter,
        "section": section,
        "title": "General" if section else None,
        "page_index": 10 + n,
        "page_label": f"{chapter}-{n + 1}",
        "text": f"Passage number {n} of chapter {chapter}.",
    }
    return Chunk(**{**fields, **changes})


def stored(index_dir):
    """Everything saved in the collection, as {id: (document, metadata)}."""
    collection = open_client(index_dir).get_collection(COLLECTION)
    result = collection.get(include=["documents", "metadatas"])
    return dict(zip(result["ids"], zip(result["documents"], result["metadatas"], strict=True)))


def test_chunk_metadata_keeps_citation_fields():
    assert chunk_metadata(make_chunk(0)) == {
        "source": "chapter04.pdf",
        "chapter": 4,
        "page_index": 10,
        "section": "4.1",
        "title": "General",
        "page_label": "4-1",
    }


def test_chunk_metadata_leaves_out_empty_fields():
    chunk = make_chunk(0, section=None, page_label=None)
    assert chunk_metadata(chunk) == {"source": "chapter04.pdf", "chapter": 4, "page_index": 10}


def test_embed_chunks_uses_the_context_line_and_reports_progress(fake_embedder, monkeypatch):
    monkeypatch.setattr(index, "EMBED_BATCH", 2)
    chunks = [make_chunk(n) for n in range(5)]
    progress = []

    vectors = embed_chunks(
        chunks, fake_embedder, lambda done, total: progress.append((done, total))
    )

    assert vectors == [fake_embedder.embed_query(chunk.embedding_text) for chunk in chunks]
    assert fake_embedder.batches == [2, 2, 1]
    assert progress == [(2, 5), (4, 5), (5, 5)]


def test_build_saves_every_chunk_with_text_and_metadata(tmp_path, fake_embedder):
    chunks = [make_chunk(0), make_chunk(1, section=None), make_chunk(0, chapter=9, section="9.2")]

    assert build_index(chunks, fake_embedder, tmp_path) == 3

    saved = stored(tmp_path)
    assert set(saved) == {"c4-0000", "c4-0001", "c9-0000"}
    document, metadata = saved["c4-0000"]
    assert document == "Passage number 0 of chapter 4."  # the text without the context line
    assert metadata == chunk_metadata(chunks[0])
    assert "section" not in saved["c4-0001"][1]


def test_build_records_the_model_and_chunk_settings(tmp_path, fake_embedder):
    build_index([make_chunk(0)], fake_embedder, tmp_path)

    collection = open_client(tmp_path).get_collection(COLLECTION)
    assert collection.metadata["embedding_model"] == "fake/embedder"
    assert collection.metadata["dimension"] == 8
    assert collection.metadata["max_tokens"] == MAX_TOKENS
    assert collection.metadata["overlap_tokens"] == OVERLAP_TOKENS
    assert collection.metadata["chunk_count"] == 1
    assert collection.metadata["built_at"].endswith("+00:00")


def test_vectors_are_compared_by_angle_not_length(tmp_path, fake_embedder):
    build_index([make_chunk(0)], fake_embedder, tmp_path)

    collection = open_client(tmp_path).get_collection(COLLECTION)
    vector = fake_embedder.embed_query(make_chunk(0).embedding_text)
    longer = [2 * value for value in vector]  # same direction, twice as long
    result = collection.query(query_embeddings=[longer], n_results=1)
    assert result["distances"][0][0] == pytest.approx(0.0, abs=1e-6)


def test_saved_vectors_can_be_searched(tmp_path, fake_embedder):
    chunks = [make_chunk(n) for n in range(3)]
    build_index(chunks, fake_embedder, tmp_path)

    collection = open_client(tmp_path).get_collection(COLLECTION)
    query = fake_embedder.embed_query(chunks[1].embedding_text)
    result = collection.query(query_embeddings=[query], n_results=1)
    assert result["ids"] == [["c4-0001"]]


def test_building_twice_gives_no_duplicates(tmp_path, fake_embedder):
    chunks = [make_chunk(n) for n in range(4)]
    build_index(chunks, fake_embedder, tmp_path)
    assert build_index(chunks, fake_embedder, tmp_path) == 4
    assert len(stored(tmp_path)) == 4


def test_a_smaller_rebuild_removes_chunks_that_no_longer_exist(tmp_path, fake_embedder):
    build_index([make_chunk(n) for n in range(4)], fake_embedder, tmp_path)
    build_index([make_chunk(n, text=f"New {n}") for n in range(2)], fake_embedder, tmp_path)

    saved = stored(tmp_path)
    assert set(saved) == {"c4-0000", "c4-0001"}
    assert saved["c4-0000"][0] == "New 0"


def test_if_embedding_fails_the_earlier_build_is_kept(tmp_path, fake_embedder):
    build_index([make_chunk(n) for n in range(3)], fake_embedder, tmp_path)
    fake_embedder.fail = True

    with pytest.raises(EmbeddingError):
        build_index([make_chunk(0)], fake_embedder, tmp_path)

    assert len(stored(tmp_path)) == 3


def test_repeated_chunk_ids_are_refused_before_anything_changes(tmp_path, fake_embedder, caplog):
    with pytest.raises(IndexBuildError, match="a fault in the app") as info:
        build_index([make_chunk(0), make_chunk(0)], fake_embedder, tmp_path)
    assert "c4-0000" in caplog.text  # for the developer, not the user
    assert "c4-0000" not in str(info.value)
    assert fake_embedder.batches == []


def test_no_chunks_gives_plain_message(tmp_path, fake_embedder):
    with pytest.raises(IndexBuildError, match="data/raw"):
        build_index([], fake_embedder, tmp_path)


def test_save_failure_gives_plain_message_and_keeps_the_cause(tmp_path, fake_embedder, monkeypatch):
    cause = PermissionError("database is locked")

    def fail(index_dir):
        raise cause

    monkeypatch.setattr(index, "open_client", fail)
    with pytest.raises(IndexBuildError, match="Close any other program") as info:
        build_index([make_chunk(0)], fake_embedder, tmp_path)
    assert info.value.__cause__ is cause


# Keywords, built in the same step (ADR 0008)


def test_keywords_and_vectors_come_from_the_same_build(tmp_path, fake_embedder):
    chunks = [make_chunk(0), make_chunk(1), make_chunk(0, chapter=9, section="9.2")]
    build_index(chunks, fake_embedder, tmp_path)

    keywords = KeywordIndex.load(tmp_path)
    assert set(keywords.chunk_ids) == set(stored(tmp_path))
    collection = open_client(tmp_path).get_collection(COLLECTION)
    assert keywords.built_at == collection.metadata["built_at"]
    assert not list(tmp_path.glob("*.tmp"))


def test_a_smaller_rebuild_removes_old_keywords(tmp_path, fake_embedder):
    build_index([make_chunk(n) for n in range(4)], fake_embedder, tmp_path)
    build_index([make_chunk(0, text="Replaced")], fake_embedder, tmp_path)

    keywords = KeywordIndex.load(tmp_path)
    assert keywords.chunk_ids == ["c4-0000"]
    assert keywords.search("passage") == []


def test_if_embedding_fails_the_earlier_keywords_are_kept(tmp_path, fake_embedder):
    build_index([make_chunk(n) for n in range(3)], fake_embedder, tmp_path)
    fake_embedder.fail = True

    with pytest.raises(EmbeddingError):
        build_index([make_chunk(0)], fake_embedder, tmp_path)

    assert len(KeywordIndex.load(tmp_path).chunk_ids) == 3


def test_if_saving_keywords_fails_the_earlier_build_is_kept(tmp_path, fake_embedder, monkeypatch):
    build_index([make_chunk(n) for n in range(3)], fake_embedder, tmp_path)
    before = (tmp_path / KEYWORDS_FILE).read_bytes()

    def fail(self, path):
        raise OSError("disk full")

    monkeypatch.setattr(KeywordIndex, "save", fail)
    with pytest.raises(IndexBuildError, match="free disk space"):
        build_index([make_chunk(0)], fake_embedder, tmp_path)

    assert len(stored(tmp_path)) == 3
    assert (tmp_path / KEYWORDS_FILE).read_bytes() == before


# Is the saved data ready to search? (FR-8, ADR 0009)

MODEL = "fake/embedder"


def edit_keywords(index_dir, **changes):
    path = index_dir / KEYWORDS_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, **changes}), encoding="utf-8")


def test_a_complete_build_is_ready_and_returned_opened(tmp_path, fake_embedder):
    build_index([make_chunk(0), make_chunk(1)], fake_embedder, tmp_path)

    data = check_search_data(tmp_path, MODEL)
    assert data.keywords.chunk_ids == ["c4-0000", "c4-0001"]
    assert data.collection.count() == 2


def test_nothing_built_is_not_ready_and_creates_no_files(tmp_path):
    assert check_search_data(tmp_path / "index", MODEL) is None
    assert not (tmp_path / "index").exists()


def test_damaged_keywords_are_not_ready(tmp_path, fake_embedder):
    build_index([make_chunk(0)], fake_embedder, tmp_path)
    (tmp_path / KEYWORDS_FILE).write_text("{ half a file")
    assert check_search_data(tmp_path, MODEL) is None


def test_a_missing_collection_is_not_ready(tmp_path, fake_embedder):
    build_index([make_chunk(0)], fake_embedder, tmp_path)
    open_client(tmp_path).delete_collection(COLLECTION)
    assert check_search_data(tmp_path, MODEL) is None


def test_parts_from_different_builds_are_not_ready(tmp_path, fake_embedder):
    build_index([make_chunk(0)], fake_embedder, tmp_path)
    edit_keywords(tmp_path, built_at="2020-01-01T00:00:00+00:00")
    assert check_search_data(tmp_path, MODEL) is None


def test_different_numbers_of_chunks_are_not_ready(tmp_path, fake_embedder):
    build_index([make_chunk(0), make_chunk(1)], fake_embedder, tmp_path)
    open_client(tmp_path).get_collection(COLLECTION).delete(ids=["c4-0001"])
    assert check_search_data(tmp_path, MODEL) is None


def test_fewer_keywords_than_vectors_is_not_ready(tmp_path, fake_embedder):
    build_index([make_chunk(0), make_chunk(1)], fake_embedder, tmp_path)
    edit_keywords(tmp_path, chunk_count=1, chunk_ids=["c4-0000"], lengths=[5])
    assert check_search_data(tmp_path, MODEL) is None


def test_data_made_with_another_model_is_not_ready(tmp_path, fake_embedder):
    build_index([make_chunk(0)], fake_embedder, tmp_path)
    assert check_search_data(tmp_path, "other/model") is None
