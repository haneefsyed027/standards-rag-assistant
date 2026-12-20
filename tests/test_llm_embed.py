"""Tests for rag.llm.embed (FR-12, ADR 0007).

A fake model class stands in for fastembed's `TextEmbedding`, so nothing is downloaded.
"""

from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from rag.llm import Embedder, EmbeddingError, FastEmbedEmbedder, embed, get_embedder
from rag.llm.embed import BGE_QUERY_PREFIX

BGE = "BAAI/bge-small-en-v1.5"


class FakeTextEmbedding:
    """Stands in for `fastembed.TextEmbedding`; records what it is given."""

    supported: ClassVar = [{"model": BGE}, {"model": "other/model"}]
    load_error: Exception | None = None
    embed_error: Exception | None = None

    def __init__(self, model_name, cache_dir):
        if self.load_error:
            raise self.load_error
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.embedding_size = 3
        self.calls: list[list[str]] = []

    @classmethod
    def list_supported_models(cls):
        return cls.supported

    def embed(self, texts):
        if self.embed_error:
            raise self.embed_error
        self.calls.append(list(texts))
        return (np.array([len(text), 0.0, 1.0], dtype=np.float32) for text in texts)


def make_embedder(model=BGE, **fake_attrs) -> FastEmbedEmbedder:
    fake_class = type("Fake", (FakeTextEmbedding,), fake_attrs)
    return FastEmbedEmbedder(model=model, cache_dir=Path("cache"), model_class=fake_class)


def test_loads_the_model_into_the_cache_folder():
    embedder = make_embedder()
    assert embedder.model == BGE
    assert embedder.dimension == 3
    assert embedder._model.model_name == BGE
    assert embedder._model.cache_dir == "cache"


def test_documents_get_no_prefix_and_come_back_as_lists():
    embedder = make_embedder()
    vectors = embedder.embed_documents(["ab", "abcd"])
    assert vectors == [[2.0, 0.0, 1.0], [4.0, 0.0, 1.0]]
    assert all(type(value) is float for value in vectors[0])
    assert embedder._model.calls == [["ab", "abcd"]]


def test_bge_query_gets_the_search_prefix_once():
    embedder = make_embedder()
    vector = embedder.embed_query("What is a minor frame?")
    assert embedder._model.calls == [[BGE_QUERY_PREFIX + "What is a minor frame?"]]
    assert vector == [float(len(BGE_QUERY_PREFIX + "What is a minor frame?")), 0.0, 1.0]


def test_model_without_a_known_prefix_gets_the_query_as_is():
    embedder = make_embedder(model="other/model")
    embedder.embed_query("question")
    assert embedder._model.calls == [["question"]]


def test_model_names_are_matched_without_case():
    assert make_embedder(model="baai/BGE-small-en-v1.5")._model.model_name == (
        "baai/BGE-small-en-v1.5"
    )


def test_unsupported_model_names_the_setting():
    with pytest.raises(EmbeddingError, match="EMBEDDING_MODEL") as info:
        make_embedder(model="nope/model")
    assert "nope/model" in str(info.value)


def test_download_failure_gives_plain_message_and_keeps_the_cause():
    cause = OSError("connection refused at 10.0.0.1")
    with pytest.raises(EmbeddingError, match="internet connection") as info:
        make_embedder(load_error=cause)
    assert info.value.__cause__ is cause
    assert "10.0.0.1" not in str(info.value)


def test_failure_while_embedding_gives_plain_message():
    embedder = make_embedder()
    embedder._model.embed_error = RuntimeError("onnxruntime: bad node 17")
    with pytest.raises(EmbeddingError, match="Run uv run python -m rag.ingest") as info:
        embedder.embed_documents(["text"])
    assert "onnxruntime" not in str(info.value)


def test_get_embedder_returns_a_fastembed_embedder(monkeypatch):
    monkeypatch.setattr(embed, "TextEmbedding", FakeTextEmbedding)
    embedder = get_embedder(BGE, Path("cache"))
    assert isinstance(embedder, Embedder)
    assert isinstance(embedder, FastEmbedEmbedder)
    assert embedder.model == BGE
