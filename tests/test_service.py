"""Tests for rag.service: what is created or read once, and what a rebuild changes (ADR 0015)."""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from test_answer import FakeLLM, make_chunk

from rag import index
from rag import service as service_module
from rag.config import get_settings
from rag.index import COLLECTION, build_index, current_build_id, open_client
from rag.llm import EmbeddingError, LLMError
from rag.llm.gemini import MISSING_KEY_MESSAGE
from rag.service import AnswerService, SearchNotReady


def count_calls(monkeypatch, name: str, replacement=None, delay: float = 0) -> list[tuple]:
    """Record the calls to a function used by rag.service, and optionally replace it."""
    original = replacement or getattr(service_module, name)
    calls = []

    def counted(*args):
        calls.append(args)
        time.sleep(delay)  # gives other threads time to get in, if there were no lock
        return original(*args)

    monkeypatch.setattr(service_module, name, counted)
    return calls


@pytest.fixture
def build(tmp_path, monkeypatch, fake_embedder):
    """A function that builds the search data for the chapters given."""
    monkeypatch.setenv("EMBEDDING_MODEL", fake_embedder.model)
    monkeypatch.setenv("NOT_FOUND_THRESHOLD", "0")

    def run(*chapters: int) -> None:
        chunks = [make_chunk(chapter, n) for chapter in chapters for n in range(5)]
        build_index(chunks, fake_embedder, tmp_path / "index")

    return run


@pytest.fixture
def use_fakes(monkeypatch, fake_embedder):
    monkeypatch.setattr(service_module, "get_embedder", lambda *args: fake_embedder)
    monkeypatch.setattr(service_module, "get_llm", lambda *args: FakeLLM())


def test_simultaneous_first_questions_create_and_read_everything_once(
    build, monkeypatch, fake_embedder
):
    build(4)
    embedders = count_calls(monkeypatch, "get_embedder", lambda *args: fake_embedder, delay=0.05)
    llms = count_calls(monkeypatch, "get_llm", lambda *args: FakeLLM(), delay=0.05)
    checks = count_calls(monkeypatch, "check_search_data", delay=0.05)
    chapters = count_calls(monkeypatch, "available_chapters")
    service = AnswerService(get_settings())
    assert (embedders, llms) == ([], [])  # nothing slow at startup

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(service.ask, ["minor frame rule"] * 16))

    assert {result.status for result in results} == {"answered"}
    assert [len(calls) for calls in (embedders, llms, checks, chapters)] == [1, 1, 1, 1]


def test_a_rebuild_is_noticed_even_within_the_same_second(build, use_fakes, monkeypatch):
    service = AnswerService(get_settings())
    real_datetime = index.datetime

    class FixedClock:
        """Every build gets the same `built_at`, so only the collection id differs."""

        @staticmethod
        def now(tz):
            return real_datetime(2026, 1, 1, tzinfo=tz)

    monkeypatch.setattr(index, "datetime", FixedClock)

    build(4)
    first = service.search_data()
    assert service.search_data() is first
    assert {p.chapter for p in service.ask("minor frame rule").passages} == {4}

    build(10)
    second = service.search_data()
    assert first.data.keywords.built_at == second.data.keywords.built_at
    assert second.chapters == {10}
    assert {p.chapter for p in service.ask("minor frame rule").passages} == {10}


def test_a_rebuild_during_a_question_uses_the_new_data(build, use_fakes, fake_embedder):
    build(4)
    service = AnswerService(get_settings())
    embed = fake_embedder.embed_query
    rebuilds = []

    def rebuild_first(text):  # the search has the old collection in hand at this point
        if not rebuilds:
            rebuilds.append(1)
            build(10)
        return embed(text)

    fake_embedder.embed_query = rebuild_first
    assert {p.chapter for p in service.ask("minor frame rule").passages} == {10}


def test_data_deleted_during_a_question_is_not_ready(build, use_fakes, fake_embedder, tmp_path):
    build(4)
    service = AnswerService(get_settings())

    def delete_first(text):
        open_client(tmp_path / "index").delete_collection(COLLECTION)
        return [0.5] * 8

    fake_embedder.embed_query = delete_first
    with pytest.raises(SearchNotReady):
        service.ask("minor frame rule")
    assert service.search_data() is None


def test_other_errors_are_not_tried_again(build, use_fakes, monkeypatch):
    build(4)

    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("a bug")

    monkeypatch.setattr(service_module, "answer_question", fail)
    with pytest.raises(RuntimeError):
        AnswerService(get_settings()).ask("minor frame rule")
    assert calls == [1]


def test_nothing_built_is_not_ready_and_creates_no_files(tmp_path):
    assert AnswerService(get_settings()).search_data() is None
    assert current_build_id(tmp_path / "index") is None
    assert not (tmp_path / "index").exists()


def test_a_key_added_to_the_env_file_works_without_a_restart(tmp_path, monkeypatch):
    """Uses a real .env file and the real get_settings, to show that nothing keeps the old key."""
    monkeypatch.chdir(tmp_path)  # .env is read from the current folder
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY=\n", encoding="utf-8")
    service = AnswerService(get_settings())
    with pytest.raises(LLMError, match=MISSING_KEY_MESSAGE):
        service.llm()

    env.write_text("GEMINI_API_KEY=fake-key\nLLM_TIMEOUT_SECONDS=12\n", encoding="utf-8")
    calls = count_calls(monkeypatch, "get_llm")
    llm = service.llm()
    assert service.llm() is llm
    [(_, _, key, timeout)] = calls
    assert (key, timeout) == ("fake-key", 12)


def test_loading_the_search_model_is_tried_again_after_an_error(monkeypatch, fake_embedder):
    replies = [EmbeddingError("No connection."), fake_embedder]

    def load(*args):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(service_module, "get_embedder", load)
    service = AnswerService(get_settings())
    with pytest.raises(EmbeddingError):
        service.embedder()
    assert service.embedder() is fake_embedder
