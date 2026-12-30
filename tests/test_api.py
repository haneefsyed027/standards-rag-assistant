"""Tests for the API: `/health`, and `/ask` with a fake search model and LLM (FR-4, FR-7, FR-8).

The search runs for real on a few made-up chunks. There is no network call and no API key.
"""

import logging

import pytest
from conftest import FAKE_KEY
from fastapi.testclient import TestClient
from test_answer import FakeLLM, make_chunk

from rag import service
from rag.api import UNEXPECTED_ERROR_MESSAGE, app
from rag.index import build_index
from rag.llm import EmbeddingError, LLMError
from rag.llm.gemini import MISSING_KEY_MESSAGE
from rag.messages import (
    CHAPTER_NOT_VALID,
    QUESTION_MISSING,
    QUESTION_NOT_READABLE,
    QUESTION_TOO_LONG,
    QUESTION_TOO_SHORT,
)
from rag.startup import PREPARING_MESSAGE, Status

QUESTION = {"text": "What is a minor frame?"}
SECRET = "secret-key-123"  # does not look like a key, so it is only removed if it is the setting


@pytest.fixture
def client(monkeypatch, fake_embedder):
    monkeypatch.setenv("EMBEDDING_MODEL", fake_embedder.model)
    monkeypatch.setenv("NOT_FOUND_THRESHOLD", "0")
    monkeypatch.setattr(service, "get_embedder", lambda *args: fake_embedder)
    with TestClient(app) as client:  # "with" runs the startup code
        yield client


@pytest.fixture
def ready(client, tmp_path, fake_embedder):
    """Search data for Chapter 4 (10 passages) and Chapter 10 (3 passages)."""
    chunks = [make_chunk(4, n) for n in range(10)] + [make_chunk(10, n) for n in range(3)]
    build_index(chunks, fake_embedder, tmp_path / "index")


@pytest.fixture
def llm(monkeypatch):
    llm = FakeLLM()
    monkeypatch.setattr(service, "get_llm", lambda *args: llm)
    return llm


def show(monkeypatch, **fields):
    monkeypatch.setattr(app.state.setup, "status", lambda: Status(**fields))


def ask(client, **fields):
    return client.post("/ask", json=QUESTION | fields)


# Answers


def test_answered(client, ready, llm):
    response = ask(client, chapter=4)
    assert response.status_code == 200
    body = response.json()
    assert body.keys() == {
        "status",
        "reason",
        "message",
        "parts",
        "passages",
        "searched_chapter",
        "unavailable_chapters",
        "format_fallback",
    }
    assert (body["status"], body["reason"], body["searched_chapter"]) == ("answered", None, 4)
    [part] = body["parts"]
    assert part["text"] == "A minor frame has a sync pattern [1]."
    first = body["passages"][0]
    assert part["citations"] == [{key: first[key] for key in first if key != "text"}]
    assert {passage["chapter"] for passage in body["passages"]} == {4}


def test_not_found_is_a_normal_answer_with_the_passages(client, ready, llm):
    llm.reply = "Not found in IRIG 106"
    response = ask(client)
    assert response.status_code == 200
    body = response.json()
    assert (body["status"], body["reason"]) == ("not_found", "model_not_found")
    assert body["parts"] == []
    assert len(body["passages"]) == 8


def test_multi_chapter_answer_has_one_part_per_chapter(client, llm, fake_embedder, tmp_path):
    # Only 4 passages, so all of them are used. Their numbers depend on the search, so ask once
    # to see them.
    chunks = [make_chunk(chapter, n) for chapter in (4, 10) for n in range(2)]
    build_index(chunks, fake_embedder, tmp_path / "index")
    passages = ask(client).json()["passages"]
    number = {passage["chapter"]: passage["number"] for passage in passages}
    llm.reply = "\n".join(f"=== Chapter {ch} ===\nRule [{number[ch]}]." for ch in (4, 10))

    body = ask(client).json()
    assert {part["chapter"] for part in body["parts"]} == {4, 10}
    assert all(part["citations"][0]["chapter"] == part["chapter"] for part in body["parts"])
    assert body["searched_chapter"] is None
    assert body["format_fallback"] is False


def test_the_given_chapter_wins_over_the_question(client, ready, llm):
    body = ask(client, text="minor frame in Chapter 4", chapter=10).json()
    assert body["searched_chapter"] == 10


def test_chapter_null_searches_all_and_an_unknown_chapter_is_reported(client, ready, llm):
    assert ask(client, chapter=None).json()["searched_chapter"] is None
    response = ask(client, chapter=6)
    assert response.status_code == 200
    assert response.json()["unavailable_chapters"] == [6]
    assert response.json()["message"].startswith("Chapter 6 is not included in this assistant")


def test_models_are_created_once_and_a_rebuild_is_used(
    client, ready, llm, monkeypatch, fake_embedder, tmp_path
):
    created = []
    monkeypatch.setattr(
        service, "get_embedder", lambda *args: created.append("embedder") or fake_embedder
    )
    monkeypatch.setattr(service, "get_llm", lambda *args: created.append("llm") or llm)
    for _ in range(3):
        assert ask(client).status_code == 200

    build_index([make_chunk(11, n) for n in range(3)], fake_embedder, tmp_path / "index")
    body = ask(client).json()
    assert {passage["chapter"] for passage in body["passages"]} == {11}
    assert sorted(created) == ["embedder", "llm"]


# The question


@pytest.mark.parametrize(
    ("length", "code"), [(0, 422), (2, 422), (3, 200), (1000, 200), (1001, 422)]
)
def test_question_length_limits(client, ready, llm, length, code):
    assert ask(client, text="x" * length).status_code == code


def test_ask_rejects_empty_question_even_when_not_ready(client):
    assert ask(client, text="").status_code == 422


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"text": "hi"}, QUESTION_TOO_SHORT),
        ({"text": "  a \n "}, QUESTION_TOO_SHORT),  # spaces don't count
        ({"text": "x" * 1001}, QUESTION_TOO_LONG),
        ({}, QUESTION_MISSING),
        ({"text": None}, QUESTION_MISSING),
        ({"text": 5}, QUESTION_MISSING),
        (QUESTION | {"chapter": "four"}, CHAPTER_NOT_VALID),
        (QUESTION | {"chapter": "9" * 5000}, CHAPTER_NOT_VALID),
        (QUESTION | {"chapter": 4.5}, CHAPTER_NOT_VALID),
        (QUESTION | {"chapter": [4]}, CHAPTER_NOT_VALID),
        (QUESTION | {"chapter": 0}, CHAPTER_NOT_VALID),
        (QUESTION | {"chapter": -1}, CHAPTER_NOT_VALID),
        ({"text": "hi", "chapter": "four"}, QUESTION_TOO_SHORT),  # only the first problem
        ([], QUESTION_NOT_READABLE),
    ],
)
def test_a_question_that_is_not_valid_gets_a_plain_message(client, body, message):
    response = client.post("/ask", json=body)
    assert response.status_code == 422
    assert response.json() == {"status": "error", "message": message}


@pytest.mark.parametrize(
    ("body", "code", "message"),
    [
        (b"not json", 422, QUESTION_NOT_READABLE),
        (b"", 422, QUESTION_NOT_READABLE),
        (b'{"text": "What is a frame?", "chapter": NaN}', 422, CHAPTER_NOT_VALID),
        (b'{"text": "\xff\xfe"}', 400, QUESTION_NOT_READABLE),  # not UTF-8
    ],
)
def test_a_request_that_cannot_be_read_gets_a_plain_message(client, body, code, message):
    response = client.post("/ask", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == code
    assert response.json() == {"status": "error", "message": message}


def test_other_http_errors_are_not_changed(client):
    assert client.get("/nothing-here").status_code == 404
    assert client.get("/ask").status_code == 405


def test_spaces_at_the_ends_are_never_searched_or_sent(
    client, ready, llm, monkeypatch, fake_embedder
):
    searched = []
    embed_query = fake_embedder.embed_query
    monkeypatch.setattr(
        fake_embedder, "embed_query", lambda text: searched.append(text) or embed_query(text)
    )
    assert ask(client, text="  \n What is a minor frame? \t ").status_code == 200
    assert searched == ["What is a minor frame?"]
    [(prompt, _)] = llm.calls
    assert prompt.endswith("\nQuestion: What is a minor frame?\n")


# Not ready


def test_health_when_ready(client, ready):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "message": "Ready to answer questions."}


def test_not_ready_gives_503_with_the_same_message_from_both(client, monkeypatch):
    body = {"status": "preparing", "message": "Please wait.", "done": 300, "total": 789}
    show(monkeypatch, **body)

    for response in (client.get("/health"), ask(client)):
        assert response.status_code == 503
        assert response.json() == body


def test_becoming_ready_during_the_check_never_replies_ready_to_a_question(client, monkeypatch):
    show(monkeypatch, status="ready", message="Ready to answer questions.")
    response = ask(client)  # nothing is built, so the service says "not ready"
    assert response.status_code == 503
    assert response.json() == {"status": "preparing", "message": PREPARING_MESSAGE}


def test_starting_without_pdfs_says_where_to_download_them(client):
    body = client.get("/health").json()
    assert body["status"] == "pdfs_missing"
    assert "https://www.trmc.osd.mil/wiki/x/V6H9Ew" in body["message"]


# Failures


def test_missing_key(client, ready):  # conftest.py sets an empty key
    response = ask(client)
    assert response.status_code == 503
    assert response.json() == {"status": "error", "message": MISSING_KEY_MESSAGE}
    assert ".env" in MISSING_KEY_MESSAGE
    assert client.get("/health").status_code == 200


@pytest.fixture
def secret_key(monkeypatch, client):
    monkeypatch.setenv("GEMINI_API_KEY", SECRET)


def failing(message: str, error: type[Exception]) -> Exception:
    """An error as the providers raise it, caused by one with details nobody should see."""
    exc = error(message)
    exc.__cause__ = ConnectionError(f"failed with {SECRET} and {FAKE_KEY}")
    return exc


def check_failure(response, caplog, code: int, message: str) -> None:
    assert response.status_code == code
    assert response.json() == {"status": "error", "message": message}
    assert "Question not answered" in caplog.text
    assert "failed with [removed] and [removed]" in caplog.text  # the rest of the text is kept
    for text in (response.text, caplog.text):
        assert SECRET not in text
        assert FAKE_KEY not in text
        assert "Traceback" not in text


def test_llm_failure(client, ready, llm, caplog, secret_key):
    llm.reply = failing("The limit was reached. Wait a minute.", LLMError)
    with caplog.at_level(logging.DEBUG):
        response = ask(client)
    check_failure(response, caplog, 502, "The limit was reached. Wait a minute.")


def test_empty_reply_from_the_llm(client, ready, llm):
    llm.reply = ""
    assert ask(client).status_code == 502


def test_search_model_failure(client, ready, llm, caplog, monkeypatch, fake_embedder, secret_key):
    def fail(text):
        raise failing("The search model stopped.", EmbeddingError)

    monkeypatch.setattr(fake_embedder, "embed_query", fail)
    with caplog.at_level(logging.DEBUG):
        response = ask(client)
    check_failure(response, caplog, 503, "The search model stopped.")


def test_unexpected_error(client, ready, llm, caplog, secret_key):
    llm.reply = RuntimeError(f"failed with {SECRET} and {FAKE_KEY}")
    with caplog.at_level(logging.DEBUG):
        response = ask(client)
    check_failure(response, caplog, 500, UNEXPECTED_ERROR_MESSAGE)


# The /docs page


def test_docs_describe_the_answer(client):
    schema = client.get("/openapi.json").json()
    responses = schema["paths"]["/ask"]["post"]["responses"]
    ok = responses["200"]["content"]["application/json"]["schema"]
    assert ok == {"$ref": "#/components/schemas/AnswerResult"}
    assert {"400", "422", "500", "502", "503"} <= responses.keys()
    invalid = responses["422"]["content"]["application/json"]["schema"]
    assert invalid == {"$ref": "#/components/schemas/ErrorMessage"}
    assert "Answer" not in schema["components"]["schemas"]
