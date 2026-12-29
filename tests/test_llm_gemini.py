import socket
import time
from types import SimpleNamespace

import pytest
from google.genai import errors

from rag.llm import GeminiLLM, LLMError
from rag.llm.gemini import (
    BAD_KEY_MESSAGE,
    GENERIC_MESSAGE,
    MISSING_KEY_MESSAGE,
    MODEL_NOT_FOUND_MESSAGE,
    RATE_LIMIT_MESSAGE,
)

FAKE_KEY = "fake-key-123"


class FakeModels:
    """Stands in for `client.models`; records calls and returns canned replies."""

    def __init__(self, text="hello", pieces=("a", None, "b"), error=None):
        self.text = text
        self.pieces = pieces
        self.error = error
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error:
            raise self.error
        return SimpleNamespace(text=self.text)

    def generate_content_stream(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error:
            raise self.error
        return iter(SimpleNamespace(text=p) for p in self.pieces)


def make_llm(**fake_kwargs):
    models = FakeModels(**fake_kwargs)
    llm = GeminiLLM(model="gemini-test", api_key=FAKE_KEY, client=SimpleNamespace(models=models))
    return llm, models


def test_generate_returns_text_and_sends_settings():
    llm, models = make_llm(text="the answer")
    assert llm.generate("question?", system="be strict") == "the answer"
    call = models.calls[0]
    assert call["model"] == "gemini-test"
    assert call["contents"] == "question?"
    assert call["config"].system_instruction == "be strict"
    assert call["config"].temperature == 0


def test_generate_returns_empty_string_when_model_sends_no_text():
    llm, _ = make_llm(text=None)
    assert llm.generate("question?") == ""


def test_stream_yields_pieces_in_order_and_skips_empty_ones():
    llm, _ = make_llm(pieces=("Minor ", None, "", "Frame"))
    assert list(llm.stream("question?")) == ["Minor ", "Frame"]


def test_missing_key_raises_plain_message():
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiLLM(model="gemini-test", api_key="")
    assert "GEMINI_API_KEY" in MISSING_KEY_MESSAGE


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (errors.ClientError(429, {"error": {"message": "quota"}}), RATE_LIMIT_MESSAGE),
        (errors.ClientError(403, {"error": {"message": "denied"}}), BAD_KEY_MESSAGE),
        (errors.ClientError(400, {"error": {"message": "API key not valid"}}), BAD_KEY_MESSAGE),
        (errors.ClientError(404, {"error": {"message": "gone"}}), MODEL_NOT_FOUND_MESSAGE),
        (errors.ServerError(500, {"error": {"message": "boom"}}), GENERIC_MESSAGE),
        (ConnectionError(f"failed with key {FAKE_KEY}"), GENERIC_MESSAGE),
    ],
)
def test_sdk_errors_become_llm_error_without_key(error, expected):
    llm, _ = make_llm(error=error)
    with pytest.raises(LLMError) as info:
        llm.generate("question?")
    assert str(info.value) == expected
    assert FAKE_KEY not in str(info.value)
    assert info.value.__cause__ is error


def test_stream_errors_become_llm_error():
    llm, _ = make_llm(error=errors.ClientError(429, {"error": {"message": "quota"}}))
    with pytest.raises(LLMError, match="limit"):
        list(llm.stream("question?"))


def test_a_stalled_connection_gives_up_after_the_timeout(monkeypatch):
    """The real SDK talks to a local server that accepts the connection but never replies."""
    with socket.create_server(("127.0.0.1", 0)) as server:
        url = f"http://127.0.0.1:{server.getsockname()[1]}"
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", url)
        llm = GeminiLLM(model="gemini-test", api_key=FAKE_KEY, timeout_seconds=0.5)
        start = time.perf_counter()
        with pytest.raises(LLMError, match=GENERIC_MESSAGE) as info:
            llm.generate("question?")
        assert 0.4 < time.perf_counter() - start < 10
    assert "timeout" in type(info.value.__cause__).__name__.lower()
