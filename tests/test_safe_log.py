"""Tests for rag.safe_log: an API key must never reach the log (NFR-7, ADR 0016)."""

import pytest
from conftest import FAKE_KEY

from rag import safe_log
from rag.safe_log import MAX_LENGTH, describe_error, error_for_log, redact, traceback_for_log

LONG_TOKEN = "ya29" + "a0Bc1De2Fg3Hi4Jk5Lm6No7Pq8Rs9Tu"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"API key {FAKE_KEY} is not valid.", "API key [removed] is not valid."),
        (
            f"GET https://x.com/v1?key={FAKE_KEY}&alt=json",
            "GET https://x.com/v1?key=[removed]&alt=json",
        ),
        ("https://x.com/?api_key=short1&page=2", "https://x.com/?api_key=[removed]&page=2"),
        ("{'x-goog-api-key': 'short1', 'a': 'b'}", "{'x-goog-api-key': '[removed]', 'a': 'b'}"),
        ("GEMINI_API_KEY=short1", "GEMINI_API_KEY=[removed]"),
        ("Authorization: Bearer abc.def", "Authorization: Bearer [removed]"),
        (f"sent {LONG_TOKEN}, refused", "sent [removed], refused"),
        (f"sent AQ.{LONG_TOKEN}", "sent AQ.[removed]"),
        (f"{FAKE_KEY} {FAKE_KEY}", "[removed] [removed]"),
    ],
)
def test_anything_like_a_key_is_removed(text, expected):
    assert redact(text, "") == expected


def test_the_actual_key_is_removed_even_if_it_does_not_look_like_one():
    assert (
        redact("refused my-key, twice: my-key", "my-key") == "refused [removed], twice: [removed]"
    )


@pytest.mark.parametrize("secret", ["", None, "  "])
def test_an_empty_key_changes_nothing(secret):
    assert redact("The limit  was reached.", secret) == "The limit  was reached."


@pytest.mark.parametrize(
    "text",
    [
        "404 NOT_FOUND. models/gemini-3.5-flash-lite is not found",
        "KeyError: 'chapter'",
        "BAAI/bge-small-en-v1.5",
        "[Errno 28] No space left on device: 'data/index/keywords.json'",
        "",
    ],
)
def test_normal_error_text_is_kept(text):
    assert redact(text, "my-key") == text


def raised(error: Exception, cause: Exception | None = None) -> Exception:
    """`error` after it was really raised, so it has a stack trace."""
    try:
        raise error from cause
    except type(error) as exc:
        return exc


def test_describe_error_has_the_causes_on_one_line():
    exc = raised(ValueError("not\nanswered"), OSError(f"refused {FAKE_KEY}"))
    assert describe_error(exc, "") == (
        "ValueError: not answered; caused by OSError: refused [removed]"
    )
    assert describe_error(ValueError(), "") == "ValueError"


def test_an_error_that_causes_itself_does_not_loop_forever():
    first, second = ValueError("a"), ValueError("b")
    first.__cause__, second.__cause__ = second, first
    assert describe_error(first, "").count("ValueError") == safe_log.MAX_CAUSES


@pytest.mark.parametrize("before", range(MAX_LENGTH - 60, MAX_LENGTH + 5))
def test_no_part_of_a_key_is_left_where_a_long_text_is_cut(before):
    line = describe_error(ValueError("." * before + FAKE_KEY + "." * 100), "")
    assert len(line) == MAX_LENGTH + len("...")
    assert "AIza" not in line


def test_the_key_in_the_settings_is_removed(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "my-key")
    exc = raised(ValueError("failed"), OSError("refused my-key"))
    assert error_for_log(exc) == "ValueError: failed; caused by OSError: refused [removed]"
    trace = traceback_for_log(exc)
    assert "Traceback" in trace
    assert "refused [removed]" in trace
    assert "my-key" not in trace


def test_only_the_type_is_logged_if_the_settings_cannot_be_read(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "not a number")
    exc = raised(ValueError("refused my-key"))
    assert error_for_log(exc) == traceback_for_log(exc) == "ValueError"
