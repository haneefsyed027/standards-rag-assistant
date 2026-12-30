"""Describe an error for the log, without the API key or anything that looks like one (NFR-7).

The text of an error helps to find its cause, but it can contain a key, for example inside a URL.
So every error text goes through `redact` before it is logged (ADR 0016).
"""

import re
import traceback

from rag.config import get_settings

REMOVED = "[removed]"
MAX_LENGTH = 500  # characters of error text in one log line
MAX_CAUSES = 5  # errors described in one line: the error itself and what caused it

# Google API keys start with "AIza" and have 39 characters. Shorter ones may have been cut off.
GOOGLE_KEY_RE = re.compile(r"AIza[\w-]{10,}")
# "key=...", "api_key: ...", "'token': '...'". The name is kept and the value is removed,
# unless an earlier step already did that.
NAMED_SECRET_RE = re.compile(
    r"((?:key|token|secret|password|signature|credential)[\"']?\s*[=:]\s*[\"']?)"
    r"(?!\[removed\])[^\s\"'&,;)}\]]+",
    re.IGNORECASE,
)
BEARER_RE = re.compile(r"(bearer\s+)[^\s\"',]+", re.IGNORECASE)
# 30 or more letters, digits, "_" or "-" in a row, with at least one letter and one digit.
LONG_TOKEN_RE = re.compile(r"(?<![\w-])(?=[\w-]*\d)(?=[\w-]*[A-Za-z])[\w-]{30,}")


def redact(text: str, secret: str | None) -> str:
    """Return `text` with `secret` and anything that looks like a key replaced by "[removed]".

    An empty `secret` is skipped: replacing "" would put "[removed]" between all characters.
    """
    if secret and secret.strip():
        text = text.replace(secret.strip(), REMOVED)
    text = GOOGLE_KEY_RE.sub(REMOVED, text)
    text = BEARER_RE.sub(rf"\1{REMOVED}", text)
    text = NAMED_SECRET_RE.sub(rf"\1{REMOVED}", text)
    return LONG_TOKEN_RE.sub(REMOVED, text)


def describe_error(exc: BaseException, secret: str | None) -> str:
    """One line with the type and text of an error and of the errors that caused it."""
    pieces: list[str] = []
    current: BaseException | None = exc
    while current is not None and len(pieces) < MAX_CAUSES:
        text = " ".join(str(current).split())  # on one line
        name = type(current).__name__
        pieces.append(f"{name}: {text}" if text else name)
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )
    # Remove keys before shortening: half a key might not be recognised any more.
    line = redact("; caused by ".join(pieces), secret)
    return line if len(line) <= MAX_LENGTH else line[:MAX_LENGTH] + "..."


def _current_key() -> str | None:
    """The API key in the settings now ("" if there is none), or None if they can't be read."""
    try:
        return get_settings().gemini_api_key.get_secret_value()
    except Exception:  # noqa: BLE001 - e.g. a wrong value in .env; logging must never fail
        return None


def error_for_log(exc: BaseException) -> str:
    """`describe_error` with the current key. Only the type if the key can't be looked up."""
    key = _current_key()
    return type(exc).__name__ if key is None else describe_error(exc, key)


def traceback_for_log(exc: BaseException) -> str:
    """The full stack trace, cleaned. Only the type if the key can't be looked up."""
    key = _current_key()
    if key is None:
        return type(exc).__name__
    return redact("".join(traceback.format_exception(exc)), key)
