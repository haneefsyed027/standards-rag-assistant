"""Tests for rag.startup (FR-3, FR-8, NFR-10, ADR 0009).

Builds are real but tiny, with a fake model. `PausedEmbedder` stops a build half way until the
test lets it go on, so nothing depends on timing.
"""

import ast
import re
from pathlib import Path
from threading import Event

import pytest
from conftest import FAKE_KEY, FakeEmbedder
from fastapi.testclient import TestClient
from filelock import FileLock
from test_index import edit_keywords
from test_ingest import header, make_pdf, use_fakes

from rag import ingest, startup
from rag.api import app
from rag.config import get_settings
from rag.ingest import DOWNLOAD_URL, LOCK_FILE, main
from rag.startup import SearchSetup

WAIT = 30  # seconds before a stuck test fails; normally it takes far less


class PausedEmbedder(FakeEmbedder):
    """Waits in the middle of a build until `go_on` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.reached = Event()
        self.go_on = Event()

    def embed_documents(self, texts):
        self.reached.set()
        assert self.go_on.wait(WAIT)
        return super().embed_documents(texts)


@pytest.fixture
def pdfs(tmp_path, monkeypatch, fake_embedder):
    """A folder with one small chapter PDF, and the fake model in the settings."""
    raw = tmp_path / "raw"
    raw.mkdir()
    make_pdf(raw / "chapter04.pdf", [header(4, "4-1") + "Four"])
    monkeypatch.setenv("EMBEDDING_MODEL", fake_embedder.model)
    use_fakes(monkeypatch, fake_embedder)
    return raw


@pytest.fixture
def paused(pdfs, monkeypatch):
    embedder = PausedEmbedder()
    use_fakes(monkeypatch, embedder)
    yield embedder
    embedder.go_on.set()  # never leave a thread waiting, even if the test failed


def started() -> SearchSetup:
    setup = SearchSetup(get_settings())
    setup.start()
    return setup


def finish(setup: SearchSetup) -> str:
    """Wait for the build and return the state after it."""
    setup.thread.join(WAIT)
    assert not setup.thread.is_alive()
    return setup.status().status


def test_pdfs_present_but_not_built_builds_automatically(pdfs):
    assert finish(started()) == "ready"


def test_ready_data_is_not_built_again(pdfs):
    assert main() == 0
    setup = started()
    assert setup.thread is None
    assert setup.status().status == "ready"


def test_ready_data_works_without_the_pdfs(pdfs):
    assert main() == 0
    (pdfs / "chapter04.pdf").unlink()
    assert started().status().status == "ready"


def test_parts_that_do_not_match_are_rebuilt(pdfs, tmp_path):
    assert main() == 0
    edit_keywords(tmp_path / "index", built_at="another build")
    assert finish(started()) == "ready"


def test_missing_pdfs_say_where_to_download_them():
    setup = started()
    assert setup.thread is None
    status = setup.status()
    assert status.status == "pdfs_missing"
    assert DOWNLOAD_URL in status.message
    assert "start the app again" in status.message


def test_the_app_answers_while_a_build_runs(paused):
    with TestClient(app) as client:
        assert paused.reached.wait(WAIT)
        for response in (client.get("/health"), client.post("/ask", json={"text": "A question"})):
            assert response.status_code == 503
            assert response.json()["status"] == "preparing"
        paused.go_on.set()
        assert finish(app.state.setup) == "ready"
        assert client.get("/health").status_code == 200


def test_progress_is_shown_once_known(paused):
    setup = started()
    assert paused.reached.wait(WAIT)
    assert setup.status().done is None
    setup._on_progress(300, 789)
    status = setup.status()
    assert (status.done, status.total) == (300, 789)
    assert status.message.endswith("300 of 789 passages done.")


def test_a_failed_build_shows_its_message_until_a_manual_rebuild_works(pdfs, fake_embedder):
    fake_embedder.fail = True
    setup = started()
    assert finish(setup) == "failed"
    assert setup.status().message == "The search model stopped with an error."

    fake_embedder.fail = False
    assert main() == 0
    assert setup.status().status == "ready"


def test_an_unexpected_error_is_logged_but_not_shown(pdfs, monkeypatch, caplog):
    def fail(*args):
        raise RuntimeError("internal detail 17")

    monkeypatch.setattr(ingest, "build_index", fail)
    setup = started()
    assert finish(setup) == "failed"
    assert setup.status().message == startup.UNEXPECTED_MESSAGE
    assert "internal detail 17" in caplog.text


@pytest.mark.parametrize("error", [RuntimeError, ingest.IngestError])
def test_a_key_in_a_failed_build_never_reaches_the_log(pdfs, monkeypatch, caplog, error):
    def fail(*args):
        raise error("Build failed.") from OSError(f"https://example.com/?key={FAKE_KEY} refused")

    monkeypatch.setattr(ingest, "build_index", fail)
    setup = started()
    assert finish(setup) == "failed"
    assert "Traceback" in caplog.text  # still there, to find the cause
    assert "refused" in caplog.text
    assert FAKE_KEY not in caplog.text
    assert FAKE_KEY not in setup.status().message


def test_pdfs_added_after_the_start_say_what_to_run(tmp_path, pdfs):
    (pdfs / "chapter04.pdf").unlink()
    setup = started()
    make_pdf(pdfs / "chapter04.pdf", [header(4, "4-1") + "Four"])
    assert setup.status().message == startup.NOT_PREPARED_MESSAGE


def test_a_second_app_waits_and_does_not_build_again(paused):
    first = started()
    assert paused.reached.wait(WAIT)
    second = started()
    assert second.status().status == "preparing"
    paused.go_on.set()
    assert finish(first) == "ready"
    assert finish(second) == "ready"
    assert paused.batches == [1]  # only one of them built


def test_the_app_builds_after_waiting_if_the_other_build_failed(pdfs, tmp_path, fake_embedder):
    (tmp_path / "index").mkdir()
    with FileLock(tmp_path / "index" / LOCK_FILE):  # another program, which then gives up
        setup = started()
        assert setup.status().status == "preparing"
    assert finish(setup) == "ready"
    assert fake_embedder.batches == [1]


# Wording (NFR-10)

INTERNAL_WORDS = re.compile(
    # "\bembedding\b" does not match the setting name EMBEDDING_MODEL, which users need to see.
    r"\bindex|chroma|chunk|\bembedding\b|\bvector|\bcollection|token|traceback|bm25",
    re.IGNORECASE,
)


def user_messages() -> list[str]:
    """The fixed text of every error raised in src/rag, every constant called ..._MESSAGE, and every
    message in startup.py and messages.py."""
    messages = []
    for path in Path(ingest.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            is_error = isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
            # ValueError is only used inside the code, never shown.
            if is_error and getattr(node.exc.func, "id", "") != "ValueError":
                messages.append(ast.unparse(node.exc.args[0]) if node.exc.args else "")
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]).endswith("_MESSAGE"):
                messages.append(ast.unparse(node.value))
            if path.name in ("startup.py", "messages.py") and isinstance(
                node, ast.Constant | ast.JoinedStr
            ):
                keyword = getattr(node, "value", "")
                if not isinstance(keyword, str) or "\n" not in keyword:  # skip docstrings
                    messages.append(ast.unparse(node))
    return messages


def test_no_message_uses_internal_words():
    messages = user_messages()
    assert len(messages) > 10
    assert [message for message in messages if INTERNAL_WORDS.search(message)] == []
