"""Get the standard ready to search when the app starts, and say how that is going (ADR 0009).

A full build takes about 4 minutes, so it runs in a background thread while the app keeps
answering requests. `SearchSetup.status` gives the state and the plain message that `/health` and
`/ask` show (FR-3, FR-8, NFR-10).
"""

import logging
from threading import Thread
from typing import Literal

from pydantic import BaseModel

from rag.config import REBUILD_COMMAND, Settings
from rag.index import check_search_data
from rag.ingest import BUILD_ERRORS, DOWNLOAD_URL, IngestError, build_from_pdfs, find_pdfs
from rag.safe_log import traceback_for_log

# The web server's own log, so these lines show in the terminal without any extra setup.
logger = logging.getLogger("uvicorn.error")

READY_MESSAGE = "Ready to answer questions."
PREPARING_MESSAGE = (
    "The standard is being prepared for search. This takes about 4 minutes the first time. "
    "Please try again shortly."
)
NOT_PREPARED_MESSAGE = (
    f"The standard has not been prepared for search yet. Run {REBUILD_COMMAND}, or if that is "
    "already running, wait for it to finish."
)
UNEXPECTED_MESSAGE = (
    f"The standard could not be prepared for search. Run {REBUILD_COMMAND} to try again."
)


class Status(BaseModel):
    """What `/health` returns, and `/ask` too while questions cannot be answered."""

    status: Literal["ready", "preparing", "pdfs_missing", "failed"]
    message: str
    done: int | None = None  # passages prepared so far, once that is known
    total: int | None = None


class SearchSetup:
    """Builds the search data in the background if it is needed."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.thread: Thread | None = None  # the build, if one was needed
        self._progress: tuple[int, int] | None = None  # passages (done, total)
        self._failure: str | None = None  # plain message, if the build failed

    def start(self) -> None:
        """Start a build if the search data is not ready and the PDFs are there."""
        if not self._is_ready() and self._has_pdfs():
            # A daemon thread does not keep the app open. Stopping half way is safe: the next
            # start notices the unfinished build and does it again.
            self.thread = Thread(target=self._build, name="build", daemon=True)
            self.thread.start()
        status = self.status()
        logger.info(status.message)

    def status(self) -> Status:
        """The state right now. Checked fresh each time, so a manual rebuild is noticed too."""
        if self.thread is not None and self.thread.is_alive():
            return self._preparing()
        if self._is_ready():
            return Status(status="ready", message=READY_MESSAGE)
        if self._failure is not None:
            return Status(status="failed", message=self._failure)
        if not self._has_pdfs():
            folder = self.settings.raw_dir.as_posix()
            return Status(
                status="pdfs_missing",
                message=(
                    "The IRIG 106 PDFs were not found. Download the chapter PDFs from "
                    f"{DOWNLOAD_URL}, save them in {folder}, then start the app again."
                ),
            )
        return Status(status="failed", message=NOT_PREPARED_MESSAGE)

    def _preparing(self) -> Status:
        if self._progress is None:
            return Status(status="preparing", message=PREPARING_MESSAGE)
        done, total = self._progress
        message = f"{PREPARING_MESSAGE} {done} of {total} passages done."
        return Status(status="preparing", message=message, done=done, total=total)

    def _is_ready(self) -> bool:
        settings = self.settings
        return check_search_data(settings.index_dir, settings.embedding_model) is not None

    def _has_pdfs(self) -> bool:
        try:
            find_pdfs(self.settings.raw_dir)
        except IngestError:
            return False
        return True

    def _build(self) -> None:
        """Runs in the background thread. Errors are kept for `status`, not raised."""
        try:
            build_from_pdfs(self.settings, logger.info, self._on_progress, only_if_needed=True)
        except BUILD_ERRORS as exc:
            self._failure = str(exc)
            logger.error("%s\n%s", self._failure, traceback_for_log(exc))
        except Exception as exc:  # noqa: BLE001 - logged below, without keys
            self._failure = UNEXPECTED_MESSAGE
            logger.error("%s\n%s", self._failure, traceback_for_log(exc))

    def _on_progress(self, done: int, total: int) -> None:
        self._progress = (done, total)
