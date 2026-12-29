"""Answer questions for the web server, doing the slow steps once instead of for every question.

- The search model and the LLM client are created by the first question that needs them, so the
  server starts quickly, also without an API key.
- The search data is read once per build. Every build makes a new Chroma collection with its own
  id, so a different id means the data was rebuilt and must be read again (ADR 0015).

The web server answers questions in several threads that share one `AnswerService`. Locks make sure
that only one thread creates a model or reads the data. Searches and LLM calls run outside the
locks, so questions do not wait for each other.
"""

from dataclasses import dataclass
from threading import Lock

from chromadb.errors import NotFoundError

from rag.answer import AnswerError, AnswerResult, answer_question
from rag.config import Settings, get_settings
from rag.index import SearchData, check_search_data, current_build_id
from rag.llm import LLM, Embedder, get_embedder, get_llm
from rag.retrieve import available_chapters


class SearchNotReady(Exception):
    """The standard cannot be searched right now. `SearchSetup.status` says why."""


@dataclass(frozen=True)
class LoadedData:
    """One build of the search data, and the chapters in it."""

    data: SearchData
    chapters: frozenset[int]


class AnswerService:
    """Keeps the models and the search data between questions."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._embedder: Embedder | None = None
        self._llm: LLM | None = None
        self._loaded: LoadedData | None = None
        self._models_lock = Lock()
        self._data_lock = Lock()

    def embedder(self) -> Embedder:
        """The search model, loaded once (about 1 s). Raises EmbeddingError if that fails."""
        with self._models_lock:
            if self._embedder is None:  # still None after an error, so the next question retries
                settings = self.settings
                self._embedder = get_embedder(
                    settings.embedding_model, settings.embedding_cache_dir
                )
            return self._embedder

    def llm(self) -> LLM:
        """The LLM client, created once. Raises LLMError if the key or provider is wrong.

        The settings are read again until this works, so a key added to `.env` is used by the next
        question, without a restart.
        """
        with self._models_lock:
            if self._llm is None:
                settings = get_settings()
                self._llm = get_llm(
                    settings.llm_provider,
                    settings.llm_model,
                    settings.gemini_api_key.get_secret_value(),
                    settings.llm_timeout_seconds,
                )
            return self._llm

    def search_data(self) -> LoadedData | None:
        """The current build, or None if it is not ready. Read again only after a rebuild."""
        index_dir = self.settings.index_dir
        with self._data_lock:
            build_id = current_build_id(index_dir)
            if build_id is None:
                self._loaded = None
            elif self._loaded is None or self._loaded.data.collection.id != build_id:
                self._loaded = None  # never keep old data if reading the new data fails
                data = check_search_data(index_dir, self.settings.embedding_model)
                if data is not None:
                    try:
                        self._loaded = LoadedData(data, available_chapters(data.collection))
                    except NotFoundError:  # replaced again just now
                        pass
            return self._loaded

    def ask(self, question: str, chapter: int | None = None) -> AnswerResult:
        """Answer `question`, searching only `chapter` if it is given.

        Raises SearchNotReady, LLMError or EmbeddingError if it cannot start, and AnswerError if
        the search model or the LLM fails while answering.
        """
        loaded = self.search_data()
        if loaded is None:
            raise SearchNotReady
        llm = self.llm()  # before the search model: a missing key is then reported at once
        embedder = self.embedder()

        def answer(current: LoadedData) -> AnswerResult:
            return answer_question(
                question,
                current.data,
                embedder,
                llm,
                self.settings.not_found_threshold,
                chapter=chapter,
                margin=self.settings.multi_chapter_margin,
                available=current.chapters,
            )

        try:
            return answer(loaded)
        except AnswerError:
            raise
        except Exception:
            # A rebuild during the search deletes the collection being read. Try the new one once.
            newer = self.search_data()
            if newer is None:
                raise SearchNotReady from None
            if newer is loaded:
                raise  # not a rebuild, so trying again would not help
            return answer(newer)
