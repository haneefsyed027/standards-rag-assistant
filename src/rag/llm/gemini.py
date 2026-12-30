"""Google Gemini provider, used during development (free tier, NFR-6)."""

from collections.abc import Iterator

from google import genai
from google.genai import errors, types

from rag.config import DEFAULT_LLM_TIMEOUT
from rag.llm.base import LLM, LLMError

MISSING_KEY_MESSAGE = "The Gemini API key is missing. Add GEMINI_API_KEY to your .env file."
RATE_LIMIT_MESSAGE = "The Gemini free-tier limit was reached. Wait a minute and try again."
# The app keeps its Gemini settings once it has used them, so a change needs a restart (ADR 0015).
BAD_KEY_MESSAGE = (
    "Gemini rejected the API key. Check GEMINI_API_KEY in your .env file, then restart the app."
)
MODEL_NOT_FOUND_MESSAGE = (
    "The Gemini model in LLM_MODEL is not available. Set LLM_MODEL in your .env file "
    "to a current model name, then restart the app."
)
GENERIC_MESSAGE = "The answer service could not be reached. Try again in a moment."


class GeminiLLM(LLM):
    """Calls a Gemini model through Google's `google-genai` SDK."""

    def __init__(
        self,
        model: str,
        api_key: str,
        client: genai.Client | None = None,
        timeout_seconds: float = DEFAULT_LLM_TIMEOUT,
    ) -> None:
        if not api_key:
            raise LLMError(MISSING_KEY_MESSAGE)
        self.model = model
        # `client` can be passed in by tests so no real network call is made.
        # Without a timeout the SDK waits forever on a stalled connection. It wants milliseconds.
        options = types.HttpOptions(timeout=round(timeout_seconds * 1000))
        self._client = client or genai.Client(api_key=api_key, http_options=options)

    def _config(self, system: str | None) -> types.GenerateContentConfig:
        # Temperature 0 keeps answers repeatable, so evaluation runs can be compared.
        return types.GenerateContentConfig(system_instruction=system, temperature=0)

    def generate(self, prompt: str, system: str | None = None) -> str:
        try:
            response = self._client.models.generate_content(
                model=self.model, contents=prompt, config=self._config(system)
            )
        except Exception as exc:
            raise _to_llm_error(exc) from exc
        return response.text or ""

    def stream(self, prompt: str, system: str | None = None) -> Iterator[str]:
        try:
            for chunk in self._client.models.generate_content_stream(
                model=self.model, contents=prompt, config=self._config(system)
            ):
                if chunk.text:
                    yield chunk.text
        except Exception as exc:
            raise _to_llm_error(exc) from exc


def _to_llm_error(exc: Exception) -> LLMError:
    """Turn any SDK or network error into an LLMError with a plain-language message.

    The original error is kept as `__cause__` for debugging; the message never includes
    the API key or the SDK's own text.
    """
    if isinstance(exc, errors.APIError):
        if exc.code == 429:
            return LLMError(RATE_LIMIT_MESSAGE)
        if exc.code in (401, 403) or (exc.code == 400 and "API key" in str(exc.message)):
            return LLMError(BAD_KEY_MESSAGE)
        if exc.code == 404:
            return LLMError(MODEL_NOT_FOUND_MESSAGE)
    return LLMError(GENERIC_MESSAGE)
