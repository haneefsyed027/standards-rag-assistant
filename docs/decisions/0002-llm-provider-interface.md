# 0002. LLM provider interface and Gemini as the first provider

- **Date:** 2026-12-11
- **Status:** Accepted
- **Requirements:** FR-12, NFR-6, NFR-7, NFR-10

## Context
FR-12 asks that the LLM can be switched by changing a setting, not code. Development uses the
Gemini API free tier (NFR-6), and the evaluation and demo LLM is chosen in week 4, so a second
provider is likely. A live check on 2026-12-11 showed that `gemini-2.5-flash`, the model first
listed in `.env.example`, is no longer offered to new users (the API returns 404).

## Decision
- All model calls go through one abstract class, `rag.llm.LLM`, with two methods:
  `generate(prompt, system)` returns the full reply, and `stream(prompt, system)` yields it piece by piece (UI-2).
- `get_llm(provider, model, api_key)` picks the class from `LLM_PROVIDER` in `.env`.
- Every provider raises one error type, `LLMError`, whose message is plain language and never
  contains the API key. The original SDK error is kept as `__cause__` for debugging.
- Gemini is called through Google's official `google-genai` SDK, with temperature 0 so that
  evaluation runs can be repeated and compared.
- The default model is `gemini-3.5-flash-lite`, the replacement Google's API suggests.
- Settings are loaded with `pydantic-settings`, and the API key is held as a `SecretStr` so it is
  hidden when settings are printed or logged.

## Alternatives considered
- **LangChain chat-model wrappers:** these already offer a common interface, but they add a large
  dependency and hide error details. A two-method interface is easier to test and explain.
- **Calling the SDK directly from `answer.py`:** this ties the code to one provider and breaks FR-12.
- **Separate error types per provider:** callers would need to know every provider. One error type
  keeps the API and UI code the same whichever provider is used.

## Consequences
- Adding a provider means adding one class plus one line in `PROVIDERS`. Tests use a fake client,
  so they need no network and no key.
- Model names change over time. A wrong `LLM_MODEL` now gives a plain message that points to the
  setting.
- There is no retry yet for free-tier rate limits (429). Add one if rate limits turn out to be
  frequent.
- Embeddings (bge-small, local) will get their own interface in `rag/llm/` with the indexing task.
- No evaluation result yet, because retrieval and prompts don't exist yet.
