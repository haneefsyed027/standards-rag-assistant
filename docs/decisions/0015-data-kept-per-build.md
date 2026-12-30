# 0015. Search data kept per build, checked by collection id

- **Date:** 2026-12-29
- **Status:** Accepted. Replaces the "for each question" rule in ADR 0009. What is logged was changed
  by ADR 0016
- **Requirements:** FR-3, FR-4, FR-8, FR-12, NFR-5, NFR-7

## Context
`/ask` needs the search model, the LLM client, the search data and the list of chapters. ADR 0009
said to call `check_search_data` for each question, because a rebuild makes an opened collection stop
working. Measured on the laptop from ADR 0007, on 2026-12-29:

| What | Time |
| --- | --- |
| `check_search_data` (loads all keywords) | 60 ms, 0.5 s the first time |
| Reading the list of chapters | 56 ms |
| Looking up the Chroma collection only | 12 ms |
| Loading the search model | 0.9 s |
| Creating the Gemini client | 22 to 33 ms |

`built_at` is saved in whole seconds. Two quick test builds got the same value, so it cannot always
tell two builds apart. Chroma gives every new collection its own id.

The Gemini SDK has no time limit by default, so a stalled connection would leave a question waiting
forever.

## Decision
`AnswerService` in `src/rag/service.py` keeps these between questions.

1. **Search data and chapters: read once per build.** Each question looks up the collection. If its
   id is the same, the kept data is used. If not, `check_search_data` runs again, so data that is
   half built is still never used.
2. **A rebuild during a question** makes the search fail. If the id has changed, the question is tried
   once more with the new data, or gets the 503 "not ready" reply. Other errors are not tried again.
3. **Search model and LLM client: created by the first question.** The server starts quickly, and a
   missing key cannot stop it. A failure is not kept, so the next question tries again. The LLM
   settings are read again until the client exists, so a key added to `.env` works without a restart.
4. **Threads.** Questions run in several threads that share all of the above. One lock covers creating
   the models, another covers replacing the data. Searches and LLM calls run outside the locks.
   40 searches in 8 threads gave the same results as one by one.
5. **Time limit for the LLM:** 30 seconds, `LLM_TIMEOUT_SECONDS` in `.env`. The user then sees the
   existing "could not be reached" message. The lowest value allowed is 10, because Gemini refuses
   less ("Minimum allowed deadline is 10s").
6. **Status codes.** 502 when the LLM fails while answering; 503 when the standard is not ready, the
   key is missing or the search model fails; 500 for anything unexpected. Only the type of an error is
   logged, because its text or stack trace could contain details such as the key.

## Result
Real requests to the running server with gemini-3.5-flash-lite, one run each:

| Question | Result | Time |
| --- | --- | --- |
| What is a Tagged data format (first question, loads the search model) | answered, Chapters 4 and 9 | 2.8 s |
| Q11, recording file and Format 1 setup record | answered, Chapters 10 and 11, as expected | 1.4 s |
| What antenna gain is needed for a telemetry ground station? | `model_not_found` | 0.7 s |
| What is the capital of France? | `low_similarity`, no LLM call | 0.02 s |

## Alternatives considered
- **Check everything for each question (ADR 0009):** simple, but about 0.1 s of repeated work each time.
- **Compare `built_at`:** can be the same for two builds, as above.
- **Create the models at startup:** the first question would be about 1 s faster, but every start would
  be slower, and errors would need separate handling.
- **A setting that turns off keeping the data:** nobody needs it.

## Consequences
- The first question after a start takes about 1 s longer.
- Changing LLM settings after the first question that reached the LLM setup still needs a restart. So
  does changing any other setting.
- The time limit is for each wait on the network, and is also sent to Gemini as its own deadline. It is
  not an exact limit on the whole question.
- With only the error type in the log, an unexpected error is harder to trace. Repeat the question with
  `uv run python -m rag.answer` to see the details.
