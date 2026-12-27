# 0013. Cited answers: numbered passages, and when to say "Not found"

- **Date:** 2026-12-27
- **Status:** Accepted
- **Requirements:** FR-5, FR-6, FR-7, FR-12, NFR-2 to NFR-5

## Context
The answer step gives the top 8 passages to the LLM. Every answer needs citations with chapter,
section, title and page, and a citation must never point to a passage the model was not given. The
design had the model write "[Chapter 4, Section 4.3.2, Page 4-12]" itself.

The design also needs a threshold *t* for "Not found". ADR 0011 showed that hybrid (RRF) scores
can't be used for it, and proposed the best vector similarity.

## Decision
**Citations.** The passages are numbered [1] to [8] in the prompt and the model cites only the
numbers. Our code looks up chapter, section, title and page from the saved data.

1. A number that was not given (e.g. [9]) is removed from the text, and a warning is logged.
2. The numbers stay in the answer text. Each citation and passage has a `number`, so the UI can
   match them.

**"Not found in IRIG 106".** The status is `not_found`, with no answer text or citations, in four
cases. `reason` says which one, so the evaluation can count them separately:

| `reason` | When | LLM called? |
| --- | --- | --- |
| `no_results` | Search found nothing | no |
| `low_similarity` | The best vector similarity is below *t* | no |
| `model_not_found` | The reply starts with the fixed phrase, or has it anywhere and no valid citation | yes |
| `no_valid_citation` | The model answered, but with no valid citation. A warning is logged | yes |

`no_valid_citation` is not a real "not found": the model did answer. We can't show a source for it,
so we don't show it, and an error page would be wrong because nothing broke. If the evaluation
counts many of these, the prompt needs work, not the search.

The passages that were checked are returned in all four cases.

**Threshold *t*** starts at 0.60 (`NOT_FOUND_THRESHOLD` in `.env`), from these measurements with
bge-small:

| Questions | Best similarity |
| --- | --- |
| 21 evaluation questions, all answerable | 0.705 to 0.890 |
| 5 about something else (capital of France, bread, weather, ...) | 0.446 to 0.534 |
| 8 near the topic, expected to be unanswerable (CCSDS, antenna gain, ...) | 0.571 to 0.723 |

0.60 is between the first two groups, a little nearer the second, because refusing a real question is
worse than one extra LLM call. The third group overlaps with the first, so no value of *t* can catch
all of it. *t* stops questions about something else; the model has to notice the rest.

**Errors.** `LLMError` and `EmbeddingError` become one `AnswerError` with the same plain message. An
empty reply is also an `AnswerError`.

**Temperature** is 0, set in `GeminiLLM`, so evaluation runs can be compared.

## Result
Four real questions with gemini-3.5-flash-lite. Times are for one run on a laptop and leave out
about 5 seconds to start the command.

| Question | Result | Time |
| --- | --- | --- |
| What is a Tagged data format | answered, cites 4.6 on page 4-9, as expected | 2.4 s |
| What is the maximum minor frame length in Chapter 4? | answered, cites 4.3.2 on page 4-7 and A.4 on page A-7 | 1.1 s |
| What is the capital of France? | `low_similarity` (0.446) | 0.04 s |
| What antenna gain is needed for a telemetry ground station? | `model_not_found` (similarity 0.675) | 1.7 s |

This shows that each path works, not how often it is right. That needs the 50-question set (T21).

## Alternatives considered
- **The model writes the full citation:** it can mistype or invent a section or page, checking it
  needs fuzzy matching, and several passages can share one section and page.
- **An error when no citation is valid:** the user would see a failure although nothing failed.
- **A second vector search just for the similarity:** simpler to add, but embeds the question twice
  (about 30 ms). `hybrid_search_with_similarity` returns both from one search, and `hybrid_search`
  uses it too, so the app and the evaluation share the same merging code.

## Consequences
- A citation always points to a real passage, but the model can still pick the wrong one. Citation
  accuracy (NFR-3) measures that.
- The code checks that an answer has a citation, not that every claim has one. The prompt asks for
  it, and faithfulness (NFR-2) will measure it.
- *t* belongs to the embedding model. Set it again if EMBEDDING_MODEL changes.
- **TODO (T21):** tune *t* once there are unanswerable questions.
