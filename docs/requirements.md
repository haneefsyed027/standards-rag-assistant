# RAG assistant requirements

Version 1.0 · 10 Dec 2026 · Author: Syed Haneef Madhar

## Purpose and background

The Standards RAG Assistant answers questions about the public IRIG 106 telemetry standard in plain English, with a citation to the chapter, section and page behind every answer. Version 1 is due by the end of week 6 (week of 13 January 2027).

**The problem.** IRIG 106 runs to thousands of pages across 20+ chapters. Engineers who need one value, such as a sync pattern rule or a packet header field, search PDFs by hand and often land in the wrong edition or chapter.

**Success means:**

- An engineer gets a correct, cited answer in seconds instead of minutes of PDF searching.
- The assistant says "not found" rather than inventing an answer.
- Quality is measured, and the scores are published in the README.
- The repo is clean, tested and documented, so other engineers can run, review and extend it.

## Users and use cases

| User | Wants to | Example |
| --- | --- | --- |
| Telemetry or flight-test engineer | Look up a rule or value quickly | "What frame sync pattern length does Chapter 4 recommend for a 64-word minor frame?" |
| Engineer new to IRIG 106 | Understand a concept in plain words | "What is the difference between a minor frame and a major frame?" |
| Software developer writing a decoder | Find exact field definitions | "Which fields are in a Chapter 10 packet header?" |
| Reviewer or contributor | Judge and extend the engineering | Reads the README, runs it with Docker, checks the evaluation table |

The first three are the product's users; the fourth drives the documentation and evaluation requirements.

## Functional requirements

Must items are version 1 and are all done by week 6. Should items go in if time allows in week 5. Could items are for later.

**User features**: what a telemetry engineer sees when using the assistant.

| ID | Requirement | Priority |
| --- | --- | --- |
| FR-4 | Accept a question through `POST /ask` (3 to 1000 characters) and return an answer | Must |
| FR-5 | Every answer lists its citations: chapter, section number, section title and page | Must |
| FR-6 | Answer only from retrieved text; if the text does not contain the answer, reply "Not found in IRIG 106" | Must |
| FR-7 | Return the retrieved passages with the answer, so the user can check the source | Must |
| FR-15 | If no chapter is given and relevant passages come from more than one chapter, answer with one part per chapter, each part with its own citations. Order: chapters that clearly score higher in retrieval come first; when the scores are close (the assistant can't tell which is more relevant), use chapter-number order. The "clearly higher" margin is tuned with the evaluation set | Must |
| FR-11 | A polished web interface for asking questions. See "User interface requirements" below | Must |
| FR-10 | If the user names a chapter (in the question, e.g. "in Chapter 4", or with a filter option), search only that chapter; by default, search all chapters | Should |
| FR-13 | Follow-up questions that use the earlier conversation | Could |
| FR-14 | Answer questions about tables and figures as reliably as about text | Could |

**Developer and operator features**: what keeps the answers reliable; users never see these.

| ID | Requirement | Priority |
| --- | --- | --- |
| FR-1 | Ingest IRIG 106 PDF chapters from a local folder with one command | Must |
| FR-2 | Detect section numbers and titles, and record chapter, section and page for every chunk | Must |
| FR-3 | Build a searchable index that can be rebuilt from scratch with one command. On startup, if the PDFs are present but no index exists, build it automatically; if the PDFs are missing, say where to download them | Must |
| FR-8 | `GET /health` reports that the service and index are ready | Must |
| FR-9 | Run the full evaluation set with one command and save scores to a dated results file | Must |
| FR-12 | Switch LLM or embedding model by changing a setting, not code | Should |

## User interface requirements

These detail FR-11: the web interface a telemetry engineer uses to ask questions and check sources.

| ID | Feature | Requirement | Priority |
| --- | --- | --- | --- |
| UI-1 | Chat layout | Question box at the bottom, answers above; the session's earlier questions and answers stay on screen | Must |
| UI-2 | Streaming | The answer appears word by word as it is generated, with a clear "searching the standard" state before that | Must |
| UI-3 | Clickable citations | Each citation is a chip like "Chapter 4 · Section 4.3.2 · Page 4-12"; clicking it opens a side panel with the exact source passage highlighted | Must |
| UI-4 | Chapter grouping | Multi-chapter answers (FR-15) show a heading per chapter | Must |
| UI-5 | Chapter filter | A dropdown above the question box: "All chapters" by default, or one chapter (FR-10) | Must |
| UI-6 | Plain-language states | Empty start screen with 3 example questions; friendly "not found" and error messages with what to do next (NFR-10) | Must |
| UI-7 | Useful actions | Copy answer, copy citation, clear conversation | Should |
| UI-8 | Feedback | Thumbs up or down on each answer, saved to a log for later evaluation | Should |
| UI-9 | Responsive and accessible | Works on a laptop and a phone screen; light and dark mode; usable with the keyboard alone | Must |

## Non-functional requirements

Quality targets are measured on the evaluation set (eval/questions.csv).

| ID | Area | Requirement |
| --- | --- | --- |
| NFR-1 | Retrieval quality | The right section is in the top 5 results for at least 85% of answerable test questions |
| NFR-2 | Faithfulness | RAGAS faithfulness of 0.85 or more |
| NFR-3 | Citations | Cited section matches the expected section for at least 90% of answers |
| NFR-4 | Refusals | All unanswerable test questions get "Not found in IRIG 106" |
| NFR-5 | Speed | An answer in under 10 seconds on a laptop |
| NFR-6 | Cost | API costs stay low (a small monthly cap). Development uses the Gemini API free tier; a paid API, if needed, is used only for evaluation runs and the demo, with a spending limit set in the provider's console |
| NFR-7 | Security | No API keys or secrets in the repo; keys only in `.env`; a secret scan passes |
| NFR-8 | Reproducibility | A new user runs it with `docker compose up` or three `uv` commands from the README |
| NFR-9 | Code quality | Tests for every module; `pytest` and `ruff` pass in GitHub Actions on every push |
| NFR-10 | Documentation | README covers the problem, architecture diagram, setup, evaluation results and known limits. Every message a user can see says in plain words what went wrong and what to do next, with no internal terms like "index" |

## Constraints and assumptions

**Constraints**

- **Public data only.** The corpus is the latest edition, [IRIG 106-24R1](https://www.trmc.osd.mil/wiki/x/V6H9Ew), published by the Range Commanders Council. It is marked "Distribution A: approved for public release". No proprietary or employer data of any kind: no internal documents, logs, configs or customer names.
- **PDFs are not committed.** The repo links to the official download; files stay in a git-ignored folder.
- **Time.** About 10 to 12 hours a week for 6 weeks.
- **Tools.** Python, built in VS Code with the Claude extension; the repo is public on GitHub.
- **Honesty.** The README reports real scores, including weak ones, and lists known limits.

**Assumptions**

- Version 1 starts with Chapters 4 and 10, then adds 9 and 11.
- Single user, run locally; no accounts or login.
- English questions only.
- An LLM API is available within the budget in NFR-6.

## Open questions

**Decided**

- LLM during development: Gemini API free tier ([pricing page](https://ai.google.dev/gemini-api/docs/pricing)). Its free tier lets Google use prompts to improve its products, which is acceptable because all data here is public.
- API budget: a small monthly cap.
- Web interface: a polished UI is a Must (FR-11, UI-1 to UI-9).

**Still open**

- [ ] Which LLM to use for the evaluation runs and the demo (decide in week 4, compare 2 options with the eval set)
