# RAG assistant design doc

Version 1.0 · 10 Dec 2026 · Author: Syed Haneef Madhar

## Goal and scope

This document explains how the Standards RAG Assistant will meet the approved [requirements](requirements.md). Every design choice below names the requirement IDs (FR, UI, NFR) it serves. Version 1 ships by 20 January 2027.

**In scope for version 1**

- Ingestion, indexing and hybrid retrieval over IRIG 106-24R1 (FR-1 to FR-3)
- Cited answers, "Not found" handling, multi-chapter answers and the chapter filter (FR-4 to FR-7, FR-10, FR-15)
- A polished web interface (FR-11, UI-1 to UI-9)
- Health check, one-command evaluation and switchable models (FR-8, FR-9, FR-12)
- Docker, CI and a README with real scores (NFR-7 to NFR-10)

**Out of scope**

- Any proprietary or employer code, data, documents or customer information
- User accounts, fine-tuning a model, follow-up conversation memory (FR-13, later)
- Decoding real telemetry files (that is the decommutator project)

## Data

The corpus is the latest edition, [IRIG 106-24R1](https://www.trmc.osd.mil/wiki/x/V6H9Ew), published by the Range Commanders Council. It is marked "Distribution A: approved for public release", which makes it safe to use in a public repo.

| Chapter | Title | Why it is in the corpus |
| --- | --- | --- |
| 4 | Pulse Code Modulation Standards | Frame structure, sync patterns, word formats |
| 9 | Telemetry Attributes Transfer Standard (TMATS) | Setup attributes engineers look up often |
| 10 | Digital Recording Standards | Recorder and file-level rules |
| 11 | Recorder Data Packet Format Standard | Packet headers and data types; in recent editions the packet details live here, not in Chapter 10 |

**Start small:** Chapters 4 and 10 in week 1, then add 9 and 11 once the pipeline works. More pages make chunking and retrieval problems show up earlier, which is useful, but only after the basics run.

**Rules**

- PDFs go in `data/raw/`, which is git-ignored. The README links to the official download instead of committing the files.
- No proprietary or employer data: no internal documents, test logs, configs or customer names, even as examples.
- Test questions are written from the public text only.

## Architecture

The system has two paths. Indexing runs once each time the PDFs change. Answering runs for every question and may only use text it retrieved from the index.

![RAG assistant architecture: indexing, answering, evaluation](images/architecture.png)

**Indexing.** PyMuPDF reads each page and keeps its printed page label (e.g. "4-12", from the running header, which is then removed), its position in the PDF, and where each line sits on it. Citations use the printed label (ADR 0003). Symbol-font characters and three garbled formulas in Chapter 11 are replaced with readable text (ADR 0003, ADR 0004). Section headings (like "4.3.2 Frame Structure") are found from their number, the left margin and the space above them, because most have the same font size as body text (ADR 0005). Contents pages and acronym lists are left out. Each section is split between lines into chunks of at most 500 tokens, with up to 50 tokens of overlap, because the embedding model reads no more than 512. A chunk never crosses a page, so it cites exactly one. Each chunk is tagged with chapter, section number, title and page, and these are also added as a first line for search. Blank pages and sections with only a heading are skipped (ADR 0006). Each chunk, with its context line, is turned into a vector by bge-small, run on the CPU with fastembed, and saved in Chroma in `data/index/` with its chapter, section, title and page. Every run replaces the previous build, so there are never duplicates; the whole build takes about 3.5 minutes on a laptop (ADR 0007). In the same step, the keywords of each chunk (also with its context line) are saved in `data/index/keywords.json` for BM25 keyword search. Terms like "0xEB25", "4.3.2" and "Format 1" stay findable (ADR 0008).

**Answering.** A question arrives from the web UI or `POST /ask`. If it names a chapter ("in Chapter 4") or the UI filter is set, search is limited to that chapter (FR-10). The filter wins over the question. If the question names several chapters, or one we don't have, all chapters are searched (ADR 0012). The question is searched in both indexes and the two result lists are merged (hybrid retrieval). The top chunks are grouped by chapter and ordered as described in Answer design (FR-15). The prompt tells the model to answer only from those chunks, cite each claim by passage number, like \[1\], and reply "Not found in IRIG 106" when they don't contain the answer (FR-5, FR-6). Our code turns the numbers into chapter, section, title and page, so the model can't get those wrong (ADR 0013). The search model and the LLM client are created by the first question, and the search data is read once per build: a new Chroma collection id means it was rebuilt (ADR 0015). The answer streams back to the UI word by word (UI-2).

**Startup.** On start, the app checks that the Chroma and keyword parts are both there, come from the same build and were made with the current embedding model. If not, and the PDFs are present, it builds them in a background thread (about 4 minutes); if the PDFs are missing, it shows a plain message with the download link. Until the data is ready, `/health` and `/ask` return 503 with the state, a plain message and the progress. A lock allows only one build at a time (FR-3, FR-8, NFR-10, ADR 0009).

**Evaluation.** The harness sends every test question through the same path and scores retrieval and answers, so each change can be compared with the last run.

## Answer design

Answers are built from a fixed response structure, so the UI, the API and the evaluation all read the same fields (FR-5, FR-6, FR-7, FR-15).

**Retrieval and merging.** Vector search and BM25 each return their top 20 chunks. The two lists are merged with Reciprocal Rank Fusion, a standard method that scores a chunk higher when it ranks well in both lists: the sum of 1/(60 + rank) over the lists it is in. Chunks with equal scores keep the order of the vector list, then the keyword list. The merged top 20 is used for scoring; the top 8 chunks go forward to the answer. These scores are at most 2/61 (0.033), so they are divided by 2/61 before they are compared with the margin *m* below (ADR 0014). The threshold *t* uses the best vector similarity instead (ADR 0013).

**Chapter ordering (FR-15).**

1. Group the 8 chunks by chapter. Each chapter's score is its best chunk's score, divided by 2/61 so that it is between 0 and 1.
2. One chapter only: answer normally, with no chapter headings.
3. Several chapters: sort by score. Chapters at most a margin *m* below the best one form a group: the assistant can't tell which is more relevant, so they go in chapter-number order. The next chapter starts a new group, and so on. For example, 11 = 1.00, 10 = 0.93, 4 = 0.86 gives 10, 11, 4 (ADR 0014).
4. The margin *m* (`MULTI_CHAPTER_MARGIN`) starts at 0.10 and is tuned with the multi-chapter questions in the eval set.

**One part per chapter.** With several chapters, the prompt asks for one section per chapter, each starting with a line like `=== Chapter 10 ===`, in the order above. Our code splits the reply there and removes those lines. Only chapters the answer cites get a part. If the model doesn't follow this format, the answer is one part and `format_fallback` is true (ADR 0014).

**"Not found" (FR-6).** Two checks, either one triggers it: the best vector similarity is below a threshold *t* (`NOT_FOUND_THRESHOLD`, starts at 0.60, tuned on the unanswerable questions), or the model itself replies that the chunks don't contain the answer. The first check saves an LLM call. An answer with no valid citation is not shown either. `reason` says which case it was: `no_results`, `low_similarity`, `model_not_found` or `no_valid_citation` (ADR 0013).

**Response structure** returned by `/ask` and streamed to the UI:

```json
{
  "status": "answered",
  "reason": null,
  "message": null,
  "parts": [
    {
      "chapter": 4,
      "chapter_title": "Pulse Code Modulation Standards",
      "text": "...answer text [1]...",
      "citations": [
        {"number": 1, "chunk_id": "c4-0132", "chapter": 4, "section": "4.3.2", "title": "Frame Structure", "page": "4-12"}
      ]
    }
  ],
  "passages": [
    {"number": 1, "chunk_id": "c4-0132", "chapter": 4, "section": "4.3.2", "title": "Frame Structure", "page": "4-12", "text": "...source text..."}
  ],
  "searched_chapter": null,
  "unavailable_chapters": [],
  "format_fallback": false
}
```

`chunk_id` is the chapter and the chunk's position in it. It changes when the chunk settings change, so evaluation questions and saved feedback refer to section and page instead (ADR 0006).

`number` matches a \[1\] in the answer text to its citation and passage. `searched_chapter` is the only chapter searched, or null for all, and `unavailable_chapters` lists chapters asked for that we don't have (ADR 0012). There is one part per chapter cited (FR-15). `chapter_title` comes from a small table in `rag/chapters.py`. `format_fallback` is true when the answer could not be split by chapter; there is then one part, and its `chapter` and `chapter_title` are null if the citations span chapters (ADR 0014).

`message` is a plain sentence for the user, or null: what to do when nothing was found, or that a chapter asked for is not included and which chapters were searched instead (UI-6, ADR 0016).

`status` is `answered` or `not_found`. For `not_found`, `parts` is empty, `reason` is set, and the passages that were checked are still returned. The UI turns each citation into a chip and opens the matching passage by `chunk_id` (UI-3).

**Request and errors.** `/ask` takes `{"text": "...", "chapter": null}`: 3 to 1000 characters, not counting spaces at the ends, and an optional chapter of 1 or more (FR-4, FR-10). The spaces are removed before the question is searched. Both statuses above return 200. Errors return `{"status": "error", "message": "..."}` with a plain message: 422 if the question or chapter is not valid (only the first problem is shown), 400 if the request cannot be read at all, 502 if the LLM fails or takes longer than `LLM_TIMEOUT_SECONDS` (30), 503 if the key is missing or the search model fails, 500 for anything else. While the standard is not ready, the 503 body is the same as from `/health`. The log has the type and text of an error and its causes, after `rag/safe_log.py` has removed the API key and anything that looks like one (NFR-7, ADR 0016). The texts for questions and chapters are in `rag/messages.py`.

## User interface design

The interface is a single page: the conversation on the left, and a source panel on the right that opens when a citation chip is clicked. This is how it meets FR-11 and UI-1 to UI-9.

![Web interface layout: chat, citation chips, source panel](images/ui-layout.png)

The citation wording in this picture is out of date. Citations are shown in full, as "Chapter 4 · Section 4.3.2 · Page 4-12".

| Area | What it does | Requirements |
| --- | --- | --- |
| Header | App name, chapter filter ("All chapters" by default), light and dark toggle | UI-5, UI-9, FR-10 |
| Conversation | Questions and answers for this session; answer streams in; one heading per chapter | UI-1, UI-2, UI-4, FR-15 |
| Citation chips | "Chapter 4 · Section 4.3.2 · Page 4-12"; click opens the passage | UI-3, FR-5 |
| Source panel | Passage text with the cited part highlighted; full screen on a phone | UI-3, UI-9, FR-7 |
| Under each answer | Copy answer, copy citation, Helpful? Yes or No | UI-7, UI-8 |
| Empty and error states | 3 example questions on first open; plain-language messages | UI-6, NFR-10 |
| Question box | Enter to send; usable by keyboard alone | UI-1, UI-9 |

**Streaming.** The backend sends the answer with Server-Sent Events: a "searching the standard" event first, then text as it is generated, then the citations and passages at the end.

## Tech stack

Each choice favours widely used, well-supported tools, while keeping the cost close to zero. The LLM and embedding model sit behind one small interface, so either can be swapped without touching the rest.

| Layer | Choice | Why |
| --- | --- | --- |
| Language and env | Python 3.12+, uv | Already set up; fast, reproducible installs |
| PDF parsing | PyMuPDF | Gives the position and size of every line, which we need for section headings |
| Chunking | Plain Python, with the embedding model's own tokenizer (`tokenizers`) | Sections and pages already give the split points; exact token counts (ADR 0006) |
| Retrieval | Our own hybrid search (Reciprocal Rank Fusion) in plain Python | A few lines; gave the same ranks as LangChain on every question, without its packages. LangChain is an optional install, for comparison only (ADR 0011) |
| Embeddings | bge-small, run locally with fastembed (ONNX) | Free; much smaller install than PyTorch; switching model means re-running ingestion (FR-12, ADR 0007) |
| Vector store | Chroma (local), cosine distance | No server to run; enough for a few thousand chunks (ADR 0007) |
| Keyword search | BM25, our own code in plain Python | Standards are full of exact terms like "Minor Frame" that vectors miss; short enough to explain every line, no extra package (ADR 0008) |
| LLM, development | Gemini API free tier | Free; prompts may be used by Google, acceptable for public data (NFR-6) |
| LLM, evaluation and demo | Chosen in week 4 by comparing 2 options on the eval set | Picked on scores and cost, within the monthly cap |
| Evaluation | RAGAS + our own retrieval metrics | Standard RAG evaluation library; retrieval metrics need no LLM |
| API | FastAPI with Server-Sent Events | Already stubbed; SSE gives streaming (UI-2) |
| Web interface | React + TypeScript (Vite), Tailwind CSS, shadcn/ui components | Needed for the side panel, streaming and dark mode (UI-1 to UI-9); Streamlit can't reach that polish |
| Quality | pytest, ruff, GitHub Actions, secret scan | Tests and checks on every push (NFR-7, NFR-9) |
| Packaging | Docker Compose (API + web) | One-command run for reviewers (NFR-8) |

## Evaluation plan

Every change to chunking, retrieval or prompts is judged by one command, `uv run python -m rag.eval`, which scores the system on a fixed question set and saves the result. The before-and-after table shows exactly what each change bought.

**Question set** (`eval/questions.csv`): 20 questions in week 2, 50 by week 4. The mix, with the value used in the `type` column:

- Direct lookups ("What is the maximum minor frame length?"): `lookup`
- Values from tables: `table`
- Multi-chapter questions, with the expected chapter order (tests FR-15): `multi_chapter`
- Questions that name a chapter (tests FR-10): `names_chapter`
- At least 5 questions the standard does not answer (tests FR-6): `unanswerable`

The first 21 questions (week 2) cover Chapters 4, 9, 10 and 11 and have no unanswerable questions yet; those come with the 50-question set (task T21). TODO (T21): also add `names_chapter` questions, including one like "What is the sync pattern in a Chapter 10 packet header?", whose answer is in Chapter 11 (a known limit, ADR 0012).

Columns: `id, chapter, type, question, expected_answer, source_section, page`. The file is UTF-8 text. A field with several values separates them with `;`. Chapter, section and page can have several values: `10;11`, `10.5.1;11.2.7.2`, `10-17;11-50`. Sections and pages pair up by position, one page per section. For a multi-chapter question the chapters are listed in the expected answer order. Pages are printed page labels kept as text (`4-7`, `A-1`), and sections are text too (`4.6`, `Appendix 10-A`). Questions refer to section and page, not chunk IDs, which change with the chunk settings (ADR 0006). An unanswerable question leaves expected_answer, source_section and page empty. `rag/eval.py` reads and checks the file. A test checks that every section and page is found in the built search data, when it has been built.

**Metrics and targets** (from the requirements):

| Metric | What it checks | Target | Requirement |
| --- | --- | --- | --- |
| Hit rate at 5 | The right section is in the top 5 chunks | 85% or more | NFR-1 |
| MRR | How high the right section ranks | Tracked, no target | NFR-1 |
| Faithfulness (RAGAS) | Every claim is supported by the retrieved text | 0.85 or more | NFR-2 |
| Answer relevancy (RAGAS) | The answer addresses the question | Tracked, no target | NFR-2 |
| Citation accuracy | Cited section matches the expected section | 90% or more | NFR-3 |
| Refusals | Unanswerable questions get "Not found in IRIG 106" | All of them | NFR-4 |
| Chapter order | Multi-chapter answers follow the FR-15 rule | Tracked, used to tune margin m | FR-15 |
| Latency | Time to full answer on a laptop | Under 10 s | NFR-5 |

**Retrieval scoring** (ADR 0010). Vector, keyword and hybrid search are scored separately, each over its top 20 results. LangChain's hybrid search is scored too when the optional `compare` packages are installed (ADR 0011). When a question names one chapter, our three methods search only that chapter, as the app will; LangChain always searches all chapters (ADR 0012). A result matches an expected section when it has the same section or a subsection of it (`4.3.2.1` for `4.3.2`, never the parent `4.3`). Inside an appendix, `B.1` in Chapter 10 belongs to `Appendix 10-B`. The result must also come from one of the question's chapters. A `multi_chapter` question needs all its sections, and its rank is where the last one appears. Other questions need any one of their sections. Unanswerable questions are left out of hit rate and MRR.

Results go to `eval/results/retrieval-<date>-<time>.json`. Each file holds the settings read from the build, the totals for each method, and for each question its rank and its top 5 (chunk id, chapter, section, page label, score, never the text). The files are committed, so two runs can be compared question by question. The README keeps a table of each run: what changed and what moved.

## Repo structure and working rules

The code lives in [standards-rag-assistant](https://github.com/haneefsyed027/standards-rag-assistant). It is built in VS Code with the Claude extension, and each step is reviewed before it merges.

```
standards-rag-assistant/
  CLAUDE.md              rules for Claude in VS Code
  docs/                  requirements, design (copies of these docs)
  data/raw/              IRIG 106-24R1 PDFs (git-ignored)
  data/index/            Chroma + BM25 index (git-ignored)
  data/models/           downloaded embedding model (git-ignored)
  data/feedback.jsonl    thumbs up/down log (git-ignored)
  src/rag/
    config.py            settings from .env (provider, model, paths)
    ingest.py            PDF to pages to sections        FR-1, FR-2
    chunk.py             sections to chunks + metadata   FR-2
    index.py             embed, build Chroma + BM25      FR-3
    keyword.py           BM25 keyword search             FR-3
    retrieve.py          hybrid search, chapter filter   FR-10
    compare_langchain.py LangChain search, for eval only NFR-1
    answer.py            citations, not-found, parts     FR-5, FR-6, FR-15
    chapters.py          chapter order, split, titles    FR-15
    llm/                 LLM and Embedder interfaces,    FR-12
                         gemini.py, embed.py (fastembed)
    messages.py          plain texts about a question    NFR-10, UI-6
    safe_log.py          removes keys from error texts   NFR-7
    startup.py           build on startup, app status    FR-3, FR-8
    service.py           models and data kept for /ask   FR-4
    api.py               /health, /ask, /ask/stream      FR-4, FR-8
    eval.py              runs the question set           FR-9
  web/                   React + TypeScript app          FR-11, UI-1..9
  eval/questions.csv
  eval/results/
  tests/
  docker-compose.yml
  .env.example
```

**Working rules**

1. One feature per branch and pull request, matching one milestone step.
2. Ask Claude for a plan first, then the code. Tests come with the code, never later.
3. Read every line Claude writes until you can explain it.
4. `uv run pytest` and `uv run ruff check` pass before every commit.
5. Never commit `data/raw/`, `.env` or API keys. Keys live in `.env` only.
6. After each milestone, re-run the evaluation and log the result.

## Milestones

The detailed task list (38 tasks, about 72 hours) is tracked separately. Weeks run Thursday to Wednesday.

| Week | Dates | Milestone | Done when |
| --- | --- | --- | --- |
| 1 | 10 to 16 Dec | Design approved; ingestion working | Sections with page numbers extracted from Ch 4 and 10 |
| 2 | 17 to 23 Dec | Index and first retrieval numbers | Hit rate at 5 and MRR on 20 questions |
| 3 | 24 to 30 Dec | First cited answer end to end | `/ask` returns cited, chapter-grouped answers and "Not found" |
| 4 | 31 Dec to 6 Jan | Baseline evaluation published | 50 questions; RAGAS and retrieval scores in README; eval LLM chosen; UI chat layout working on sample JSON |
| 5 | 7 to 13 Jan | Scores improved; UI usable | Before/after results; UI connected to the real API, with streaming and the citation panel |
| 6 | 14 to 20 Jan | Version 1 shipped | Full UI, Docker, green CI, README, demo video |

## Risks and open questions

| Risk | Effect | Fallback |
| --- | --- | --- |
| Tables and figures extract badly | Answers about table values are wrong | Measure with the table questions; try PyMuPDF table extraction; list as a known limit (FR-14 is a Could) |
| Section headings are hard to detect | Citations point to the wrong section | Numbering pattern (e.g. 4.3.2) plus position on the page, checked against the contents pages (ADR 0005); fall back to page-only citations |
| LLM invents facts | Wrong answers that look right | Strict prompt, two-check "Not found" rule, faithfulness tracked every run |
| Gemini free-tier limits or changes | Development slows | FR-12 makes switching a one-line change; local Ollama as backup |
| UI takes longer than planned (React is new) | Week 6 slips | UI-7 and UI-8 are Should and drop first; core RAG and evaluation are never cut |
| Time slips (10 to 12 hours a week) | Version 1 ships late | Track actual hours weekly; re-plan at the end of each week |

**Open questions**

- [ ] Which LLM for evaluation and the demo (decide in week 4)
- [ ] Where to host the demo in week 6: a free cloud tier, or local Docker plus the demo video
