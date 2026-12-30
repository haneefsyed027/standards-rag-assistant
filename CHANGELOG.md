# Changelog

All notable changes to this project are listed here, newest first.
Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Plain messages for everything that can go wrong with a question (NFR-10, UI-6). A question that is
  too short, too long or missing, or a chapter that is not a whole number of 1 or more, now gets a
  message that says what to fix. Spaces at the ends of a question no longer count, and are removed
  before the search. Answers have a new field `message`: it says what to try when nothing is found, and
  which chapters were searched when you ask for one that is not included. Messages about settings in
  `.env` now say when to restart the app. See ADR 0016.
- The log now says why a question failed, not only the type of error. The API key, and anything that
  looks like a key, is removed first, also from the log of a failed preparation (NFR-7). See ADR 0016.
- `POST /ask` now returns the real answer: the text, its citations and the passages it was made from
  (FR-4, FR-7). Send `{"text": "your question"}`, and add `"chapter": 4` to search only that chapter.
  The first question after a start takes about a second longer. After the standard is prepared again,
  the next question uses the new data, without a restart. If something fails, the reply is a plain
  message. Without `GEMINI_API_KEY` the app still starts, and `/ask` says to add the key to `.env`;
  it then works without a restart. See ADR 0015.
- A question no longer waits forever if the answer service does not respond. The new setting
  `LLM_TIMEOUT_SECONDS` (30) decides how long to wait.
- When an answer uses several chapters, it now has one part per chapter, each with a heading, its own
  text and its own citations (FR-15). The best match comes first; chapters that match about equally
  well are in chapter-number order. The new setting `MULTI_CHAPTER_MARGIN` (0.10) decides what
  "about equally" means. Known limit: an answer sometimes includes a chapter it did not need. See
  ADR 0014.
- Questions now get a real answer from the command line: `uv run python -m rag.answer "your
  question"` prints the answer, its citations (chapter, section, title and page) and the status
  (FR-5, FR-6, FR-7). It needs `GEMINI_API_KEY` in `.env`. A citation can only point to a passage
  the answer was made from. If the standard does not contain the answer, or no source can be shown
  for it, the reply is "Not found in IRIG 106". The new setting `NOT_FOUND_THRESHOLD` (0.60) decides
  how close a passage must be to the question. See ADR 0013.
- Search can now be limited to one chapter (FR-10). If a question names exactly one chapter
  ("in Chapter 4", "Ch 10", "ch. 11"), only that chapter is searched; a chapter chosen with a filter
  wins over the question. If it names several, or one that is not included, all chapters are searched.
  The evaluation uses it too, and its scores are unchanged,
  because no question names a chapter yet
  ([results](eval/results/retrieval-2026-12-27-0924.json)). Known limit: "Chapter 10 packet header"
  searches only Chapter 10, but packet formats are in Chapter 11. See ADR 0012.
- Hybrid search: vector and keyword search are now merged into one list, so a passage that ranks
  well in both comes first (FR-9, NFR-1). `uv run python -m rag.eval` scores it next to the other
  two. The right section is in the top 5 for 21 of 21 questions, against 20 for vector search and
  19 for keyword search; MRR is 0.85, against 0.86 and 0.81
  ([results](eval/results/retrieval-2026-12-26-2206.json)). See ADR 0011.
- The evaluation can also score the same search built with LangChain, for comparison. This is
  optional: run `uv sync --group compare` first. It gave the same ranks as our own search on every
  question, so the app does not use it.
- `uv run python -m rag.eval` now scores how well search finds the expected sections for each
  question, with vector search and keyword search scored separately. It shows the hit rate in the
  top 5 and MRR in a short table, and saves each question's ranks and top 5 to a dated file in
  `eval/results/`, so later changes can be compared question by question (FR-9, NFR-1). First run
  ([results](eval/results/retrieval-2026-12-22-2107.json)): vector 20/21 in the top 5 (MRR 0.86),
  keyword 19/21 (MRR 0.81). If the standard has not been prepared yet, it says what to run.
  See ADR 0010.
- The evaluation set in `eval/questions.csv` now has 21 questions about Chapters 4, 9, 10 and 11,
  each with its type, the expected answer, and the expected section(s) and printed page(s), so
  search results and citations can be scored (FR-9, NFR-1, NFR-2, NFR-3). If a row is filled in
  wrongly, the evaluation says which row and what to fix.
- The app now prepares the standard for search by itself when it starts, if the PDFs are in
  `data/raw/` (FR-3). This takes about 4 minutes the first time; the app keeps responding and shows
  its progress. If the PDFs are missing, it says where to download them. If an earlier run was
  interrupted, it is done again at the next start. See ADR 0009.
- Only one build can run at a time. `uv run python -m rag.ingest` says so if another is running.
- `uv run python -m rag.ingest` now also saves the keywords of every passage, in the same step, so
  exact terms such as `0xEB25`, `4.3.2` or `Format 1` can be found (FR-3). This adds less than a
  second. Nothing new to install. Run the command again to add the keywords to an earlier build.
  Asking questions comes in a later version. See ADR 0008.
- `uv run python -m rag.ingest` now also prepares the passages for search: it turns each one into
  a vector with the bge-small model, run on your own computer, and saves them in `data/index/`
  (FR-3). Running it again replaces the earlier build, so nothing is duplicated. It takes about
  3.5 minutes on a laptop and shows its progress. The first run downloads the model (67 MB) into
  `data/models/`, so it needs an internet connection. The folders can be changed with `INDEX_DIR`
  and `EMBEDDING_CACHE_DIR`, and the model with `EMBEDDING_MODEL` (FR-12). See ADR 0007.
- `uv run python -m rag.ingest` reads the IRIG 106 chapter PDFs in `data/raw/` page by page
  and prints a summary per file (FR-1). Symbol-font characters are turned into real
  characters (φ, π, α, ≈, ∗), so they can be searched; any others are counted in the summary
  for review. Files without a chapter header, such as the cover and table of contents, are skipped.
  If the PDFs are missing, it says where to download them. The folder can be changed with
  `RAW_DIR`. See ADR 0003.
- The three sampling-factor formulas in Chapter 11 (pages 11-40 and 11-41) now read as clean
  text, e.g. `(1/2^K) * X`, instead of scattered pieces (FR-1). See ADR 0004.
- Section numbers and titles are now detected in Chapters 4, 9, 10 and 11, including appendices,
  so each passage can be traced to its section and printed page (FR-2). `uv run python -m rag.ingest`
  shows the number of sections per chapter and lists any section numbers that seem to be missing.
  Contents pages and acronym lists are left out. See ADR 0005.
- Sections are now split into short passages ("chunks"), each tagged with its chapter, section,
  title and one printed page, so every citation names the exact page (FR-2). Blank pages and
  sections with only a heading are skipped. `uv run python -m rag.ingest` shows the number of chunks
  per chapter. The first run downloads a small tokenizer file (about 700 KB), so it needs an
  internet connection. The embedding model can be changed with `EMBEDDING_MODEL` (FR-12).
  See ADR 0006.
- LLM interface with a Gemini provider. The model is chosen with `LLM_PROVIDER` and `LLM_MODEL`
  in `.env` (FR-12). Errors are shown in plain language and never include the API key.
  See ADR 0002.
- Settings loaded from `.env` (`src/rag/config.py`).
- Requirements (`docs/requirements.md`) and design (`docs/design.md`) documents, with
  architecture and UI layout diagrams.
- `CLAUDE.md` working rules, this changelog, and Architecture Decision Records in `docs/decisions/`.

### Changed
- `GET /health` returns `ready`, `preparing`, `pdfs_missing` or `failed` with a plain message, and
  status code 503 until questions can be answered (FR-8). Before, it always returned
  `{"status": "ok"}`. `POST /ask` returns the same 503 until then.
- Error messages name the command to run and avoid technical terms (NFR-10).
- The ingest summary counts appendix titles separately, e.g. `25 sections, 2 appendices`. Before,
  they were included in the number of sections.
- `data/index/`, where the search index will be stored, is now ignored by Git.
- Citations show the page number printed in the standard (e.g. `Page 4-12`), not the PDF
  page position, so you can find the page in your copy (ADR 0003).
- Citation wording is now designed to be shown in full: `Chapter 4 · Section 4.3.2 · Page 4-12`
  (UI-3).
- The default Gemini model is now `gemini-3.5-flash-lite`, because `gemini-2.5-flash` is no
  longer available to new users. Update `LLM_MODEL` in your own `.env`.

## [0.1.0] - 2026-12-09

### Added
- Project scaffold: FastAPI stub with `/health` and `/ask`, pytest tests, evaluation folder.
