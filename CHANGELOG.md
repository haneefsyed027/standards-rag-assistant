# Changelog

All notable changes to this project are listed here, newest first.
Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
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
- LLM interface with a Gemini provider. The model is chosen with `LLM_PROVIDER` and `LLM_MODEL`
  in `.env` (FR-12). Errors are shown in plain language and never include the API key.
  See ADR 0002.
- Settings loaded from `.env` (`src/rag/config.py`).
- Requirements (`docs/requirements.md`) and design (`docs/design.md`) documents, with
  architecture and UI layout diagrams.
- `CLAUDE.md` working rules, this changelog, and Architecture Decision Records in `docs/decisions/`.

### Changed
- Citations show the page number printed in the standard (e.g. `Page 4-12`), not the PDF
  page position, so you can find the page in your copy (ADR 0003).
- Citation wording is now designed to be shown in full: `Chapter 4 · Section 4.3.2 · Page 4-12`
  (UI-3).
- The default Gemini model is now `gemini-3.5-flash-lite`, because `gemini-2.5-flash` is no
  longer available to new users. Update `LLM_MODEL` in your own `.env`.

## [0.1.0] - 2026-12-09

### Added
- Project scaffold: FastAPI stub with `/health` and `/ask`, pytest tests, evaluation folder.
