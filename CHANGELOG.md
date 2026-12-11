# Changelog

All notable changes to this project are listed here, newest first.
Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- LLM interface with a Gemini provider. The model is chosen with `LLM_PROVIDER` and `LLM_MODEL`
  in `.env` (FR-12). Errors are shown in plain language and never include the API key.
  See ADR 0002.
- Settings loaded from `.env` (`src/rag/config.py`).
- Requirements (`docs/requirements.md`) and design (`docs/design.md`) documents, with
  architecture and UI layout diagrams.
- `CLAUDE.md` working rules, this changelog, and Architecture Decision Records in `docs/decisions/`.

### Changed
- The default Gemini model is now `gemini-3.5-flash-lite`, because `gemini-2.5-flash` is no
  longer available to new users. Update `LLM_MODEL` in your own `.env`.

## [0.1.0] - 2026-12-09

### Added
- Project scaffold: FastAPI stub with `/health` and `/ask`, pytest tests, evaluation folder.
