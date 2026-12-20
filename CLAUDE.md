# CLAUDE.md

Guidance for Claude (VS Code extension) working in this repository.

## What this project is
A RAG assistant that answers questions about the public IRIG 106-24R1 telemetry standard,
with a citation (chapter, section, page) for every claim. The spec lives in the repo:

- `docs/requirements.md` — what to build. Requirement IDs: FR-x, UI-x, NFR-x.
- `docs/design.md` — how to build it: architecture, answer design, UI design, tech stack.
- `docs/decisions/` — Architecture Decision Records (ADRs): why the design changed.

Read the relevant requirement and design section before writing code. If a request conflicts
with them, say so and ask before building.

## Commands
```bash
uv sync                                  # install dependencies
uv run pytest                            # run tests
uv run ruff check . && uv run ruff format --check .
uv run uvicorn rag.api:app --reload      # run the API
uv run python -m rag.ingest              # build the index (once PDFs are in data/raw)
uv run python -m rag.eval                # run the evaluation set
```

## Layout (target, see docs/design.md)
`src/rag/` config, ingest, chunk, index, keyword, retrieve, answer, llm/, startup, api, eval ·
`web/` React + TypeScript UI · `eval/` questions and results · `tests/` pytest ·
`data/raw/` source PDFs (git-ignored) · `data/index/` built index (git-ignored).

## Working rules
1. **Plan first.** For each task, propose a short plan (files, functions, tests) and wait for
   approval before writing code.
2. **Small steps.** One feature per branch and pull request, matching one schedule task.
   Name branches `feat/<short-name>`; mention requirement IDs in commit messages,
   e.g. `Add section heading detection (FR-2)`.
3. **Tests come with the code.** Every new function gets pytest tests in the same change.
   `uv run pytest` and `uv run ruff check .` must pass before committing.
4. **Explain as you go.** After writing code, explain what it does and why, in plain words.
   The author must be able to explain every line.
5. **Secrets.** API keys live only in `.env` (git-ignored). Never print, log, hard-code or
   commit a key. Add new settings to `.env.example` with an empty value.
6. **Data.** Only the public IRIG 106 PDFs. Never add proprietary or employer data, documents,
   logs, configs or customer names — not even as examples or test fixtures.
   Never commit anything in `data/raw/` or `data/index/`.
7. **User-facing text** is plain language and says what to do next; no internal terms
   such as "index" or stack traces (NFR-10).
8. **LLM and embedding calls go through `rag/llm/`** (one interface, one class per provider),
   never directly from other modules (FR-12).

## Keeping docs in sync (with every pull request)
- **CHANGELOG.md:** add a line under `## [Unreleased]` describing the change for users.
- **docs/design.md:** update it if the change alters the design.
- **docs/decisions/:** if a design decision was made or changed (e.g. chunk size, model,
  ranking rule), add an ADR using `docs/decisions/0000-template.md`, numbered in order.
  Include the evaluation result that justified it when there is one.
- **eval results:** after any change to chunking, retrieval or prompts, run the evaluation
  and reference the results file in the ADR or CHANGELOG.

## Study notes (author's private notes repo)
If the folder `../rag-study-notes` exists, after finishing a module add or update
`../rag-study-notes/modules/<module>.md` using the template in that repo:
what it does, how it works, concepts, why this way, and three "explain it yourself"
questions (leave the answers blank for the author). Do not copy these notes into this repo.
