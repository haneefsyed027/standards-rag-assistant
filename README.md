# Standards RAG Assistant

A retrieval-augmented generation (RAG) assistant that answers questions about long technical standards, starting with the public **IRIG 106** telemetry standard, and cites the exact section for every answer.

> Status: work in progress (week 1 of 6).

## Why this project
Long, dense standards full of tables are a hard case for RAG. This project focuses on **measured answer quality**: every change to chunking or retrieval is scored against a hand-written evaluation set.

## Planned features
- [ ] PDF ingestion that keeps section numbers, tables and captions
- [ ] Vector, keyword and hybrid retrieval, with a reranker
- [ ] Answers with section/page citations, and "not found" instead of guessing
- [ ] Evaluation suite (RAGAS / DeepEval) run in CI
- [ ] FastAPI backend, web UI, Docker, live demo

## Evaluation results
| Version | Retrieval | Context recall | Faithfulness |
| --- | --- | --- | --- |
| _coming soon_ | | | |

## Project layout
```
src/rag/       application code (ingestion, retrieval, API)
tests/         unit tests (pytest)
eval/          evaluation questions and scoring scripts
data/raw/      source PDFs (public documents only, not committed)
notebooks/     experiments
```

## Getting started
```bash
uv sync
uv run uvicorn rag.api:app --reload
uv run pytest
```

## Data
Uses only publicly available standards documents. Source PDFs are not committed to this repository.
