# Standards RAG Assistant

A retrieval-augmented generation (RAG) assistant that answers questions about long technical standards, starting with the public **IRIG 106** telemetry standard, and cites the exact section for every answer.

> Status: work in progress (week 1 of 6). See the [requirements](docs/requirements.md), [design](docs/design.md) and [changelog](CHANGELOG.md).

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
uv run uvicorn rag.api:app
```

Put the PDFs in `data/raw/` first (see [Data](#data)). The first start prepares them for search, which takes about 4 minutes. Open <http://127.0.0.1:8000/health> to see the progress; it says `ready` when done.

If you add or change PDFs later, prepare them again with `uv run python -m rag.ingest`. Run the tests with `uv run pytest`.

## Data
Uses only the public IRIG 106-24R1 telemetry standard (Range Commanders Council, Distribution A: approved for public release). Source PDFs are not committed to this repository.

Download these chapters from the [RCC 106-24R1 page](https://www.trmc.osd.mil/wiki/x/V6H9Ew) into `data/raw/`:

| Chapter | Save as |
| --- | --- |
| 4 Pulse Code Modulation Standards | `chapter04_pcm.pdf` |
| 9 Telemetry Attributes Transfer Standard | `chapter09_tmats.pdf` |
| 10 Digital On-board Recorder Standard | `chapter10_recorder.pdf` |
| 11 Recorder Data Packet Format Standard | `chapter11_packet_format.pdf` |

## Documentation
- [Requirements](docs/requirements.md)
- [Design](docs/design.md), with [architecture](docs/images/architecture.png) and [UI layout](docs/images/ui-layout.png) diagrams
- [Decision records](docs/decisions/)
- [Changelog](CHANGELOG.md)
