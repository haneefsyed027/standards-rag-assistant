# 0009. Build on startup in a background thread, with one readiness check

- **Date:** 2026-12-20
- **Status:** Accepted
- **Requirements:** FR-3, FR-8, NFR-10

## Context
On startup the app must build the search data if the PDFs are there but nothing is built, and say
where to download the PDFs if they are missing (FR-3). A full build takes about 4 minutes
(ADR 0007), far too long to hold up the server. ADR 0008 also left a gap: if a build stops between
replacing Chroma and renaming `keywords.json`, the two parts differ, and something must notice.

Measured on the laptop from ADR 0007, on 2026-12-20:

| What | Result |
| --- | --- |
| Checking that the saved data is ready | 0.28 s the first time, then about 0.04 s |
| Longest pause of the main thread while a background thread embeds (14 s test) | 85 ms |
| Real build of 789 chunks with the server running: first `/health` call, while the PDFs were read | 4.4 s |
| The same build: slowest `/health` call after that | 0.23 s |
| Reading an already opened Chroma collection after another program rebuilt it | fails with `NotFoundError`; looking it up again works |
| A file lock (`filelock`) held by a program that is killed | released at once |

## Decision
1. **One readiness check:** `check_search_data` in `src/rag/index.py` returns the opened keywords and
   collection, or `None`. Ready means: both parts load, `built_at` is the same, the number of chunks
   is the same in the keywords, Chroma's metadata and Chroma itself, and the data was made with the
   current `EMBEDDING_MODEL`. Retrieval (T14) uses the same function.
2. **Background thread:** `src/rag/startup.py` builds in a daemon thread if the data is not ready and
   the PDFs are present. Ready data is used even if the PDFs are gone.
3. **503 until ready:** `/health` and `/ask` return 503 with `status`, a plain `message` and, when
   known, `done` and `total` passages. `status` is `ready`, `preparing`, `pdfs_missing` or `failed`.
   `/health` returns 200 only when ready. The state is checked on every request, so a manual rebuild
   is noticed without a restart.
4. **One build path:** `build_from_pdfs` in `src/rag/ingest.py` is used by both startup and
   `uv run python -m rag.ingest`, which stays the only rebuild command and always rebuilds.
5. **One build at a time:** a lock on `data/index/build.lock`, also across programs. The command stops
   with a message if a build is running. The app waits, then builds only if still needed.
6. **No automatic retry** after a failed build. The message says what to fix and which command to run.

## Alternatives considered
- **Build before the server starts:** simple, but for 4 minutes nothing answers, not even `/health`.
- **Build in a separate process:** would not pause the server at all, but needs its own way to report
  progress and errors. Only the few seconds of reading PDFs cause a noticeable pause, which does
  not justify it.
- **200 from `/health` with "not ready" in the body:** Docker and other tools look only at the status
  code, so they would send questions too early.
- **A lock file with a process id, our own code:** stays behind after a crash. `filelock` was already
  installed by `huggingface-hub`, so listing it adds no new package.

## Consequences
- A new user only has to add the PDFs and start the app.
- A build that was interrupted at any point is noticed and done again at the next start.
- Changing `EMBEDDING_MODEL` causes a rebuild at the next start.
- The web interface must read the body of a 503 response to show the message.
- T14 must call `check_search_data` for each question, not keep the collection from an earlier one.
  **Changed by ADR 0015:** the data is kept until the id of the collection changes.
- A Docker health check needs a start period longer than the build.
- **Known limit:** PDFs added or changed after a successful build are not noticed. Run the command.
- **Known limit:** with `--reload`, saving a Python file during a build starts the build again.
