# 0007. bge-small run with fastembed, stored in Chroma, rebuilt from scratch every time

- **Date:** 2026-12-18
- **Status:** Accepted
- **Requirements:** FR-3, FR-12, NFR-5, NFR-8, NFR-10

## Context
The 789 chunks from ADR 0006 must be turned into vectors with bge-small (`BAAI/bge-small-en-v1.5`)
on a laptop CPU, saved in Chroma, and rebuilt with one command (FR-3). Two libraries can run
bge-small locally: `sentence-transformers`, which needs PyTorch, and `fastembed`, which uses
ONNX Runtime.

Only fastembed was measured. PyTorch was not tried because it is about 1 GB to install. These
numbers are from the development laptop (8 logical CPUs, Windows 11, Python 3.13), on 2026-12-18.

| What | Result |
| --- | --- |
| Packages added to `uv.lock` by `chromadb` + `fastembed` | 51 (62 → 113); 5 of them are there only for fastembed |
| Installed size added | 183 MB (293 → 476 MB); fastembed's own 5 packages about 16 MB |
| Model download (first run only) | 67 MB, about 15 s |
| Model load, already downloaded | about 1 s |
| Embedding all 789 chunks | 182 to 201 s (about 4 chunks per second) |
| Full `uv run python -m rag.ingest` | 3 min 48 s with the download, 3 min 38 s without |

Batch sizes from 1 to 256 and sorting chunks by length gave no real speed-up (200 chunks took
50 to 84 s), and ONNX Runtime already uses all 8 CPUs. The full-precision ONNX model was no faster
than fastembed's quantized one, and gave the same vectors (cosine similarity 1.0000 on 100 chunks).

## Decision
1. **fastembed** runs the model, through `FastEmbedEmbedder` in `src/rag/llm/embed.py`, behind the
   `Embedder` interface in `src/rag/llm/base.py` (FR-12). `EMBEDDING_MODEL` picks the model. The
   model is saved in `data/models/` (`EMBEDDING_CACHE_DIR`), not in the system's temporary folder,
   which Windows may clean out.
2. **Query prefix:** questions start with `Represent this sentence for searching relevant
   passages: `, as the bge v1.5 model card recommends; chunks get no prefix. Our class adds it, not
   fastembed (its `query_embed` adds nothing for bge), so it is never added twice.
3. **Chroma** saves the chunks in `data/index/chroma`, collection `irig106`, comparing vectors by
   cosine distance. We always pass our own vectors (`embedding_function=None`), so Chroma never
   downloads its own model. Anonymous usage statistics are turned off.
4. **Saved with each chunk:** id `chunk_id`; document `chunk.text` (shown to the user, without the
   context line); vector of `chunk.embedding_text` (with the context line); metadata `source`,
   `chapter`, `page_index`, and `section`, `title`, `page_label` when they exist (Chroma cannot
   store an empty value).
5. **Saved with the collection:** `embedding_model`, `dimension`, `max_tokens`, `overlap_tokens`,
   `chunk_count`, `built_at`. Retrieval will refuse to search a build made with another model.
6. **Every build starts from scratch.** All chunks are embedded first; only then is the old
   collection deleted and a new one written. Adding to the old one is not safe, because a
   `chunk_id` is a position: a rebuild with fewer chunks would leave old ones behind.

## Alternatives considered
- **sentence-transformers (PyTorch):** the reference way to run bge, but PyTorch is about 1 GB, and
  Chroma already installs ONNX Runtime. Not measured.
- **Add or update chunks by id (upsert):** faster for small changes, but leaves stale chunks when
  the count drops, and the PDFs change rarely.
- **Build into a second collection, then swap:** keeps the old build even if saving fails half way.
  Saving takes about 1 s, so the extra code is not worth it yet.
- **Smaller batches or a full-precision model for speed:** measured, no gain (see Context).

## Consequences
- One command rebuilds everything, and running it twice gives the same 789 chunks, no duplicates.
- A full build takes about 3.5 minutes on this laptop, much slower than the 15 to 40 s first
  estimated. That is fine for a manual rebuild. The automatic build on startup (FR-3) will need a
  "preparing" message and `/health` reporting not ready (FR-8) while it runs.
- fastembed can only run the models on its supported list, which limits FR-12. Another model
  needs `MAX_TOKENS` and `SPECIAL_TOKENS` in `chunk.py` checked (ADR 0006), a rebuild, and its query
  prefix added to `QUERY_PREFIXES`.
- fastembed's bge-small is a quantized copy of the original model. Its vectors matched the
  full-precision ONNX model, but were not compared with PyTorch.
- `chromadb` adds 46 packages, among them a Kubernetes client and OpenTelemetry. They are unused
  here, but come with Chroma.
- Tests use a fake embedder and a real Chroma database in a temporary folder. Hugging Face is put
  in offline mode during tests, so nothing is ever downloaded.
- With or without the query prefix: no evaluation result yet, because the question set comes in
  week 2. The prefix only changes how questions are embedded, so both can be compared without a
  rebuild.
