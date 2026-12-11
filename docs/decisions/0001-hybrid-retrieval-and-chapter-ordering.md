# 0001. Hybrid retrieval with chapter-grouped answers

- **Date:** 2026-12-10
- **Status:** Accepted
- **Requirements:** FR-6, FR-10, FR-15, NFR-1

## Context
IRIG 106 reuses the same terms (frame, sync, packet, time) across chapters with different
meanings, and is full of exact identifiers that pure vector search tends to miss.
Users often don't say which chapter they mean.

## Decision
Combine vector search (Chroma, bge-small) and BM25 keyword search, merged with Reciprocal Rank
Fusion, keeping the top 8 chunks. Group those chunks by chapter. Order chapters by their best
chunk's score; when two scores are within a margin *m* (start 0.10), use chapter-number order.
Answer "Not found in IRIG 106" when the best score is below a threshold *t* or the model says
the chunks don't contain the answer.

## Alternatives considered
- Vector search only: simpler, but weaker on exact terms and section numbers.
- Always chapter-number order: predictable, but buries the most relevant chapter.
- Always score order: fragile when scores are nearly equal.

## Consequences
Two indexes to build and keep in sync. *m* and *t* must be tuned on the evaluation set
(multi-chapter and unanswerable questions) in week 4.
