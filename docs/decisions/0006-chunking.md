# 0006. Chunks of at most 500 tokens, one page each, split in plain Python

- **Date:** 2026-12-17
- **Status:** Accepted
- **Requirements:** FR-2, FR-5, FR-12, NFR-3

## Context
The design planned chunks of 500 to 800 tokens, split with LangChain, and bge-small as the
embedding model. bge-small reads at most 512 tokens and ignores the rest without an error, so the
end of a longer chunk could not be found by vector search.

Options were tried on Chapters 4, 9, 10 and 11 before any code was written. Sizes are in tokens of
the bge-small tokenizer. These counts are from that trial, so they differ slightly from the final ones.

| Option | Chunks | Over 512 tokens |
| --- | --- | --- |
| **One page per chunk, limit 500, split between lines** | 791 | 0 |
| The same with the LangChain splitter | 800 | 0 |
| The same, with tokens estimated as characters / 4 | 743 | 67 (largest 1,437) |
| One page per chunk, limit 700 | 676 | 102 |
| Chunks may cross pages, limit 500 | 617 | 0 |

## Decision
1. **Size:** at most 500 tokens, including the context line (5) and the 2 special tokens the model
   adds. Tokens are counted with the embedding model's own tokenizer.
2. **Overlap:** up to 50 tokens, in whole lines, within the same section and page.
3. **One page per chunk.** Every chunk cites exactly one printed page.
4. **Split between lines, in plain Python** (`src/rag/chunk.py`). A line longer than the limit is
   split between words; the longest line in the PDFs is 137 tokens, so this does not happen today.
5. **Context line:** for search, each chunk starts with a line such as
   `Chapter 4 · Section 4.3.2 · Frame Structure`, so later chunks of a section still say what they
   are about. It is not part of the text shown to the user.
6. **Skipped:** pages that say only "This page intentionally left blank." or
   "END OF CHAPTER n", and 30 sections that contain only a heading. `11.2.3.1 Time Data Packets,
   Format 0. Reserved.` is kept, because "Reserved" is the information.
7. **`chunk_id`** is the chapter and the position in it, e.g. `c4-0132`, numbered after skipping.

Result: 43 chunks in Chapter 4, 387 in Chapter 9, 159 in Chapter 10 and 200 in Chapter 11 (789).

## Alternatives considered
- **LangChain text splitter:** gives almost the same chunks but adds about 34 packages. Its strength
  is finding good split points, and here the sections and pages already provide most of them.
- **Chunks that cross pages:** 353 of the 617 would cover two or more pages, so citing the first
  page would often be wrong.
- **An embedding model that reads longer text:** possible later through `EMBEDDING_MODEL`, if the
  evaluation shows that longer chunks help.

## Consequences
- Citations always name the page the words are on.
- Chunks are shorter than planned (median about 230 tokens), and about 23 of 375 page breaks inside
  a section fall in the middle of a sentence, which is then split over two chunks.
- A `chunk_id` is the same on every run with the same PDFs and settings, but changes when the chunk
  settings change. Evaluation questions and feedback must refer to section and page.
- Changing the embedding model means checking `MAX_TOKENS` and `SPECIAL_TOKENS` in `chunk.py`.
- The first run needs an internet connection to download the tokenizer (about 700 KB).
- `tokenizers` is kept below 1.0, which changed its API; `sentence-transformers` needs the older one.
- No evaluation result yet, because retrieval does not exist yet. 500 and 50 are starting values
  to tune with the week 2 questions.
