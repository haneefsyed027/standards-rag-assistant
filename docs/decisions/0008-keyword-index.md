# 0008. Our own BM25 keyword index, saved as JSON beside Chroma

- **Date:** 2026-12-19
- **Status:** Accepted
- **Requirements:** FR-3, NFR-1

## Context
ADR 0001 combines vector search with BM25 keyword search, because the standard is full of exact
terms ("0xEB25", "4.3.2", "Format 1") that vectors tend to miss. The design named the `rank-bm25`
library. Still to decide: library or own code, how text is split into keywords, which text is
searched, and how the result is saved.

Options were tried on the 789 chunks before any code was written. The laptop is the one from
ADR 0007.

| | Own code | rank-bm25 | bm25s |
| --- | --- | --- | --- |
| Code to understand | about 25 lines for BM25 itself | 257 lines | about 9,000 lines |
| New packages | 0 | 1 | 1 |
| Building from split words | 0.07 s | 0.05 s | 0.12 s |
| One search | 1.8 ms | 1.4 ms | 0.1 ms |

Ways to split text were compared with 20 rough questions, written by looking at the section
headings. They only served to pick a starting point. **They are not the evaluation set and these are
not evaluation results.** MRR is higher when the right section ranks nearer the top (1.0 is best).

| Splitting | Text searched | Right section 1st | In top 5 | MRR |
| --- | --- | --- | --- | --- |
| Plain words | with context line | 8 of 20 | 15 | 0.57 |
| + dotted numbers kept whole | with context line | 9 | 18 | 0.63 |
| + stop words removed | with context line | 11 | 19 | 0.75 |
| **+ joined "format 1", "chapter 10"** | **with context line** | **14** | **19** | **0.82** |
| The same | chunk text alone | 9 | 17 | 0.62 |

## Decision
1. **Our own BM25** in `src/rag/keyword.py`, with the usual starting values `K1 = 1.5` and
   `B = 0.75`. This replaces `rank-bm25` in the design.
2. **Splitting:** `split_words` is used for both chunks and questions. It makes everything lower-case;
   keeps dots inside a term (`4.3.2`, `802.3`); removes thousands commas (`65,535`); treats `Ch10`,
   `Ch 10` and `Chapter 10` the same; and splits at all other punctuation (`Intra-Packet` gives
   `intra` and `packet`). "Format N" and "Chapter N" also give one joined keyword, because a number
   such as "1" is too common to help alone.
3. **Stop words** such as "the" and "what" are left out. "I" is kept, because "Class I" is a term.
4. **Text searched:** `chunk.embedding_text`, with the context line, as for the vectors. Without it,
   only the first chunk of a section contains the section number and title.
5. **Saved** in `data/index/keywords.json`, with a version number, the chunk count and the build time.
6. **Built in the same step as Chroma**, from the same chunks and with the same ids. The keywords go
   to a temporary file before Chroma is replaced, and the file is renamed last. Both store the same
   `built_at`.

## Alternatives considered
- **rank-bm25:** small, but a package for about 25 lines we can write, test and explain ourselves.
- **bm25s:** much faster, but 1.8 ms is already far below the 10 s limit for an answer (NFR-5). Its
  top 5 scores matched our trial code on all 20 questions, apart from a constant factor it leaves out.
- **Pickle:** can run code when opened, and cannot be read by a person.
- **Chunk text alone:** worse in the trial (see Context).

## Consequences
- No new packages, and every line can be explained.
- The keywords add less than a second to the 3.5-minute build. The file is about 0.6 MB.
- **Known limit, no stemming:** different forms of a word do not match, so "named" does not find
  "naming" and "field" does not find "fields". Vector search is expected to cover part of this.
- **Known limit, hexadecimal without 0x:** "EB25" does not match "0xEB25".
- If the build stops between replacing Chroma and renaming the file, the two parts differ. Retrieval
  (T14) must compare `built_at` in both before searching.
- Changing `split_words` means adding 1 to `VERSION` and building again, or old files would be
  searched with the wrong keywords.
- `K1`, `B`, the stop words and the joined keywords are starting values, to check with the evaluation
  set (T11). LangChain's `BM25Retriever` will be compared then too; it splits only at spaces
  by default, so it should be run with and without our `split_words`.
- The chapter filter (FR-10) is not included. It must be applied before taking the top results.
