# 0012. Chapter filter: when to search only one chapter

- **Date:** 2026-12-27
- **Status:** Accepted
- **Requirements:** FR-10, FR-15, UI-5

## Context
FR-10 says that when the user names a chapter, in the question or with the filter, only that chapter
is searched. People write chapters in several ways, name more than one, or name a chapter that is not
included. The saved keywords also don't say which chapter a chunk belongs to.

## Decision
`choose_chapter` in `rag/retrieve.py` decides, and the searches take the result as `chapter`.

1. **Exactly one chapter named:** search only that chapter. "Chapter 4", "Ch 10", "ch. 11" and
   "ch10" all count, in capitals or not.
2. **Two or more named:** search all chapters, because it is a multi-chapter question (FR-15).
3. **A chapter we don't have** (e.g. Chapter 6): search all chapters, and return the number in
   `unavailable`, so the answer can say it isn't included (T19).
4. **A chapter passed by the caller** (the UI dropdown) wins over the question. If we don't have it,
   rule 3 applies.
5. **Which chapters we have** is read from the built data, not from a list in the code.
6. **A second number without the word "chapter"** always counts after "Chapters". After "Chapter" it
   counts only if we have that chapter. So "Chapter 10 and 11" names two, but the 16 in "in
   Chapter 4, 16 bit words" is ignored.

`choose_chapter` returns `searched_chapter`, the chapter actually searched (None for all), so an
answer can say "Searched Chapter 4 only".

**How each search filters.** Vector search uses Chroma's `where` filter. For keyword search, Chroma
gives the ids of the chapter's chunks, and other chunks are dropped before the best 20 are taken, so
there can still be 20. This is safe because the app checks that both parts come from the same build.
Words are still weighed over all chapters, so a chunk's BM25 score does not change.

## Result
[Results file](../../eval/results/retrieval-2026-12-27-0924.json), 21 questions, top 20. The
evaluation now uses `choose_chapter` for our three methods. No question names a chapter, so nothing
should change, and nothing did: every rank, top 5 and score is the same as before.

| Method | Hit@5 | MRR |
| --- | --- | --- |
| Vector | 20/21 (95%) | 0.863 |
| Keyword | 19/21 (90%) | 0.810 |
| Hybrid (ours, default) | 21/21 (100%) | 0.855 |
| Hybrid (LangChain, never filtered) | 21/21 (100%) | 0.855 |

This shows that the rules do not filter by mistake on these questions. It does not show that
filtering improves answers; that needs `names_chapter` questions (T21).

LangChain always searches all chapters. Once there are `names_chapter` questions, its scores are no
longer a like-for-like comparison on them. The evaluation prints a note about this.

## Known limits
- **"Chapter 10" can mean the recorder file format, not the chapter.** Packet formats are in
  Chapter 11. For "What is the sync pattern in a Chapter 10 packet header?", 7 of the top 8 results
  without a filter are from Chapter 11, including Section 11.2.1.1 on page 11-5, which has the
  answer. The filter keeps only Chapter 10, so all 7 are lost. We follow FR-10 as written.
- "Ch 10" can also mean a channel. It is read as a chapter.
- "Chapter 4 and 6" is read as Chapter 4 only, because of rule 6. "Chapters 4 and 6" is read as two.
- "Chapter four" is not recognised, so all chapters are searched.

## Later
- **TODO (T21):** add a `names_chapter` question like the Chapter 10 packet header one, to measure
  the first limit.
- **Idea for T19:** when a filtered search finds little, suggest "All chapters" in the message to the
  user.

## Alternatives considered
- **Filter only on "in", "from" or "of Chapter 10":** would avoid some cases of the first limit, but
  is easy to break and misses "Chapter 4 sync pattern".
- **Save the chapter in `keywords.json`:** needs a new file version and a rebuild of about 4 minutes,
  for something Chroma already stores and returns in about 2 ms.
- **Read the chapter from the chunk id ("c4-0132"):** works today, but would break without warning if
  the id format changed.
- **Filter after taking the top 20:** simpler, but often leaves only a few results.

## Consequences
- No rebuild is needed.
- `/ask` does not use the filter yet. It will take an optional `chapter`, call `choose_chapter`, and
  pass `searched_chapter` to `hybrid_search`.
