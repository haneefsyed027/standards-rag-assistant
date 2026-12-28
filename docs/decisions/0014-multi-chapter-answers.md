# 0014. Multi-chapter answers: order, splitting and titles

- **Date:** 2026-12-29
- **Status:** Accepted
- **Requirements:** FR-5, FR-6, FR-15, UI-4

## Context
When the 8 passages come from several chapters, the answer needs one part per chapter, each with its
own text and citations. FR-15 sets the order: clearly better chapters first, and chapter-number order
when it is too close to call. Three things were open: how to compare scores (ADR 0011 made a
proposal), what "close" means with three or more chapters, and how to split the model's text.

## Decision
**Score.** A chapter's score is its best passage's RRF score divided by 2/61, the highest possible,
so it is between 0 and 1. The margin *m* is 0.10 (`MULTI_CHAPTER_MARGIN` in `.env`).

**Order.** Sort the chapters by score and go down the list. A chapter at most *m* below the **best
chapter of the current group** joins that group. Otherwise it starts a new group. Each group is in
chapter-number order.

This replaces the rule in the design, which compared each chapter with **the next one**. That rule
forms chains. For example, with Chapter 11 = 1.00, Chapter 10 = 0.93 and Chapter 4 = 0.86:

| Rule | Groups | Order |
| --- | --- | --- |
| Old: compare with the next one | {11, 10, 4} | 4, 10, 11 |
| New: compare with the group's best | {11, 10}, {4} | 10, 11, 4 |

The old rule puts Chapter 4 first although Chapter 11 is 0.14 better, which FR-15 does not allow. The
new rule never puts a chapter before one that is more than *m* better. Its cost: two close chapters
can be in different groups, like 10 and 4 here, and are then in score order.

The order is worked out from all 8 passages before the LLM is called, so the prompt can ask for the
sections in that order. The code still sorts them afterwards.

**Splitting.** There is one LLM call. If the passages span chapters, the prompt also asks for one
section per chapter, each starting with a line like `=== Chapter 10 ===`. The code splits at those
lines and removes them. With passages from one chapter, the prompt is the same as before.

- A section with no valid citation, or that only says "Not found", gets no part.
- A sentence that cites two chapters stays in its section, with both citations.
- Text without a citation before the first section is removed, with a warning in the log.
- If the format is not followed, the answer is one part with the full text, and `format_fallback` is
  true so the evaluation can count it. This is when there are no chapter lines, there is cited text
  before the first one, a chapter was not in the passages, or a section never cites its own chapter.

**Titles** come from a small table in `rag/chapters.py`, copied from the table of contents in
`106-24R1_cover_toc.pdf`. The built data has section titles only. Adding chapter titles there would
need a change to ingestion and a rebuild, for four texts that change only with a new edition. The
chapter PDFs differ slightly from the contents: Chapter 11's first page says "Packet Format Standard".

## Result
Real runs with gemini-3.5-flash-lite. The format was followed every time.

| Question | Scores | Parts |
| --- | --- | --- |
| Q11 | Ch 10 = 1.000, Ch 11 = 0.933 (close) | 10, 11, as expected |
| Q18 | Ch 11 = 0.939, Ch 10 = 0.492 (clear) | 11, 10 |
| Q4, answer only in Ch 4 | Ch 4 = 1.000, Ch 9 = 0.484 | 4, 9: **Chapter 9 is not needed** |

**Known limit: extra chapters.** Nine questions have an answer in one chapter but passages from
several. In one run of each, three got an extra part: Q2, Q4 and Q9. In Q9 the extra Chapter 9 even
comes first, because it is within *m* of Chapter 10 (0.904 and 1.000).

A stricter rule 8 ("only a chapter whose passages directly answer the question") was tried on eight
of the nine; the free-tier limit stopped the last one. It fixed Q4 and Q9 but added an extra part to
Q3, so two of eight instead of three. That is too small a difference to choose on.

**Known limit: identical parts.** Chapters 10 and 11 define absolute time in the same words, so Q18
gets two parts with the same text and different citations. Idea for later: merge parts with the same
text into one that keeps both citations.

**Known limit: Gemini free tier.** The comparison above made about 20 calls in 70 seconds before the
free-tier limit stopped it. T21/T22 will need many more calls, so plan for slower runs with pauses,
or a paid API within the monthly cap (NFR-6).

## Alternatives considered
- **Our code gives each sentence to a chapter by its citations:** always works, but sentences without
  a citation need a guess, sentences like "It also ..." lose their subject when moved, and section
  numbers and lists make sentences hard to split.
- **One LLM call per chapter:** clean sections, but more cost and time.

## Consequences
- An answer never has a heading that its citations don't support, but it can have a part the user did
  not need.
- **TODO (T21/T22):** with the 50-question set, count extra chapters and `format_fallback`, then tune
  rule 8 and *m*.
