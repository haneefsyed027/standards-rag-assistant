# 0010. How retrieval is scored: section matching, multi-section questions, results file

- **Date:** 2026-12-22
- **Status:** Accepted
- **Requirements:** FR-9, NFR-1

## Context
NFR-1 asks for the right section in the top 5 results for at least 85% of answerable questions.
To measure that, `uv run python -m rag.eval` has to decide:

- when a search result "is" the expected section, given that chunks carry the most specific
  heading above them (`4.3.2.1`), while a question may expect its parent (`4.3.2`);
- how appendices are matched: inside "Appendix 10-B" the headings are numbered `B.1`, `B.2`, and
  the same letters repeat in every chapter;
- how to score a question with several expected sections: Q11 needs both 10.5.1 and 11.2.7.2,
  while Q18 ("what is absolute time") is answered by either Appendix 10-A or Appendix 11-A;
- what to save, so a later change (hybrid search in T14) can be compared question by question.

## Decision
1. **A result matches** an expected section when its section is the same, or a subsection of it
   (`4.3.2.1` is inside `4.3.2`; `4.3.20` is not). A parent (`4.3` for `4.3.2`) does not count.
   In Chapter C a section `X.n...` is inside `Appendix C-X` (Chapter 10 `B.1` is inside
   `Appendix 10-B`). The result's chapter must be one of the question's chapters. The page is not
   checked: NFR-1 is about the section; pages are saved for citation scoring (T19).
2. **Several sections, decided by the question type**, so the CSV needs no new column:
   `multi_chapter` questions need every section, and their rank is where the last one appears;
   any other type needs one of them, and its rank is the best one. Q18 became a `lookup`.
3. **Metrics** for each method on its own: hit rate@5 and MRR over the top k = 20 (the lists that
   hybrid search will merge). A question not found in the top 20 counts 0 in MRR. Unanswerable
   questions are left out; they are scored on the answer (NFR-4).
4. **Results file:** `eval/results/retrieval-YYYY-MM-DD-HHMM.json`, committed. It holds the date,
   the settings read from the build itself (embedding model, chunk size and overlap, chunk count,
   build time, k), the totals per method, and per question each method's rank, each section's
   rank and its top 5 (chunk id, chapter, section, page label, score). Passage text is never
   saved, so files stay small; each result is one line, so a diff shows what moved.

## Alternatives considered
- **Exact section only:** would count `4.3.2.1` as a miss for a question about `4.3.2`, although
  it is the right text. Too strict.
- **Parent sections count too:** `4.3` would "find" every question about 4.3.x. Too loose.
- **A `match` column (all/any) in the CSV:** more flexible, but the type already says it, and one
  more column is one more thing to fill in wrongly.
- **Average of each section's 1/rank for multi-chapter MRR:** gives credit for half an answer;
  the answer needs both sections, so the rank is where both are present.
- **CSV results file:** cannot hold the settings and a top 5 per method cleanly.

## Consequences
Baseline, before hybrid search ([results](../../eval/results/retrieval-2026-12-22-2107.json)):

| Method | Hit@5 | MRR | Not in top 5 |
| --- | --- | --- | --- |
| Vector | 20/21 (95%) | 0.86 | Q11 (11.2.7.2 at rank 8) |
| Keyword | 19/21 (90%) | 0.81 | Q6 (rank 14), Q18 (rank 10) |

Both already meet NFR-1 on these 21 questions, but they fail on different questions, which
supports merging them (ADR 0001). Keyword search misses Q6 because the question writes "Super
commutation" while the standard writes "Supercommutation", and Q18 because "absolute time" is
in many chunks. 21 questions is a small set: one question is about 5 points of hit rate, so
the 50-question set (T21) is needed before tuning on these numbers.
