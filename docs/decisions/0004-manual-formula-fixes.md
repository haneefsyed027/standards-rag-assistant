# 0004. Manual fixes for garbled formulas

- **Date:** 2026-12-15
- **Status:** Accepted
- **Requirements:** FR-1, FR-5, UI-3

## Context
Chapter 11 defines the sampling factors for analog data packets with three formulas: one on page
11-40 (PDF page 48) and two on page 11-41 (PDF page 49). Each has a fraction inside tall brackets.
PyMuPDF returns their parts one per line and out of order. For example, (1/2) * X comes out as
`X`, `∗`, six bracket pieces, `2`, `1`, so neither a reader nor a search can recognise "1/2".

The bracket pieces are the private-use characters U+F0E6 to U+F0E8 and U+F0F6 to U+F0F8. These
three formulas contain 20 of them, which is every private-use character left in Chapters 4, 9, 10
and 11 after ADR 0003.

## Decision
A small table, `FORMULA_FIXES` in `ingest.py`, maps the exact garbled text of each formula to
readable text: `(1/2^K) * X`, `(1/2) * X` and `(1/4) * X`. `clean_text` applies it after
`SYMBOL_MAP`. Each entry was checked against the printed page.

The multiplication sign is a plain `*`, as in the standard's own "1*X" on page 11-40.

Citation wording also changes from the short form in ADR 0003 to the full form,
`Chapter 4 · Section 4.3.2 · Page 4-12`, so a new reader needs no abbreviations explained. The
printed page label and the API fields stay the same.

## Alternatives considered
- **Leave the formulas as they are (ADR 0003):** the rule that defines sampling factors would stay
  unreadable, and answers about it could be wrong.
- **Map the bracket pieces to Unicode brackets:** the parts would still be out of order.
- **Rebuild formulas from the position of each character on the page:** would work for new
  formulas too, but is far more code and risk than three known cases need.
- **Match with a flexible pattern:** could change text nobody has checked. Exact text cannot.

## Consequences
- The three formulas are readable, and the ingest summary reports 0 private-use symbols for every
  chapter. Any other count now means something new to check.
- The table fits this edition and the way PyMuPDF orders its text. If either changes, the formula is
  left garbled, not altered wrongly, and the symbol count rises above 0.
- Garbled formulas without private-use characters would not show up in that count.
- No evaluation result yet, because retrieval does not exist yet.
