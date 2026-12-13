# 0003. Page extraction: printed page labels, header removal, symbol characters

- **Date:** 2026-12-13
- **Status:** Accepted
- **Requirements:** FR-1, FR-5, UI-3, NFR-10

## Context
A check of the IRIG 106-24R1 PDFs in `data/raw/` on 2026-12-13 found three things.

- The PDFs have no built-in page labels. The page number readers see is printed in the running
  header, e.g. `4-2` (body), `4-iii` (front matter) or `A-3` (appendix). It differs from the PDF
  page position: in Chapter 4, PDF page 6 is printed as `4-2`. The design showed citations as
  `p. 12`, which matches neither in a way a reader can use.
- Every page of Chapters 4, 9, 10 and 11 (464 pages) starts with the same three lines: a title
  line naming the chapter, the page label, and `DISTRIBUTION A: APPROVED FOR PUBLIC RELEASE`.
  The title line differs slightly between chapters (`RCC` or `IRIG`; Chapter 11 has a comma before
  "Chapter"). Left in, these lines would repeat in every chunk and add noise to search.
- 42 characters in Chapters 4 and 11 are Unicode private-use code points from the SymbolMT font,
  e.g. U+F066 (φ), U+F070 (π), U+F0BB (≈) and U+F0E6 to U+F0F8 (pieces of large brackets in
  equations). None of them is a bullet. `106-24R1_cover_toc.pdf` has no chapter header.

## Decision
- Each page is stored with its file name, chapter, PDF position (from 1) and printed page label.
  Citations use the printed label: `Ch 4 · 4.3.2 · p. 4-12`, and `"page": "4-12"` in the API.
- The chapter and label are read from the running header, which is then removed from the text.
  The header must match all three lines, so ordinary body text is never removed by mistake.
- Private-use characters are kept unchanged. A character would only be replaced if it were
  confirmed to be a bullet, and none is. The ingest summary reports their count and code points
  per file so they can be reviewed.
- Files with no chapter header (the cover and table of contents) are skipped: they hold no rules,
  and table-of-contents lines would compete with real sections in search.
- Font sizes are not kept yet; heading detection (FR-2, T06) adds them.

## Alternatives considered
- **Cite the PDF page position:** simple, but it doesn't match the number printed on the page,
  so readers would land on the wrong page in their copy.
- **Map private-use characters to their likely meaning (φ, π, ≈):** probably right, but not
  confirmed, and the bracket pieces have no useful text meaning. Revisit after review.
- **Remove the header by deleting the first three lines of every page:** this would delete body
  text on any page laid out differently. Matching the pattern is safer.

## Consequences
- Citations match the page numbers engineers see in the standard.
- If a future edition changes the header wording, pages lose their label (it becomes `None`)
  and keep the header in their text. The ingest summary and tests make this easy to spot.
- Symbols such as φ and π stay as private-use characters, so a question that uses "φ" will not
  match them in keyword search. They appear in only 42 places; decide after review.
- No evaluation result yet, because retrieval does not exist yet.
