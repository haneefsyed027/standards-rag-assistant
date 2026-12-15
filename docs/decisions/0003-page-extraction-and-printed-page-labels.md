# 0003. Page extraction: printed page labels, header removal, symbol characters

- **Date:** 2026-12-13
- **Status:** Accepted. Updated by [0004](0004-manual-formula-fixes.md): the bracketed formulas in
  Chapter 11 are now fixed, and citations are worded in full. Heading detection is in
  [0005](0005-section-heading-detection.md); it uses position on the page, not font size.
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
- 42 characters in Chapters 4 and 11 are Unicode private-use code points from the SymbolMT font
  (PyMuPDF returns U+F000 plus the Symbol font code). By the Adobe Symbol encoding they are
  U+F061 α, U+F066 φ (as in "Biφ-L", bi-phase level), U+F070 π, U+F0BB ≈ (as in "k ≈ −0.7")
  and U+F02A ∗, plus U+F0E6 to U+F0F8, which are pieces of large brackets drawn around an
  equation (Chapter 11, PDF page 48). None of them is a bullet. `106-24R1_cover_toc.pdf` has no chapter header.

## Decision
- Each page is stored with its file name, chapter, PDF position (from 1) and printed page label.
  Citations use the printed label: `Ch 4 · 4.3.2 · p. 4-12`, and `"page": "4-12"` in the API.
- The chapter and label are read from the running header, which is then removed from the text.
  The header must match all three lines, so ordinary body text is never removed by mistake.
- The five confirmed SymbolMT characters are mapped to their real Unicode characters
  (`SYMBOL_MAP` in `ingest.py`): α U+03B1, φ U+03C6, π U+03C0, ≈ U+2248, ∗ U+2217. Mapping
  happens in `clean_text`, so stored page text contains the real characters.
- Every other private-use character, including the bracket pieces, is kept unchanged. The ingest
  summary reports the count and code points of unmapped characters per file for review. After
  mapping, only Chapter 11's 20 bracket pieces remain.
- Files with no chapter header (the cover and table of contents) are skipped: they hold no rules,
  and table-of-contents lines would compete with real sections in search.
- Font sizes are not kept yet; heading detection (FR-2, T06) adds them.

## Alternatives considered
- **Cite the PDF page position:** simple, but it doesn't match the number printed on the page,
  so readers would land on the wrong page in their copy.
- **Keep all private-use characters unchanged:** first chosen, then dropped after review,
  because a question that says "Biφ" or "≈" would not match them in keyword search.
- **Map the bracket pieces too (e.g. to ⎛ ⎜ ⎝):** these are drawing parts of one equation, not
  text, and mapping them would not make the equation readable. Left unmapped.
- **Map every SymbolMT code by the full Symbol encoding:** would also change characters never
  seen in this corpus and not checked in context. Only confirmed ones are listed.
- **Remove the header by deleting the first three lines of every page:** this would delete body
  text on any page laid out differently. Matching the pattern is safer.

## Consequences
- Citations match the page numbers engineers see in the standard.
- If a future edition changes the header wording, pages lose their label (it becomes `None`)
  and keep the header in their text. The ingest summary and tests make this easy to spot.
- φ, π, α, ≈ and ∗ are now searchable as real characters. A new edition or chapter with other
  SymbolMT characters shows them in the summary count; add them to `SYMBOL_MAP` after checking
  them in context.
- The one bracketed equation in Chapter 11 still reads poorly as text (a limit, see FR-14).
- No evaluation result yet, because retrieval does not exist yet.
