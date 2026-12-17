# 0005. Find section headings by number and position, not font size

- **Date:** 2026-12-15
- **Status:** Accepted
- **Requirements:** FR-2, FR-5, NFR-3

## Context
The design planned to find headings from font size plus the numbering pattern. A check of
Chapters 4, 9, 10 and 11 showed that font size does not separate them. Section headings are 12 pt,
the same as body text, and their style changes with depth:

| Level | Example | Style |
| --- | --- | --- |
| Chapter or appendix title | `APPENDIX 4-A` | 14 pt bold |
| 2 numbers | `4.3 Fixed Formats` | 12 pt bold |
| 3 numbers | `4.3.2 Frame Structure` | 12 pt, underlined |
| 4 numbers | `10.3.7.1 File Table Entry Conditions` | 12 pt, plain |
| 5 numbers | `10.3.9.1.1 Ethernet Packet Payload Byte Order` | 12 pt italic |

The number alone is not enough either. The same pattern appears in wrapped sentences
(`10.9 where applicable.`), table cells (`10.3 External Power Port` in Table 10-1) and values
(`70.0 MHz`).

## Decision
A printed line is a section heading when all of these are true:

1. It starts with a section number whose first part is this chapter's number or, inside an
   appendix, the appendix letter: `4.3.2`, `A.1.`, `E.3.a.`
2. A title follows the number.
3. It starts at the left margin.
4. The gap above it is larger than between body lines, or it is the first line on the page.
5. Its number comes after the previous heading's number.

Chapter and appendix titles are found by their words (`CHAPTER 4`, `APPENDIX 4-A`) and 14 pt size.

**The two layout numbers** are named constants in `ingest.py`. Both are in points (1/72 inch):

- `LEFT_MARGIN = 72`. The pages have a 1-inch left margin, which is 72 points, and every section
  heading starts there. `MARGIN_TOLERANCE = 2` allows for rounding. It is small on purpose: the
  nearest lookalikes, table cells, start at 77.
- `MIN_HEADING_GAP = 18`. This is the distance between the baselines of a line and the line above
  it. Body lines are about 14 apart, and the smallest gap above a real heading is 19.8, so 18 sits
  between the two.

**Sections.** A section runs until the next heading, across pages. Its text is kept separately for
each page, so a citation can name the page the words are on. Section 9.5.4 covers 64 pages.

- Appendix sections are cited by their printed number: `Chapter 4 · Section A.1 · Page A-1`.
  Text directly under an appendix title is cited as `Chapter 4 · Appendix 4-B · Page B-1`.
- Front matter (contents, lists of figures and tables, acronyms) is left out, because its lines
  would compete with the real sections in search.
- Headings without a section number stay inside their parent section, e.g. the italic "Function
  style" in Appendix 9-E. So does `1.0 XML Version of Example` in section C.2 of Appendix 9-C.

## Results
Checked on 2026-12-15 against each chapter's own contents pages:

| Chapter | Headings found | Listed in contents | Listed but not found |
| --- | --- | --- | --- |
| 4 | 27 | 27 | 0 |
| 9 | 99 | 83 | 0 |
| 10 | 122 | 69 | 0 |
| 11 | 70 | 22 | 0 |

The counts include the appendix titles (2, 6, 3 and 2). Since ADR 0006 the ingest summary shows those
separately, e.g. `25 sections, 2 appendices` for Chapter 4.

All 201 listed headings also match on title and printed page. The contents pages leave out many
deeper sections, so the numbering was checked too: no number is skipped. `tests/test_sections.py`
repeats these checks when the PDFs are in `data/raw`, and skips them when they are not.

## Alternatives considered
- **Font size plus number (the original design):** would accept every lookalike above.
- **Font style (bold, underline, italic):** plain level-4 headings look exactly like body text.
- **Require the title to start with a capital letter:** missed `10.9.3.3 iSCSI Data Access Method`.
- **Use the contents pages as the list of headings:** they leave out 117 of the 318 sections.
- **PDF bookmarks:** none of the four chapter PDFs has any.

## Consequences
- Every chunk can be tagged with its chapter, section number, title and page (FR-2).
- The rules fit this edition's layout. If the margin or line spacing changes, headings will be
  missed. The ingest summary lists numbers that seem to be missing, but it cannot notice a section
  missing from the end of its group, so also compare the sections plus appendices per chapter with the table.
- A wrapped sentence at the top of a page has no gap to check. Only rules 1, 2, 3 and 5 protect
  against it. This does not happen in the current PDFs.
- Text before the first heading in a file has no section number and is cited by page only.
- Acronym lists are not searchable. Review this with the week 2 evaluation questions.
- No evaluation result yet, because retrieval does not exist yet.
