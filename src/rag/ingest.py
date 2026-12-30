"""Read the IRIG 106 chapter PDFs into pages (FR-1) and sections (FR-2).

Each page keeps its chapter, its position in the PDF and its printed page label
(e.g. "4-12"), which citations use (ADR 0003). The running header at the top of
every page is removed so it does not repeat in every chunk.

Section headings are found from their number, their position at the left margin and the
space above them, because most have the same font size as body text (ADR 0005).

Sections are then split into chunks by `rag.chunk` (ADR 0006).

Run `uv run python -m rag.ingest` to read every PDF in `data/raw/`, print a summary per file,
and save the chunks with their vectors and keywords in `data/index/` for search (FR-3, ADR 0007,
ADR 0008). Each run replaces the previous one.
"""

import re
import sys
import time
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pymupdf
from filelock import FileLock, Timeout

from rag.chunk import build_chunks
from rag.config import REBUILD_COMMAND, Settings, get_settings
from rag.index import IndexBuildError, ProgressCallback, build_index, check_search_data
from rag.llm.base import EmbeddingError
from rag.llm.embed import get_embedder
from rag.llm.tokens import TokenizerError, load_token_counter

DOWNLOAD_URL = "https://www.trmc.osd.mil/wiki/x/V6H9Ew"
LOCK_FILE = "build.lock"  # in data/index/; held while a build runs

# Line 1 of every chapter page, e.g.
# "Telemetry Standards, RCC Standard 106-24R1 Chapter 4, January 2025".
# Chapters differ slightly: "RCC" or "IRIG", and Chapter 11 has a comma before "Chapter".
HEADER_RE = re.compile(r"Telemetry Standards, (?:RCC|IRIG) Standard 106-\w+,? Chapter (\d+), .+")
# Line 2: the printed page label: "4-12", "4-iii" (front matter) or "A-3" (appendix).
LABEL_RE = re.compile(r"(?:\d+|[A-Z])-(?:\d+|[ivxlc]+)")
# Line 3: the release marking.
MARKING = "DISTRIBUTION A: APPROVED FOR PUBLIC RELEASE"

# SymbolMT glyphs that PyMuPDF returns as private-use code points (U+F000 + Symbol code),
# mapped to their real characters per the Adobe Symbol encoding. Only characters confirmed in
# the IRIG 106-24R1 PDFs are listed (ADR 0003); any other private-use character is kept.
SYMBOL_MAP = str.maketrans(
    {
        "\uf061": "\u03b1",  # alpha  α
        "\uf066": "\u03c6",  # phi    φ
        "\uf070": "\u03c0",  # pi     π
        "\uf0bb": "\u2248",  # approxequal ≈
        "\uf02a": "\u2217",  # asteriskmath ∗
    }
)

# Formulas that PyMuPDF returns as scattered pieces, one per line and out of order, mapped to
# readable text (ADR 0004). \uf0e6-\uf0e8 are the pieces of a tall "(", \uf0f6-\uf0f8 of a ")".
# Keys are the exact text after SYMBOL_MAP, so the asterisk is already \u2217. All three are in
# Chapter 11 (pages 11-40 and 11-41) and were checked against the printed page.
FORMULA_FIXES = {
    "X\n2\n1\nK\n\u2217\n\uf0f7\n\uf0f8\n\uf0f6\n\uf0e7\n\uf0e8\n\uf0e6": "(1/2^K) * X",
    "X\n\u2217\n\uf0f7\uf0f8\n\uf0f6\n\uf0e7\uf0e8\n\uf0e6\n2\n1": "(1/2) * X",
    "X\n\u2217\n\uf0f7\uf0f7\n\uf0f8\n\uf0f6\n\uf0e7\uf0e7\n\uf0e8\n\uf0e6\n4\n1": "(1/4) * X",
}

# Heading layout in points (1/72 inch), measured on the IRIG 106-24R1 PDFs (ADR 0005).
LEFT_MARGIN = 72.0  # x position where every section heading starts: a 1-inch margin
MARGIN_TOLERANCE = 2.0  # table cells start at 77, so they stay outside
MIN_HEADING_GAP = 18.0  # body lines are about 14 apart; the smallest gap above a heading is 19.8
TITLE_MIN_SIZE = 13.0  # chapter and appendix titles are 14 pt; everything else is 12 or less
SAME_LINE_TOLERANCE = 2.0  # pieces of text this close in height are on one printed line

# "4.3.2 Frame Structure", "A.1. Bit Rate ...", "E.3.a. Arithmetic Operators".
SECTION_RE = re.compile(r"((?:\d+|[A-Z])(?:\.\d+)+(?:\.[a-z])?)\.?\s+(\S.*)")
# "CHAPTER 4" or "APPENDIX 4-A", on a line of its own above the title.
TITLE_RE = re.compile(r"CHAPTER \d+|APPENDIX \d+-[A-Z]")


class IngestError(Exception):
    """Raised when the PDFs cannot be read. The message is plain language (NFR-10)."""


# Everything that can go wrong in a build and has a message the user can act on.
BUILD_ERRORS = (IngestError, TokenizerError, EmbeddingError, IndexBuildError)


@dataclass(frozen=True)
class Heading:
    number: str  # as printed, without a final dot: "4.3.2", "A.1", "Appendix 4-A", "Chapter 4"
    title: str
    start: int  # where the heading begins in Page.text


@dataclass(frozen=True)
class Row:
    """One printed line. PyMuPDF often returns a heading's number and title as two pieces."""

    pieces: tuple[str, ...]  # text exactly as in the page text, used to find the row there
    text: str  # pieces joined, without footnote marks
    x: float  # left edge
    y: float  # baseline, measured from the top of the page
    size: float  # largest font size


@dataclass(frozen=True)
class Page:
    source: str  # PDF file name, e.g. "chapter04_pcm.pdf"
    chapter: int | None  # None if the file has no chapter header (e.g. cover, contents)
    page_index: int  # position in the PDF, counting from 1
    page_label: str | None  # printed page, e.g. "4-12"; None if the page has no header
    text: str  # page text without the running header
    headings: tuple[Heading, ...] = ()  # section headings that start on this page, in order


@dataclass(frozen=True)
class SectionText:
    """The part of a section that is on one page, so a citation can name the right page."""

    page_index: int
    page_label: str | None
    text: str


@dataclass(frozen=True)
class Section:
    source: str
    chapter: int | None
    number: str | None  # None for text before the first heading: cite the page only
    title: str | None
    parts: tuple[SectionText, ...]  # one per page, in order; the first includes the heading


def parse_header(text: str) -> tuple[int, str] | None:
    """Return (chapter, page_label) from a page's running header, or None if it has none."""
    lines = [line.strip() for line in text.splitlines()]
    if len(lines) < 3:
        return None
    header, label, marking = lines[:3]
    match = HEADER_RE.fullmatch(header)
    if match is None or LABEL_RE.fullmatch(label) is None or marking != MARKING:
        return None
    return int(match.group(1)), label


def clean_text(text: str) -> str:
    """Remove the running header, trim trailing spaces, fix known symbols and formulas."""
    lines = text.splitlines()
    if parse_header(text) is not None:
        lines = lines[3:]
    text = "\n".join(line.rstrip() for line in lines).strip("\n")
    text = text.translate(SYMBOL_MAP)
    for garbled, fixed in FORMULA_FIXES.items():  # after SYMBOL_MAP: keys use the real asterisk
        text = text.replace(garbled, fixed)
    return text


def private_use_chars(text: str) -> Counter[str]:
    """Count private-use characters: symbol-font glyphs with no standard meaning.

    Run on cleaned text, this counts only characters that SYMBOL_MAP and FORMULA_FIXES
    did not handle, kept for review.
    """
    return Counter(ch for ch in text if unicodedata.category(ch) == "Co")


def page_rows(page: pymupdf.Page) -> list[Row]:
    """Return the printed lines of a page in text order, without the running header."""
    # Same flags as plain get_text(), so both return the same lines in the same order.
    blocks = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]
    lines = []
    for line in (line for block in blocks for line in block.get("lines", [])):
        spans = [span for span in line["spans"] if span["text"].strip()]
        if spans:
            lines.append((line["bbox"][0], spans[0]["origin"][1], spans, line["spans"]))
    if parse_header(page.get_text()) is not None:
        lines = lines[3:]

    rows: list[Row] = []
    for x, y, spans, all_spans in lines:
        piece = "".join(span["text"] for span in all_spans).strip()
        # A raised digit is a footnote mark ("Bi-phase" + raised 6), not part of a title.
        shown = "".join(
            span["text"]
            for span in all_spans
            if not (
                span["flags"] & pymupdf.TEXT_FONT_SUPERSCRIPT and span["text"].strip().isdigit()
            )
        )
        shown = " ".join(shown.split())
        size = max(span["size"] for span in spans)
        if rows and abs(rows[-1].y - y) < SAME_LINE_TOLERANCE:
            last = rows[-1]
            text = f"{last.text} {shown}".strip()
            rows[-1] = Row((*last.pieces, piece), text, last.x, last.y, max(last.size, size))
        else:
            rows.append(Row((piece,), shown, x, y, size))
    return rows


def number_key(number: str) -> tuple[tuple[int, int], ...]:
    """Sort key for section numbers, so 10.9 < 10.10 and E.3 < E.3.a < E.4."""
    return tuple((0, int(p)) if p.isdigit() else (1, ord(p)) for p in number.split("."))


def is_section_heading(row: Row, rows: list[Row], number: str, chapter: int, after: str) -> bool:
    """Apply the position and numbering rules of ADR 0005 to a row that starts with a number.

    `after` is the previous heading's number, or "" if there is none yet.
    """
    # The first part must be this chapter's number or, inside an appendix, its letter.
    in_title = after.startswith(("Chapter ", "Appendix "))
    if after.startswith("Appendix "):
        root = after[-1]
    elif after and not in_title:
        root = after.split(".")[0]
    else:
        root = str(chapter)
    if number.split(".")[0] != root:
        return False
    if after and not in_title and number_key(number) <= number_key(after):
        return False
    if abs(row.x - LEFT_MARGIN) > MARGIN_TOLERANCE:
        return False
    above = [other.y for other in rows if other.y < row.y - SAME_LINE_TOLERANCE]
    return not above or row.y - max(above) > MIN_HEADING_GAP  # no row above: top of the page


def find_headings(rows: list[Row], text: str, chapter: int, after: str = "") -> list[Heading]:
    """Return the headings on one page. `after` is the last heading number on earlier pages."""
    headings: list[Heading] = []
    position = 0
    for i, row in enumerate(rows):
        matched = [row]
        if TITLE_RE.fullmatch(row.text) and row.size > TITLE_MIN_SIZE:
            kind, name = row.text.split()
            number = f"{kind.capitalize()} {name}"  # "APPENDIX 4-A" -> "Appendix 4-A"
            for title_row in rows[i + 1 :]:  # the title is on the next line or lines
                if title_row.size <= TITLE_MIN_SIZE:
                    break
                matched.append(title_row)
            title = " ".join(r.text for r in matched[1:])
        else:
            match = SECTION_RE.fullmatch(row.text)
            if match is None or not is_section_heading(row, rows, match[1], chapter, after):
                continue
            number, title = match.groups()

        # Find the heading's own lines in the page text, after the previous heading.
        pieces = (re.escape(piece.translate(SYMBOL_MAP)) for piece in row.pieces)
        pattern = re.compile(r"^[ \t]*" + r"\s*\n\s*".join(pieces) + r"[ \t]*$", re.MULTILINE)
        found = pattern.search(text, position)
        if found is None:
            continue  # a skipped number shows up as missing in the ingest summary
        headings.append(Heading(number, title.translate(SYMBOL_MAP).rstrip(" ."), found.start()))
        position = found.end()
        after = number
    return headings


def is_front_matter(page: Page) -> bool:
    """True for pages with a roman-numeral label (e.g. "4-iii"): contents lists and acronyms."""
    return page.page_label is not None and not page.page_label.split("-")[1].isdigit()


def build_sections(pages: list[Page]) -> list[Section]:
    """Split page text at the headings. A section runs until the next one, across pages.

    Front matter is left out: its contents lines would compete with the real sections in search.
    """
    sections: list[Section] = []
    for page in pages:
        if is_front_matter(page):
            continue
        starts = [heading.start for heading in page.headings]
        # Text above the first heading continues the section from the page before.
        carried = page.text[: starts[0] if starts else None].strip()
        if carried:
            part = SectionText(page.page_index, page.page_label, carried)
            if sections and sections[-1].source == page.source:
                sections[-1] = replace(sections[-1], parts=(*sections[-1].parts, part))
            else:
                sections.append(Section(page.source, page.chapter, None, None, (part,)))
        for heading, end in zip(page.headings, [*starts[1:], None]):
            text = page.text[heading.start : end].strip()
            part = SectionText(page.page_index, page.page_label, text)
            sections.append(
                Section(page.source, page.chapter, heading.number, heading.title, (part,))
            )
    return sections


def missing_numbers(numbers: list[str]) -> list[str]:
    """Return section numbers that should exist but were not found.

    4.3.3 implies 4.3.2 (the one before it) and 4.3 (its parent). A section missing from the
    end of its group cannot be noticed this way.
    """
    found = set(numbers)
    missing: list[str] = []
    for number in numbers:
        if "." not in number:
            continue  # "Chapter 4" and "Appendix 4-A" are titles, not numbered sections
        parent, last = number.rsplit(".", 1)
        expected = [parent] if "." in parent else []
        if last.isdigit() and int(last) > 1:
            expected.append(f"{parent}.{int(last) - 1}")
        elif last.isalpha() and last != "a":
            expected.append(f"{parent}.{chr(ord(last) - 1)}")
        missing += [n for n in expected if n not in found and n not in missing]
    return missing


def extract_pages(pdf_path: Path) -> list[Page]:
    """Read one PDF and return one Page per page, in order, with its section headings."""
    try:
        doc = pymupdf.open(pdf_path)
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise IngestError(
            f"Could not read {pdf_path.name}. The file may be damaged or incomplete. "
            f"Download it again from {DOWNLOAD_URL}, replace the file, then run {REBUILD_COMMAND}."
        ) from exc

    with doc:
        raw = [page.get_text() for page in doc]
        rows = [page_rows(page) for page in doc]

    headers = [parse_header(text) for text in raw]
    # The file's chapter comes from its first page with a header; pages without one inherit it.
    file_chapter = next((h[0] for h in headers if h is not None), None)
    pages: list[Page] = []
    last_number = ""
    for index, (text, header) in enumerate(zip(raw, headers), start=1):
        page = Page(
            source=pdf_path.name,
            chapter=header[0] if header else file_chapter,
            page_index=index,
            page_label=header[1] if header else None,
            text=clean_text(text),
        )
        if page.chapter is not None and not is_front_matter(page):
            headings = find_headings(rows[index - 1], page.text, page.chapter, last_number)
            if headings:
                last_number = headings[-1].number
                page = replace(page, headings=tuple(headings))
        pages.append(page)
    return pages


def find_pdfs(raw_dir: Path) -> list[Path]:
    """Return the PDF files in `raw_dir`, sorted by name. Raise IngestError if there are none."""
    pdfs = sorted(raw_dir.glob("*.pdf")) if raw_dir.is_dir() else []
    if not pdfs:
        raise IngestError(
            f"No IRIG 106 PDF files were found in {raw_dir}. Download the chapter PDFs from "
            f"{DOWNLOAD_URL}, save them in {raw_dir}, then run {REBUILD_COMMAND}."
        )
    return pdfs


def load_pages(raw_dir: Path) -> list[Page]:
    """Read every chapter PDF in `raw_dir`. Files with no chapter header are skipped."""
    pages: list[Page] = []
    for pdf in find_pdfs(raw_dir):
        file_pages = extract_pages(pdf)
        if file_pages and file_pages[0].chapter is not None:
            pages.extend(file_pages)
    return pages


def counted(count: int, singular: str, plural: str) -> str:
    """Return e.g. "1 page" or "2 pages"."""
    return f"{count} {singular if count == 1 else plural}"


def summarize(source: str, pages: list[Page], chunk_count: int) -> str:
    """One summary line for a file, with anything that needs review.

    That is private-use characters and section numbers that seem to be missing.
    """
    if not pages or pages[0].chapter is None:
        return f"{source}: skipped (no chapter header, e.g. cover or table of contents)"
    symbols: Counter[str] = Counter()
    for page in pages:
        symbols += private_use_chars(page.text)
    numbers = [heading.number for page in pages for heading in page.headings]
    # Chapter and appendix titles are headings too, but not numbered sections.
    appendices = sum(number.startswith("Appendix ") for number in numbers)
    sections = sum(not number.startswith(("Chapter ", "Appendix ")) for number in numbers)
    line = f"{source}: Chapter {pages[0].chapter}, {counted(len(pages), 'page', 'pages')}, "
    line += f"{counted(sections, 'section', 'sections')}, "
    line += f"{counted(appendices, 'appendix', 'appendices')}, "
    line += f"{counted(chunk_count, 'passage', 'passages')}, "
    line += f"{sum(symbols.values())} private-use symbols"
    if symbols:
        codes = ", ".join(f"U+{ord(ch):04X} x{n}" for ch, n in sorted(symbols.items()))
        line += f" ({codes})"
    if missing := missing_numbers(numbers):
        line += f"; check the PDF for sections not found: {', '.join(missing)}"
    return line


def build_from_pdfs(
    settings: Settings,
    report: Callable[[str], None],
    on_progress: ProgressCallback,
    only_if_needed: bool = False,
) -> None:
    """Read the PDFs and save them for search. Raises one of BUILD_ERRORS if that fails.

    Both the rebuild command and the app's startup use this. Only one build runs at a time, also
    across programs. If another is running, the command stops with a message. The app passes
    `only_if_needed`: it waits instead, then builds only if the search data is still not ready.
    """
    pdfs = find_pdfs(settings.raw_dir)
    # The operating system frees this lock if the program is closed, so it cannot get stuck.
    lock = FileLock(settings.index_dir / LOCK_FILE)
    try:
        settings.index_dir.mkdir(parents=True, exist_ok=True)
        lock.acquire(timeout=-1 if only_if_needed else 0)  # -1 waits as long as needed
    except Timeout as exc:
        raise IngestError(
            "The standard is already being prepared. Wait for it to finish, then try again."
        ) from exc
    except OSError as exc:
        raise IngestError(
            "Could not write to the data folder. Check that you are allowed to change it and "
            f"that there is free disk space, then run {REBUILD_COMMAND}."
        ) from exc
    try:
        if only_if_needed and check_search_data(settings.index_dir, settings.embedding_model):
            return  # the build we waited for did the work
        files = {pdf.name: extract_pages(pdf) for pdf in pdfs}
        pages = [page for file_pages in files.values() for page in file_pages]
        count_tokens = load_token_counter(settings.embedding_model)
        chunks = build_chunks(build_sections(pages), count_tokens)
        chunk_counts = Counter(chunk.source for chunk in chunks)
        for source, file_pages in files.items():
            report(summarize(source, file_pages, chunk_counts[source]))

        report(f"Preparing {len(chunks)} passages for search. This takes a few minutes.")
        start = time.perf_counter()
        embedder = get_embedder(settings.embedding_model, settings.embedding_cache_dir)
        saved = build_index(chunks, embedder, settings.index_dir, on_progress)
        seconds = round(time.perf_counter() - start)
        report(f"Ready to search: {saved} passages saved in {settings.index_dir} ({seconds} s).")
    finally:
        lock.release()


def main() -> int:
    try:
        build_from_pdfs(get_settings(), print_line, print_progress)
    except BUILD_ERRORS as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


def print_line(line: str) -> None:
    """Print a line at once, so it shows before the slow step that follows."""
    print(line, flush=True)


def print_progress(done: int, total: int) -> None:
    """Show how far the slow step has got, e.g. "  300 of 789 passages"."""
    print_line(f"  {done} of {total} passages")


if __name__ == "__main__":
    sys.exit(main())
