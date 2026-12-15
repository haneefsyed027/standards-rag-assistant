"""Read the IRIG 106 chapter PDFs into one record per page (FR-1).

Each page keeps its chapter, its position in the PDF and its printed page label
(e.g. "4-12"), which citations use (ADR 0003). The running header at the top of
every page is removed so it does not repeat in every chunk.

Run `uv run python -m rag.ingest` to read every PDF in `data/raw/` and print a
summary per file. Section detection (FR-2) and the search index (FR-3) come later.
"""

import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from rag.config import get_settings

DOWNLOAD_URL = "https://www.trmc.osd.mil/wiki/x/V6H9Ew"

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


class IngestError(Exception):
    """Raised when the PDFs cannot be read. The message is plain language (NFR-10)."""


@dataclass(frozen=True)
class Page:
    source: str  # PDF file name, e.g. "chapter04_pcm.pdf"
    chapter: int | None  # None if the file has no chapter header (e.g. cover, contents)
    page_index: int  # position in the PDF, counting from 1
    page_label: str | None  # printed page, e.g. "4-12"; None if the page has no header
    text: str  # page text without the running header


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


def extract_pages(pdf_path: Path) -> list[Page]:
    """Read one PDF and return one Page per page, in order."""
    try:
        doc = pymupdf.open(pdf_path)
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise IngestError(
            f"Could not read {pdf_path.name}. The file may be damaged or incomplete. "
            f"Download it again from {DOWNLOAD_URL}, replace the file, and run this command again."
        ) from exc

    with doc:
        raw = [page.get_text() for page in doc]

    headers = [parse_header(text) for text in raw]
    # The file's chapter comes from its first page with a header; pages without one inherit it.
    file_chapter = next((h[0] for h in headers if h is not None), None)
    return [
        Page(
            source=pdf_path.name,
            chapter=header[0] if header else file_chapter,
            page_index=index,
            page_label=header[1] if header else None,
            text=clean_text(text),
        )
        for index, (text, header) in enumerate(zip(raw, headers), start=1)
    ]


def find_pdfs(raw_dir: Path) -> list[Path]:
    """Return the PDF files in `raw_dir`, sorted by name. Raise IngestError if there are none."""
    pdfs = sorted(raw_dir.glob("*.pdf")) if raw_dir.is_dir() else []
    if not pdfs:
        raise IngestError(
            f"No IRIG 106 PDF files were found in {raw_dir}. Download the chapter PDFs from "
            f"{DOWNLOAD_URL}, save them in {raw_dir}, and run this command again."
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


def summarize(source: str, pages: list[Page]) -> str:
    """One summary line for a file, including its private-use characters for review."""
    if not pages or pages[0].chapter is None:
        return f"{source}: skipped (no chapter header, e.g. cover or table of contents)"
    symbols: Counter[str] = Counter()
    for page in pages:
        symbols += private_use_chars(page.text)
    count = len(pages)
    line = f"{source}: Chapter {pages[0].chapter}, {count} page{'s' if count != 1 else ''}, "
    line += f"{sum(symbols.values())} private-use symbols"
    if symbols:
        codes = ", ".join(f"U+{ord(ch):04X} x{n}" for ch, n in sorted(symbols.items()))
        line += f" ({codes})"
    return line


def main() -> int:
    raw_dir = get_settings().raw_dir
    try:
        for pdf in find_pdfs(raw_dir):
            print(summarize(pdf.name, extract_pages(pdf)))
    except IngestError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
