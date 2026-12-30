"""Tests for section headings and sections in rag.ingest (FR-2, ADR 0005).

PDFs are tiny synthetic files, except for the last test. It checks the real IRIG 106 PDFs
against their own contents pages, and is skipped when they are not in data/raw.
"""

import re
from pathlib import Path

import pymupdf
import pytest

from rag.ingest import (
    LEFT_MARGIN,
    MIN_HEADING_GAP,
    Page,
    build_sections,
    extract_pages,
    is_front_matter,
    missing_numbers,
    number_key,
    summarize,
)

BODY_GAP = 14  # distance between body lines in the real PDFs
HEADING_GAP = 26

# One printed line: (gap above it, text, then optional x and font size).
Line = tuple


def line(text: str, gap: float = BODY_GAP, x: float = LEFT_MARGIN, size: float = 12) -> Line:
    return gap, text, x, size


def heading(text: str, **kwargs) -> Line:
    return line(text, **{"gap": HEADING_GAP, **kwargs})


def make_pdf(path: Path, pages: list[tuple[str, list[Line]]], chapter: int = 4) -> Path:
    """Write a PDF from (page label, lines). "|" in a line splits it into two pieces of text."""
    doc = pymupdf.open()
    for label, lines in pages:
        page = doc.new_page()
        page.insert_text(
            (72, 40), f"Telemetry Standards, RCC Standard 106-24R1 Chapter {chapter}, January 2025"
        )
        page.insert_text((300, 750), label)  # printed at the bottom, as in the real PDFs
        page.insert_text((180, 765), "DISTRIBUTION A: APPROVED FOR PUBLIC RELEASE")
        y = 60.0
        for gap, text, x, size in lines:
            y += gap
            for i, piece in enumerate(text.split("|")):
                page.insert_text((x + 60 * i, y), piece, fontsize=size)
    doc.save(path)
    doc.close()
    return path


def headings(tmp_path: Path, *lines: Line, chapter: int = 4) -> list[tuple[str, str]]:
    """Headings found on a single page with these lines."""
    pdf = make_pdf(tmp_path / "ch.pdf", [(f"{chapter}-1", list(lines))], chapter)
    return [(h.number, h.title) for h in extract_pages(pdf)[0].headings]


# find_headings: what is a heading


def test_finds_headings_of_every_depth(tmp_path):
    assert headings(
        tmp_path,
        heading("10.3 Operational Requirements"),
        line("Body text."),
        heading("10.3.1 Data Download"),
        heading("10.3.1.1 File Table Entry Conditions"),
        heading("10.3.1.1.1 Ethernet Packet Payload Byte Order"),
        chapter=10,
    ) == [
        ("10.3", "Operational Requirements"),
        ("10.3.1", "Data Download"),
        ("10.3.1.1", "File Table Entry Conditions"),
        ("10.3.1.1.1", "Ethernet Packet Payload Byte Order"),
    ]


def test_joins_number_and_title_returned_as_two_pieces(tmp_path):
    assert headings(tmp_path, heading("4.1|General")) == [("4.1", "General")]


def test_title_may_start_with_a_lowercase_letter(tmp_path):
    assert headings(tmp_path, heading("4.1 iSCSI Access")) == [("4.1", "iSCSI Access")]


def test_final_dot_is_not_part_of_the_title(tmp_path):
    assert headings(tmp_path, heading("4.1 Data Packets, Format 0.")) == [
        ("4.1", "Data Packets, Format 0")
    ]


def test_raised_footnote_number_is_not_part_of_the_title(tmp_path):
    doc = pymupdf.open(make_pdf(tmp_path / "plain.pdf", [("4-1", [line("Body")])]))
    html = "<p style='margin:0;font-size:12px'>4.1 Bi-phase<sup>6</sup></p>"
    doc[0].insert_htmlbox(pymupdf.Rect(72, 120, 400, 160), html)
    doc.save(tmp_path / "footnote.pdf")
    found = extract_pages(tmp_path / "footnote.pdf")[0].headings
    assert [(h.number, h.title) for h in found] == [("4.1", "Bi-phase")]


def test_first_line_of_a_page_needs_no_gap(tmp_path):
    assert headings(tmp_path, line("4.1 General", gap=0), line("Body")) == [("4.1", "General")]


@pytest.mark.parametrize(
    "lookalike",
    [
        line("4.2 where applicable."),  # a wrapped sentence: normal line gap
        heading("4.2 External Power Port", x=77),  # a table cell
        heading("4.2 or later is required", x=108),  # an indented list item
        heading("4.2"),  # no title
        heading("70.0 MHz is the center frequency"),  # not this chapter's number
        heading("A.1. Data Entry System"),  # an appendix number outside an appendix
        heading("H.264 video"),
    ],
)
def test_lookalikes_are_not_headings(tmp_path, lookalike):
    found = headings(tmp_path, heading("4.1 General"), line("See Section"), lookalike)
    assert found == [("4.1", "General")]


@pytest.mark.parametrize(("extra", "count"), [(-1, 1), (1, 2)])
def test_gap_above_must_exceed_the_minimum(tmp_path, extra, count):
    found = headings(
        tmp_path, heading("4.1 General"), line("4.2 Scope", gap=MIN_HEADING_GAP + extra)
    )
    assert len(found) == count


def test_number_must_come_after_the_previous_heading(tmp_path):
    pdf = make_pdf(
        tmp_path / "ch.pdf",
        [
            ("4-1", [heading("4.2 Scope"), heading("4.1 Earlier")]),
            ("4-2", [heading("4.2 Repeated"), heading("4.3 Frames")]),
        ],
    )
    found = [h.number for page in extract_pages(pdf) for h in page.headings]
    assert found == ["4.2", "4.3"]


# Titles and appendices


def test_chapter_and_appendix_titles_and_their_sections(tmp_path):
    pdf = make_pdf(
        tmp_path / "ch.pdf",
        [
            ("4-1", [line("CHAPTER 4", size=14), line("PCM Standards", 28, size=14)]),
            ("4-2", [heading("4.1 General")]),
            (
                "A-1",
                [
                    line("APPENDIX 4-A", size=14),
                    line("Additional Information", 28, size=14),
                    line("and Recommendations", 16, size=14),
                    line("Introduction to the appendix."),
                    heading("A.1.|Bit Rate"),
                    heading("A.1.a. Example"),
                    heading("4.2 Not in an appendix"),
                ],
            ),
            ("B-1", [line("APPENDIX 4-B", size=14), line("Citations", 28, size=14)]),
            ("B-2", [heading("A.2. Wrong appendix"), heading("B.1. Approach")]),
        ],
    )
    found = [(h.number, h.title) for page in extract_pages(pdf) for h in page.headings]
    assert found == [
        ("Chapter 4", "PCM Standards"),
        ("4.1", "General"),
        ("Appendix 4-A", "Additional Information and Recommendations"),
        ("A.1", "Bit Rate"),
        ("A.1.a", "Example"),
        ("Appendix 4-B", "Citations"),
        ("B.1", "Approach"),
    ]


def test_appendix_name_in_body_size_is_not_a_title(tmp_path):
    assert headings(tmp_path, heading("APPENDIX 4-A"), line("Body")) == []


# number_key and missing_numbers


def test_number_key_orders_numbers_and_letters():
    shuffled = ["10.10.1", "10.9", "10.10", "10.9.2"]
    assert sorted(shuffled, key=number_key) == ["10.9", "10.9.2", "10.10", "10.10.1"]
    assert number_key("E.3") < number_key("E.3.a") < number_key("E.3.b") < number_key("E.4")


@pytest.mark.parametrize(
    ("numbers", "missing"),
    [
        (["Chapter 4", "4.1", "4.2", "4.2.1", "Appendix 4-A", "A.1", "A.1.a", "A.1.b"], []),
        (["4.1", "4.3"], ["4.2"]),
        (["4.1", "4.2.1"], ["4.2"]),  # parent
        (["4.2", "4.2.2", "4.2.3"], ["4.1", "4.2.1"]),
        (["E.1", "E.1.a", "E.1.c"], ["E.1.b"]),
        ([], []),
    ],
)
def test_missing_numbers(numbers, missing):
    assert missing_numbers(numbers) == missing


# build_sections


def test_section_text_is_kept_per_page(tmp_path):
    pdf = make_pdf(
        tmp_path / "ch.pdf",
        [
            ("4-1", [heading("4.1|General"), line("First."), heading("4.2 Scope"), line("Two.")]),
            ("4-2", [line("Still two.")]),
            ("4-3", [line("End of two."), heading("4.3 Frames"), line("Three.")]),
        ],
    )
    sections = build_sections(extract_pages(pdf))

    assert [(s.chapter, s.number, s.title) for s in sections] == [
        (4, "4.1", "General"),
        (4, "4.2", "Scope"),
        (4, "4.3", "Frames"),
    ]
    assert [(p.page_label, p.page_index, p.text) for p in sections[1].parts] == [
        ("4-1", 1, "4.2 Scope\nTwo."),
        ("4-2", 2, "Still two."),
        ("4-3", 3, "End of two."),
    ]
    assert [p.text for p in sections[0].parts] == ["4.1\nGeneral\nFirst."]


def test_front_matter_is_left_out(tmp_path):
    pdf = make_pdf(
        tmp_path / "ch.pdf",
        [("4-i", [heading("4.1 General ....... 4-1")]), ("4-1", [heading("4.1 General")])],
    )
    sections = build_sections(extract_pages(pdf))
    assert [(s.number, s.parts[0].page_label) for s in sections] == [("4.1", "4-1")]


def test_text_without_headings_is_kept_without_a_number():
    sections = build_sections(
        [Page("ch4.pdf", 4, 1, "4-1", "Body"), Page("ch4.pdf", 4, 2, None, "")]
    )
    assert [(s.number, s.title, s.parts[0].text) for s in sections] == [(None, None, "Body")]


def test_sections_do_not_run_into_the_next_file(tmp_path):
    first = make_pdf(tmp_path / "ch04.pdf", [("4-1", [heading("4.1 General")])])
    second = make_pdf(tmp_path / "ch10.pdf", [("10-1", [line("Intro")])], chapter=10)
    sections = build_sections(extract_pages(first) + extract_pages(second))
    assert [(s.source, s.number) for s in sections] == [("ch04.pdf", "4.1"), ("ch10.pdf", None)]


# summarize


def test_summary_counts_sections_and_names_missing_ones(tmp_path):
    pdf = make_pdf(
        tmp_path / "ch.pdf",
        [
            ("4-1", [line("CHAPTER 4", size=14), line("PCM Standards", 28, size=14)]),
            ("4-2", [heading("4.1 General"), heading("4.3 Frames")]),
            ("A-1", [line("APPENDIX 4-A", size=14), line("Notes", 28, size=14)]),
        ],
    )
    assert summarize("ch.pdf", extract_pages(pdf), 5) == (
        "ch.pdf: Chapter 4, 3 pages, 2 sections, 1 appendix, 5 passages, 0 private-use symbols; "
        "check the PDF for sections not found: 4.2"
    )


# Real PDFs: every entry in a chapter's contents pages must be found, on the page it lists.

RAW_DIR = Path(__file__).parents[1] / "data" / "raw"
CONTENTS_RE = re.compile(
    r"^(Appendix \d+-[A-Z]|(?:\d+|[A-Z])(?:\.\d+)+(?:\.[a-z])?)\.?\s+"  # number
    r"([^.](?:(?!\.{3}).)*?)\s*\.{3,}\s*"  # title, then dots
    r"((?:\d+|[A-Z])-\d+)$",  # printed page
    re.MULTILINE | re.DOTALL,
)


def plain(title: str) -> str:
    return " ".join(title.split()).rstrip(" .").lower()


@pytest.mark.parametrize(
    ("name", "listed", "total"),
    [
        ("chapter04_pcm.pdf", 27, 27),
        ("chapter09_tmats.pdf", 83, 99),
        ("chapter10_recorder.pdf", 69, 122),
        ("chapter11_packet_format.pdf", 22, 70),
    ],
)
def test_real_headings_match_the_contents_pages(name, listed, total):
    if not (RAW_DIR / name).is_file():
        pytest.skip(f"{name} is not in data/raw (see README for the download link)")
    pages = extract_pages(RAW_DIR / name)

    contents = {
        number: (plain(title), label)
        for page in pages
        if is_front_matter(page)
        for number, title, label in CONTENTS_RE.findall(page.text)
    }
    found = {
        h.number: (plain(h.title), page.page_label)
        for page in pages
        for h in page.headings
        if not h.number.startswith("Chapter ")
    }

    assert len(contents) == listed
    assert {number: found.get(number) for number in contents} == contents
    assert len(found) == total
    assert missing_numbers(list(found)) == []
