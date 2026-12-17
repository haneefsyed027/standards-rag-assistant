"""Tests for rag.chunk (FR-2, ADR 0006).

They use made-up sections and count words instead of tokens, so nothing is downloaded. The last
test checks the real IRIG 106 PDFs with the real tokenizer, and is skipped without them.
"""

from pathlib import Path

import pytest

from rag.chunk import (
    MAX_TOKENS,
    SPECIAL_TOKENS,
    build_chunks,
    context_line,
    is_filler,
    is_heading_only,
    letters_and_digits,
    split_lines,
    split_long_line,
    total_tokens,
)
from rag.config import Settings
from rag.ingest import Section, SectionText, build_sections, extract_pages
from rag.llm.tokens import TokenizerError, load_token_counter

BLANK = "This page intentionally left blank."


def count_words(text: str) -> int:
    return len(text.split())


def section(
    *texts: str, number: str | None = "4.1", title: str | None = "General", chapter: int | None = 4
) -> Section:
    """A section with one page per text, starting at page 4-1."""
    parts = tuple(SectionText(i, f"{chapter}-{i}", text) for i, text in enumerate(texts, start=1))
    return Section(f"ch{chapter}.pdf", chapter, number, title, parts)


def numbered_lines(count: int, words: int = 10) -> list[str]:
    """Lines that are all different: "line0 x x ...", "line1 x x ..."."""
    return [f"line{i}" + " x" * (words - 1) for i in range(count)]


# context_line


@pytest.mark.parametrize(
    ("number", "title", "expected"),
    [
        ("4.3.2", "Frame Structure", "Chapter 4 · Section 4.3.2 · Frame Structure"),
        ("A.1", "Bit Rate", "Chapter 4 · Section A.1 · Bit Rate"),
        ("Appendix 4-B", "Citations", "Chapter 4 · Appendix 4-B · Citations"),
        ("Chapter 4", "PCM Standards", "Chapter 4 · PCM Standards"),
        (None, None, "Chapter 4"),
    ],
)
def test_context_line(number, title, expected):
    assert context_line(4, number, title) == expected


# is_filler


@pytest.mark.parametrize(
    "text",
    [BLANK, f"\n{BLANK}\n", "**** END OF CHAPTER 4 ****", "****  END OF CHAPTER 10  ****"],
)
def test_filler_pages(text):
    assert is_filler(text)


@pytest.mark.parametrize("text", ["", "Body", f"Body\n{BLANK}", "Link\n**** END OF CHAPTER 4 ****"])
def test_pages_with_other_text_are_not_filler(text):
    assert not is_filler(text)


# is_heading_only


def test_letters_and_digits_ignores_layout_and_case():
    assert letters_and_digits("APPENDIX 4-A\n\nBit Rate.") == "appendix4abitrate"


@pytest.mark.parametrize(
    "made",
    [
        section("4.1\nGeneral."),
        section("4.1 General", BLANK),
        section("CHAPTER 4\nPCM Standards", number="Chapter 4", title="PCM Standards"),
        section("APPENDIX 4-A\n\nNotes", number="Appendix 4-A", title="Notes"),
    ],
)
def test_section_with_only_a_heading(made):
    assert is_heading_only(made)


@pytest.mark.parametrize(
    "made",
    [
        section("4.1 General\nReserved."),
        section("4.1 General", "Text on the next page."),
        section("4.1 Format 0. Reserved.", title="Format 0. Reserved"),  # the title is the answer
        section("Body", number=None, title=None),
    ],
)
def test_section_with_text_is_not_heading_only(made):
    assert not is_heading_only(made)


# split_long_line and split_lines


def test_line_within_the_limit_is_returned_unchanged():
    assert split_long_line("a  b c", 3, count_words) == ["a  b c"]


def test_long_line_is_split_between_words():
    assert split_long_line("a b c d e", 2, count_words) == ["a b", "c d", "e"]


def test_total_tokens():
    assert total_tokens([]) == 0
    assert total_tokens([("a b", 2), ("c", 1)]) == 3


def test_short_text_is_one_piece_without_blank_lines():
    assert split_lines("a b\n\nc\n", 10, 2, count_words) == ["a b\nc"]


def test_text_exactly_at_the_limit_is_not_split():
    assert split_lines("a b\nc d", 4, 2, count_words) == ["a b\nc d"]


def test_empty_text_has_no_pieces():
    assert split_lines(" \n\n", 10, 2, count_words) == []


def test_pieces_repeat_whole_lines_up_to_the_overlap():
    # 3 words of overlap have room for "e f" but not for "c d" as well.
    assert split_lines("a b\nc d\ne f\ng h", 6, 3, count_words) == ["a b\nc d\ne f", "e f\ng h"]


def test_overlap_is_dropped_when_the_next_line_needs_the_room():
    assert split_lines("a\nb\nc d e f", 4, 1, count_words) == ["a\nb", "c d e f"]


def test_split_keeps_every_line_in_order_and_within_the_limit():
    lines = numbered_lines(40)
    pieces = split_lines("\n".join(lines), 55, 20, count_words)

    assert all(count_words(piece) <= 55 for piece in pieces)
    seen = list(dict.fromkeys(line for piece in pieces for line in piece.splitlines()))
    assert seen == lines


# build_chunks


def test_chunk_has_its_chapter_section_title_and_page():
    (chunk,) = build_chunks([section("4.1 General\nBody.")], count_words)

    assert chunk.chunk_id == "c4-0001"
    assert (chunk.source, chunk.chapter, chunk.section, chunk.title) == (
        "ch4.pdf",
        4,
        "4.1",
        "General",
    )
    assert (chunk.page_index, chunk.page_label) == (1, "4-1")
    assert chunk.text == "4.1 General\nBody."
    assert chunk.embedding_text == "Chapter 4 · Section 4.1 · General\n4.1 General\nBody."


def test_chunk_never_crosses_a_page():
    chunks = build_chunks([section("4.1 General\nOne.", "Two.")], count_words)
    assert [(c.page_label, c.text) for c in chunks] == [
        ("4-1", "4.1 General\nOne."),
        ("4-2", "Two."),
    ]


def test_long_page_is_split_within_the_limit_the_model_reads():
    page = "\n".join(numbered_lines(120))
    chunks = build_chunks([section(page, "Next page.")], count_words)

    sizes = [count_words(c.embedding_text) + SPECIAL_TOKENS for c in chunks]
    assert len(chunks) == 4
    assert max(sizes) <= MAX_TOKENS
    assert max(sizes) > MAX_TOKENS - 10  # no room for one more 10-word line
    assert chunks[0].text.splitlines()[-5:] == chunks[1].text.splitlines()[:5]  # 50 words
    assert chunks[-1].text == "Next page."  # no overlap from the page before


def test_filler_pages_and_heading_only_sections_are_skipped_before_numbering():
    chunks = build_chunks(
        [
            section("4.1 General"),
            section("4.2 Scope\nBody.", BLANK, "More.", number="4.2", title="Scope"),
            section("**** END OF CHAPTER 4 ****", number="Appendix 4-B", title="Citations"),
        ],
        count_words,
    )
    assert [(c.chunk_id, c.section, c.page_label) for c in chunks] == [
        ("c4-0001", "4.2", "4-1"),
        ("c4-0002", "4.2", "4-3"),
    ]


def test_chunks_are_numbered_per_chapter():
    sections = [section("One"), section("Two", chapter=10), section("Three"), section("Four")]
    ids = [c.chunk_id for c in build_chunks(sections, count_words)]
    assert ids == ["c4-0001", "c10-0001", "c4-0002", "c4-0003"]


def test_same_sections_give_the_same_chunks():
    sections = [section("\n".join(numbered_lines(120)))]
    assert build_chunks(sections, count_words) == build_chunks(sections, count_words)


def test_text_before_the_first_heading_has_no_section():
    (chunk,) = build_chunks([section("Intro", number=None, title=None)], count_words)
    assert (chunk.section, chunk.title) == (None, None)
    assert chunk.embedding_text == "Chapter 4\nIntro"


def test_sections_without_a_chapter_are_left_out():
    assert build_chunks([section("Cover", chapter=None)], count_words) == []


# Real PDFs, with the real tokenizer. Counts are from ADR 0006.

RAW_DIR = Path(__file__).parents[1] / "data" / "raw"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("chapter04_pcm.pdf", 43),
        ("chapter09_tmats.pdf", 387),
        ("chapter10_recorder.pdf", 159),
        ("chapter11_packet_format.pdf", 200),
    ],
)
def test_real_chunks_fit_the_model_and_have_a_citation(name, expected):
    if not (RAW_DIR / name).is_file():
        pytest.skip(f"{name} is not in data/raw (see README for the download link)")
    try:
        count_tokens = load_token_counter(Settings.model_fields["embedding_model"].default)
    except TokenizerError:
        pytest.skip("the tokenizer could not be downloaded")

    pages = extract_pages(RAW_DIR / name)
    chunks = build_chunks(build_sections(pages), count_tokens)

    assert len(chunks) == expected
    assert len({c.chunk_id for c in chunks}) == expected
    assert all(count_tokens(c.embedding_text) + SPECIAL_TOKENS <= MAX_TOKENS for c in chunks)
    assert all(c.section and c.title and c.page_label for c in chunks)
    # Every line of a chunk is printed on the page that the chunk cites.
    page_lines = {p.page_label: {line.strip() for line in p.text.splitlines()} for p in pages}
    for chunk in chunks:
        assert {line.strip() for line in chunk.text.splitlines()} <= page_lines[chunk.page_label]
