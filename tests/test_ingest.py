"""Tests for rag.ingest. PDFs are tiny synthetic files built in tmp_path, never real data."""

from collections import Counter
from pathlib import Path

import pymupdf
import pytest
from filelock import FileLock

from rag import ingest
from rag.config import get_settings
from rag.index import COLLECTION, open_client
from rag.ingest import (
    DOWNLOAD_URL,
    LOCK_FILE,
    IngestError,
    Page,
    build_from_pdfs,
    clean_text,
    extract_pages,
    find_pdfs,
    load_pages,
    main,
    parse_header,
    private_use_chars,
    summarize,
)
from rag.llm.tokens import TokenizerError

MARKING = "DISTRIBUTION A: APPROVED FOR PUBLIC RELEASE"


def header(chapter: int, label: str, org: str = "RCC", comma: str = "") -> str:
    return (
        f"Telemetry Standards, {org} Standard 106-24R1{comma} Chapter {chapter}, January 2025\n"
        f"{label}\n{MARKING}\n"
    )


def make_pdf(path: Path, pages: list[str]) -> Path:
    """Write a PDF with one page per string; blank strings give blank pages."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return path


# parse_header


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (header(4, "4-2") + "Body", (4, "4-2")),
        (header(4, "4-iii") + "Body", (4, "4-iii")),
        (header(10, "10-15", org="IRIG") + "Body", (10, "10-15")),
        (header(11, "A-3", org="IRIG", comma=",") + "Body", (11, "A-3")),
    ],
)
def test_parse_header_reads_chapter_and_label(text, expected):
    assert parse_header(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Just a line of body text",
        "Telemetry Standards, IRIG Standard 106-24R1 Table of Contents, January 2025\niii\n"
        + MARKING,
        header(4, "not a label"),
        header(4, "4-2").replace(MARKING, "SOMETHING ELSE"),
    ],
)
def test_parse_header_returns_none_without_a_chapter_header(text):
    assert parse_header(text) is None


# clean_text


def test_clean_text_removes_header_and_trailing_spaces():
    text = header(4, "4-2") + "4.2 Class Distinctions \nFirst line.   \n\n"
    assert clean_text(text) == "4.2 Class Distinctions\nFirst line."


def test_clean_text_keeps_text_without_a_header():
    assert clean_text("Line one \nLine two") == "Line one\nLine two"


# private_use_chars


def test_private_use_chars_counts_only_private_use():
    text = "phase  and , pi , normal φ and • bullet"
    assert private_use_chars(text) == Counter({"": 2, "": 1})


def test_private_use_chars_empty_for_plain_text():
    assert private_use_chars("No symbols here.") == Counter()


# extract_pages


def test_extract_pages_returns_one_page_each_numbered_from_1(tmp_path):
    pdf = make_pdf(
        tmp_path / "ch4.pdf",
        [header(4, "4-i") + "Contents", header(4, "4-1") + "4.1 General", ""],
    )
    pages = extract_pages(pdf)

    assert [p.page_index for p in pages] == [1, 2, 3]
    assert [p.page_label for p in pages] == ["4-i", "4-1", None]
    assert all(p.source == "ch4.pdf" for p in pages)
    assert pages[1].text == "4.1 General"


def test_extract_pages_blank_page_inherits_chapter_and_has_empty_text(tmp_path):
    pdf = make_pdf(tmp_path / "ch4.pdf", [header(4, "4-1") + "Body", ""])
    blank = extract_pages(pdf)[1]
    assert blank.chapter == 4
    assert blank.text == ""


def test_extract_pages_without_chapter_header_has_no_chapter(tmp_path):
    pdf = make_pdf(tmp_path / "cover.pdf", ["Cover page", "Table of Contents"])
    assert all(p.chapter is None for p in extract_pages(pdf))


def test_extract_pages_damaged_file_gives_plain_message(tmp_path):
    bad = tmp_path / "chapter04.pdf"
    bad.write_bytes(b"this is not a pdf")
    with pytest.raises(IngestError) as err:
        extract_pages(bad)
    message = str(err.value)
    assert "chapter04.pdf" in message
    assert DOWNLOAD_URL in message
    assert "Traceback" not in message


# find_pdfs and load_pages


def test_find_pdfs_sorts_by_name_and_ignores_other_files(tmp_path):
    make_pdf(tmp_path / "chapter10.pdf", ["x"])
    make_pdf(tmp_path / "chapter04.pdf", ["x"])
    (tmp_path / "notes.txt").write_text("not a pdf")
    assert [p.name for p in find_pdfs(tmp_path)] == ["chapter04.pdf", "chapter10.pdf"]


@pytest.mark.parametrize("make_dir", [True, False])
def test_find_pdfs_missing_or_empty_folder_says_where_to_download(tmp_path, make_dir):
    folder = tmp_path / "raw"
    if make_dir:
        folder.mkdir()
    with pytest.raises(IngestError) as err:
        find_pdfs(folder)
    assert DOWNLOAD_URL in str(err.value)
    assert str(folder) in str(err.value)


def test_load_pages_reads_chapters_in_order_and_skips_cover(tmp_path):
    make_pdf(tmp_path / "a_cover.pdf", ["Cover page"])
    make_pdf(tmp_path / "chapter04.pdf", [header(4, "4-1") + "Four"])
    make_pdf(tmp_path / "chapter10.pdf", [header(10, "10-1", org="IRIG") + "Ten"])

    pages = load_pages(tmp_path)

    assert [(p.chapter, p.text) for p in pages] == [(4, "Four"), (10, "Ten")]


# summarize and main


def page(text: str, chapter: int | None = 4, index: int = 1) -> Page:
    return Page("ch4.pdf", chapter, index, f"4-{index}", text)


def test_summarize_reports_pages_and_private_use_counts():
    pages = [page("a  b ", index=1), page("", index=2)]
    assert summarize("ch4.pdf", pages, 2) == (
        "ch4.pdf: Chapter 4, 2 pages, 0 sections, 0 appendices, 2 passages, "
        "3 private-use symbols (U+F066 x2, U+F070 x1)"
    )


def test_summarize_with_no_private_use_symbols():
    assert summarize("ch4.pdf", [page("plain")], 1) == (
        "ch4.pdf: Chapter 4, 1 page, 0 sections, 0 appendices, 1 passage, 0 private-use symbols"
    )


def test_summarize_marks_file_without_chapter_as_skipped():
    assert "skipped" in summarize("cover.pdf", [page("Cover", chapter=None)], 0)


def use_fakes(monkeypatch, embedder):
    """Count words instead of tokens and use a fake embedding model, so nothing is downloaded."""
    monkeypatch.setattr(ingest, "load_token_counter", lambda model: lambda text: len(text.split()))
    monkeypatch.setattr(ingest, "get_embedder", lambda model, cache_dir: embedder)


def test_main_prints_one_line_per_file_and_saves_the_chunks(
    tmp_path, monkeypatch, capsys, fake_embedder
):
    make_pdf(tmp_path / "chapter04.pdf", [header(4, "4-1") + "Four", header(4, "4-2") + "More"])
    make_pdf(tmp_path / "cover.pdf", ["Cover page"])
    monkeypatch.setenv("RAW_DIR", str(tmp_path))
    index_dir = tmp_path / "index"  # INDEX_DIR, set for every test in conftest.py
    use_fakes(monkeypatch, fake_embedder)

    assert main() == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[:4] == [
        (
            "chapter04.pdf: Chapter 4, 2 pages, 0 sections, 0 appendices, 2 passages, "
            "0 private-use symbols"
        ),
        "cover.pdf: skipped (no chapter header, e.g. cover or table of contents)",
        "Preparing 2 passages for search. This takes a few minutes.",
        "  2 of 2 passages",
    ]
    assert lines[4].startswith(f"Ready to search: 2 passages saved in {index_dir} (")
    assert len(lines) == 5
    assert open_client(index_dir).get_collection(COLLECTION).count() == 2


def test_main_when_the_embedding_model_fails_prints_plain_message_and_fails(
    tmp_path, monkeypatch, capsys, fake_embedder
):
    make_pdf(tmp_path / "chapter04.pdf", [header(4, "4-1") + "Four"])
    monkeypatch.setenv("RAW_DIR", str(tmp_path))
    fake_embedder.fail = True
    use_fakes(monkeypatch, fake_embedder)

    assert main() == 1
    assert capsys.readouterr().err == "The search model stopped with an error.\n"


def test_main_without_the_tokenizer_prints_plain_message_and_fails(tmp_path, monkeypatch, capsys):
    def fail(model):
        raise TokenizerError("Check your internet connection.")

    make_pdf(tmp_path / "chapter04.pdf", [header(4, "4-1") + "Four"])
    monkeypatch.setenv("RAW_DIR", str(tmp_path))
    monkeypatch.setattr(ingest, "load_token_counter", fail)

    assert main() == 1
    assert capsys.readouterr().err == "Check your internet connection.\n"


def test_main_stops_with_a_message_while_another_build_runs(
    tmp_path, monkeypatch, capsys, fake_embedder
):
    make_pdf(tmp_path / "chapter04.pdf", [header(4, "4-1") + "Four"])
    monkeypatch.setenv("RAW_DIR", str(tmp_path))
    use_fakes(monkeypatch, fake_embedder)
    (tmp_path / "index").mkdir()

    with FileLock(tmp_path / "index" / LOCK_FILE):
        assert main() == 1
    assert "already being prepared" in capsys.readouterr().err
    assert fake_embedder.batches == []

    assert main() == 0  # free again


def test_the_lock_is_released_after_a_failed_build(tmp_path, monkeypatch, fake_embedder):
    make_pdf(tmp_path / "chapter04.pdf", [header(4, "4-1") + "Four"])
    monkeypatch.setenv("RAW_DIR", str(tmp_path))
    use_fakes(monkeypatch, fake_embedder)
    fake_embedder.fail = True
    assert main() == 1
    fake_embedder.fail = False
    assert main() == 0


def test_a_data_folder_that_cannot_be_written_gives_a_plain_message(tmp_path, monkeypatch):
    make_pdf(tmp_path / "chapter04.pdf", [header(4, "4-1") + "Four"])
    monkeypatch.setenv("RAW_DIR", str(tmp_path))
    (tmp_path / "index").write_text("a file where the folder should be")

    with pytest.raises(IngestError, match="Could not write to the data folder"):
        build_from_pdfs(get_settings(), print, print)


def test_main_always_rebuilds_but_only_if_needed_does_not(tmp_path, monkeypatch, fake_embedder):
    make_pdf(tmp_path / "chapter04.pdf", [header(4, "4-1") + "Four"])
    monkeypatch.setenv("RAW_DIR", str(tmp_path))
    monkeypatch.setenv("EMBEDDING_MODEL", fake_embedder.model)
    use_fakes(monkeypatch, fake_embedder)
    assert main() == 0
    assert main() == 0
    assert fake_embedder.batches == [1, 1]

    build_from_pdfs(get_settings(), print, print, only_if_needed=True)
    assert fake_embedder.batches == [1, 1]


def test_main_without_pdfs_prints_plain_message_and_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAW_DIR", str(tmp_path / "missing"))

    assert main() == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert DOWNLOAD_URL in captured.err


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("\uf061", "\u03b1"),  # α
        ("\uf066", "\u03c6"),  # φ
        ("\uf070", "\u03c0"),  # π
        ("\uf0bb", "\u2248"),  # ≈
        ("\uf02a", "\u2217"),  # ∗
    ],
)
def test_clean_text_maps_confirmed_symbol_characters(raw, expected):
    assert clean_text(f"Bi{raw}-L") == f"Bi{expected}-L"


def test_clean_text_keeps_unmapped_private_use_characters():
    # Bracket pieces (U+F0E6) and bullets (U+F0B7) are not mapped; they stay for review.
    assert clean_text("x \uf0b7 y \uf0e6") == "x \uf0b7 y \uf0e6"


def test_mapped_symbols_are_no_longer_counted():
    cleaned = clean_text("k \uf0bb 0.7, \uf066 and \uf0e6")
    assert private_use_chars(cleaned) == Counter({"\uf0e6": 1})


# FORMULA_FIXES: raw text as PyMuPDF returns it, with the SymbolMT asterisk (U+F02A).

RAW_HALF_TO_K = "X\n2\n1\nK\n\uf02a\n\uf0f7\n\uf0f8\n\uf0f6\n\uf0e7\n\uf0e8\n\uf0e6"
RAW_HALF = "X\n\uf02a\n\uf0f7\uf0f8\n\uf0f6\n\uf0e7\uf0e8\n\uf0e6\n2\n1"
RAW_QUARTER = "X\n\uf02a\n\uf0f7\uf0f7\n\uf0f8\n\uf0f6\n\uf0e7\uf0e7\n\uf0e8\n\uf0e6\n4\n1"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (RAW_HALF_TO_K, "(1/2^K) * X"),
        (RAW_HALF, "(1/2) * X"),
        (RAW_QUARTER, "(1/4) * X"),
    ],
)
def test_clean_text_fixes_garbled_formula_and_keeps_lines_around_it(raw, expected):
    cleaned = clean_text(f"The\n{raw}\nsubchannel(s) appear")
    assert cleaned == f"The\n{expected}\nsubchannel(s) appear"
    assert private_use_chars(cleaned) == Counter()


def test_clean_text_fixes_formula_lines_with_trailing_spaces():
    assert clean_text(RAW_HALF.replace("\n", " \n")) == "(1/2) * X"


def test_clean_text_fixes_several_formulas_on_one_page():
    assert clean_text(f"{RAW_HALF}\nand\n{RAW_QUARTER}") == "(1/2) * X\nand\n(1/4) * X"


@pytest.mark.parametrize(
    "text",
    [
        "X\n2\n1\nK",  # same letters and digits, no brackets
        "X\n\u2217\n\uf0f7\uf0f8\n\uf0f6\n2\n1",  # only the closing bracket
        "X\n\u2217\n\uf0f7\uf0f8\n\uf0f6\n\uf0e7\uf0e8\n\uf0e6\n3\n1",  # 1/3: not a known formula
    ],
)
def test_clean_text_leaves_text_that_is_not_an_exact_formula_match(text):
    assert clean_text(text) == text
