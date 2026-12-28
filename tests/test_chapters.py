"""Tests for rag.chapters: chapter order and splitting the model's reply (FR-15, ADR 0014)."""

import pytest

from rag.chapters import order_chapters, remove_markers, split_sections
from rag.retrieve import MAX_RRF_SCORE, SearchResult


def make_results(*scores: tuple[int, float]) -> list[SearchResult]:
    """Search results from (chapter, score between 0 and 1) pairs."""
    return [
        SearchResult(f"c{ch}-{n}", ch, None, None, None, "Text", score * MAX_RRF_SCORE)
        for n, (ch, score) in enumerate(scores)
    ]


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ([], []),
        ([(4, 1.0), (4, 0.5)], [4]),
        ([(11, 0.94), (10, 0.49)], [11, 10]),  # clearly different: score order
        ([(11, 1.0), (10, 0.93)], [10, 11]),  # close: number order
        ([(11, 1.0), (10, 0.9)], [10, 11]),  # a gap of exactly the margin is close
        ([(11, 1.0), (10, 0.89)], [11, 10]),
        # Chains: each is close to the one before, but the third is not close to the first.
        ([(11, 1.0), (10, 0.93), (4, 0.86)], [10, 11, 4]),
        ([(4, 1.0), (11, 0.946), (9, 0.873)], [4, 11, 9]),
        ([(11, 1.0), (10, 0.95), (9, 0.6), (4, 0.55)], [10, 11, 4, 9]),  # two groups
        # The best passage counts, not the last one or the number of passages.
        ([(10, 1.0), (11, 0.8), (11, 0.7), (11, 0.6), (10, 0.1)], [10, 11]),
    ],
)
def test_order_chapters(scores, expected):
    assert order_chapters(make_results(*scores), margin=0.10) == expected


def test_order_chapters_uses_the_margin():
    results = make_results((11, 1.0), (10, 0.8))
    assert order_chapters(results, margin=0) == [11, 10]
    assert order_chapters(results, margin=0.3) == [10, 11]


@pytest.mark.parametrize(
    "marker",
    [
        "=== Chapter 10 ===",
        "  === chapter 10 ===  ",
        "--- Chapter 10 ---",
        "## Chapter 10",
        "**Chapter 10**",
        "**Chapter 10:**",
        "**Chapter 10**:",
        "=== Chapter 10: Digital Recording Standards ===",
    ],
)
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_marker_styles(marker, newline):
    reply = f"{marker}{newline}A [1]."
    assert split_sections(reply) == ("", {10: "A [1]."})
    assert remove_markers(reply) == "A [1]."


@pytest.mark.parametrize(
    "line",
    [
        "Chapter 10 describes recorders.",
        "Chapter 10",
        "**Chapter 10** requires a setup record [1].",
        "## Chapter 10: see [1]",
        "## Chapter 10.5",
        "See === Chapter 10 ===",
    ],
)
def test_other_lines_are_not_markers(line):
    assert split_sections(line) == (line, {})
    assert remove_markers(line) == line


def test_split_sections_keeps_intro_and_joins_a_repeated_chapter():
    reply = "Intro.\n=== Chapter 4 ===\nA.\n\n- B\n=== Chapter 9 ===\nC.\n=== Chapter 4 ===\nD."
    assert split_sections(reply) == ("Intro.", {4: "A.\n\n- B\n\nD.", 9: "C."})
    assert remove_markers(reply) == "Intro.\n\nA.\n\n- B\n\nC.\n\nD."
