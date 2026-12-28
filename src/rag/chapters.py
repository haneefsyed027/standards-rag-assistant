"""Group an answer by chapter: titles, order, and splitting the model's text (FR-15, ADR 0014).

Only plain functions on search results and text. `rag.answer` uses them to build the answer.
"""

import re
from collections.abc import Sequence

from rag.retrieve import MAX_RRF_SCORE, SearchResult

# From the table of contents in 106-24R1_cover_toc.pdf. The built data has section titles only.
CHAPTER_TITLES = {
    4: "Pulse Code Modulation Standards",
    9: "Telemetry Attributes Transfer Standard",
    10: "Digital Recording Standards",
    11: "Recorder Data Packet Format Standard",
}

# A line that starts a chapter's section. The prompt asks for "=== Chapter 10 ==="; the other
# styles are ones models tend to use instead. The decoration in front is required, so a sentence
# that starts with "Chapter 10" is not a marker, and neither is a line with a citation like [1].
MARKER_RE = re.compile(
    r"""
    ^[ \t]*(?:={2,}|-{2,}|\#{1,6}|\*\*)     # "===", "---", "##" or "**"
    [ \t]*Chapter[ \t]+(?P<chapter>\d+)\b
    (?:[ \t]*[:\u2013-][^\n\[\]]*?)?        # a title: ": Digital Recording Standards"
    [ \t]*(?:=+|-+|\#+|\*\*)?:?[ \t\r]*$    # the closing "===", if there is one
    """,
    re.IGNORECASE | re.MULTILINE | re.VERBOSE,
)


def order_chapters(results: Sequence[SearchResult], margin: float) -> list[int]:
    """Return the chapters of the hybrid search `results`, in the order to answer them.

    A chapter's score is its best result's score, divided by the highest possible one so that it
    is between 0 and 1. Clearly higher scores come first. Chapters at most `margin` below the best
    chapter of their group are too close to call, so each group is in chapter-number order.
    """
    best: dict[int, float] = {}
    for result in results:
        best[result.chapter] = max(best.get(result.chapter, 0.0), result.score / MAX_RRF_SCORE)

    groups: list[list[int]] = []
    group_top = 0.0
    for chapter, score in sorted(best.items(), key=lambda item: item[1], reverse=True):
        # The tiny extra keeps a gap of exactly `margin` close, despite floating-point rounding.
        if groups and group_top - score <= margin + 1e-9:
            groups[-1].append(chapter)
        else:
            groups.append([chapter])
            group_top = score
    return [chapter for group in groups for chapter in sorted(group)]


def split_sections(reply: str) -> tuple[str, dict[int, str]]:
    """Split the model's reply at its chapter lines.

    Returns the text before the first line, and each chapter's text without the line. If a chapter
    comes twice, its texts are joined. With no chapter lines, everything is in the first value.
    """
    # With one group in the pattern, split gives [before, chapter, text, chapter, text, ...].
    before, *rest = MARKER_RE.split(reply)
    sections: dict[int, str] = {}
    for number, text in zip(rest[::2], rest[1::2], strict=True):
        chapter = int(number)
        sections[chapter] = f"{sections.get(chapter, '')}\n\n{text.strip()}".strip()
    return before.strip(), sections


def remove_markers(reply: str) -> str:
    """The reply without its chapter lines, for when it can't be split by chapter."""
    before, *rest = MARKER_RE.split(reply)
    return "\n\n".join(text.strip() for text in [before, *rest[1::2]] if text.strip())
