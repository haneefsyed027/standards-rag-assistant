"""Split sections into chunks: the pieces of text that are searched and cited (FR-2, ADR 0006).

Every chunk comes from one section and one page, so its citation is always exact.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rag.llm.tokens import TokenCounter

if TYPE_CHECKING:  # used in type hints only; a normal import would be circular
    from rag.ingest import Section

# Sizes in tokens of the embedding model. bge-small reads 512 at most and ignores the rest.
MAX_TOKENS = 500  # everything the model reads: context line, text and special tokens
OVERLAP_TOKENS = 50  # text repeated from the end of the previous chunk on the same page
SPECIAL_TOKENS = 2  # the start and end marks the model adds around every text

# Pages with nothing to search: "This page intentionally left blank." and
# "**** END OF CHAPTER 4 ****".
FILLER_RE = re.compile(r"This page intentionally left blank\.|\*+\s+END OF CHAPTER \d+\s+\*+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # e.g. "c4-0132": the chapter, then the position in it
    source: str  # PDF file name
    chapter: int
    section: str | None  # "4.3.2", "A.1", "Appendix 4-B"; None before the first heading
    title: str | None
    page_index: int  # position in the PDF, counting from 1
    page_label: str | None  # printed page, e.g. "4-12", used in citations
    text: str  # the words of the standard, shown to the user

    @property
    def embedding_text(self) -> str:
        """The text to search: the chunk with a first line saying where it comes from."""
        return f"{context_line(self.chapter, self.section, self.title)}\n{self.text}"


def context_line(chapter: int, number: str | None, title: str | None) -> str:
    """Return e.g. "Chapter 4 · Section 4.3.2 · Frame Structure"."""
    parts = [f"Chapter {chapter}"]
    if number is not None and number.startswith("Appendix "):
        parts.append(number)
    elif number is not None and not number.startswith("Chapter "):
        parts.append(f"Section {number}")
    if title:
        parts.append(title)
    return " · ".join(parts)


def is_filler(text: str) -> bool:
    """True if a page says only that it is blank, or that the chapter ends."""
    return FILLER_RE.fullmatch(text.strip()) is not None


def letters_and_digits(text: str) -> str:
    """Reduce text to lower-case letters and digits, to compare it whatever its layout."""
    return "".join(ch for ch in text.lower() if ch.isalnum())


def is_heading_only(section: Section) -> bool:
    """True if a section has no text of its own under its heading.

    "Time Data Packets, Format 0. Reserved." is kept: being reserved is the information.
    """
    if section.number is None or section.title is None:
        return False
    if section.title.lower().endswith("reserved"):
        return False
    text = "".join(part.text for part in section.parts if not is_filler(part.text))
    return letters_and_digits(text) == letters_and_digits(section.number + section.title)


def split_long_line(line: str, limit: int, count_tokens: TokenCounter) -> list[str]:
    """Split a line that is over `limit` tokens between words. Other lines are returned whole."""
    if count_tokens(line) <= limit:
        return [line]
    pieces: list[str] = []
    current = ""
    for word in line.split():
        longer = f"{current} {word}".strip()
        if current and count_tokens(longer) > limit:
            pieces.append(current)
            current = word
        else:
            current = longer
    return [*pieces, current]


def total_tokens(lines: list[tuple[str, int]]) -> int:
    """Add up the token counts of (line, tokens) pairs."""
    return sum(tokens for _, tokens in lines)


def split_lines(text: str, limit: int, overlap: int, count_tokens: TokenCounter) -> list[str]:
    """Split text into pieces of at most `limit` tokens, cutting only between lines.

    Each piece starts with the last lines of the one before, up to `overlap` tokens.
    Blank lines are dropped. Each line is counted once and the counts are added up, because
    counting the whole piece again for every line is slow. This is exact for bge-small, which
    never joins words across a line break; check it again if the embedding model changes.
    """
    lines = [
        (piece, count_tokens(piece))
        for line in text.splitlines()
        if line.strip()
        for piece in split_long_line(line, limit, count_tokens)
    ]
    pieces: list[str] = []
    current: list[tuple[str, int]] = []  # (line, its tokens)
    for line, tokens in lines:
        if current and total_tokens(current) + tokens > limit:
            pieces.append("\n".join(text for text, _ in current))
            repeated: list[tuple[str, int]] = []
            for previous in reversed(current):
                if previous[1] + total_tokens(repeated) > overlap:
                    break
                repeated.insert(0, previous)
            # Drop the overlap if there is no room for it beside the new line.
            current = repeated if total_tokens(repeated) + tokens <= limit else []
        current.append((line, tokens))
    if current:
        pieces.append("\n".join(text for text, _ in current))
    return pieces


def build_chunks(sections: list[Section], count_tokens: TokenCounter) -> list[Chunk]:
    """Split sections into chunks, numbered per chapter in reading order.

    Pass the sections of all files together, so that no chunk_id is used twice.
    """
    chunks: list[Chunk] = []
    last_number: Counter[int] = Counter()  # chapter -> number of its latest chunk
    for section in sections:
        if section.chapter is None or is_heading_only(section):
            continue
        context = context_line(section.chapter, section.number, section.title)
        limit = MAX_TOKENS - SPECIAL_TOKENS - count_tokens(context)
        for part in section.parts:
            if is_filler(part.text):
                continue
            for text in split_lines(part.text, limit, OVERLAP_TOKENS, count_tokens):
                last_number[section.chapter] += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"c{section.chapter}-{last_number[section.chapter]:04d}",
                        source=section.source,
                        chapter=section.chapter,
                        section=section.number,
                        title=section.title,
                        page_index=part.page_index,
                        page_label=part.page_label,
                        text=text,
                    )
                )
    return chunks
