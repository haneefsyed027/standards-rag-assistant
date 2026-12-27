"""Keyword search with BM25, over the same chunks as the vectors in Chroma (FR-3, ADR 0008).

Vector search finds text with a similar meaning; keyword search finds exact terms such as
"0xEB25", "4.3.2" or "Format 1". BM25 is the usual formula for ranking keyword matches. It gives
a chunk a higher score when it contains rarer words of the question, and contains them more often.

`rag.index.build_index` builds and saves this index together with Chroma, with the same chunk ids.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

from rag.chunk import Chunk
from rag.config import REBUILD_COMMAND

KEYWORDS_FILE = "keywords.json"  # sits in data/index/, beside Chroma's folder
# Add 1 when split_words or the saved fields change, so a file made the old way is not used.
VERSION = 1

# The usual starting values, to tune with the evaluation set.
K1 = 1.5  # how much repeating a word adds; each repeat adds less than the one before
B = 0.75  # how much long chunks are held back: 0 is not at all, 1 is fully

# Words too common to help. "i" is left out on purpose: "Class I" is a term in the standard.
COMMON_WORDS = """
    a an and are as at be been by can do does for from has have how if in is it its of on or
    that the then there these this those to was were what when where which who why with
"""
STOP_WORDS = frozenset(COMMON_WORDS.split())

# "ch10", "Ch 10", "ch. 10" and "Chapter 10", but not the folder name "ch10dir001".
CHAPTER_RE = re.compile(r"\bch(?:apter)?\.?\s*(?=\d+\b)")
# The comma in "65,535".
THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
# Letters, digits and "_", with dots kept only inside: "4.3.2", "802.3", "0xeb25".
WORD_RE = re.compile(r"\w+(?:\.\w+)*")


class KeywordIndexError(Exception):
    """Raised when the saved keywords cannot be used. The message is plain language."""


def split_words(text: str) -> list[str]:
    """Split text into keywords. Chunks and questions both use this, so they always match.

    "Format 1" also gives the joined keyword "format 1", because "1" alone is in most chunks.
    The same is done for chapters.
    """
    text = CHAPTER_RE.sub("chapter ", text.lower())
    text = THOUSANDS_RE.sub("", text)
    words = WORD_RE.findall(text)
    joined = [
        f"{word} {following}"
        for word, following in pairwise(words)
        if word in ("chapter", "format") and following.isdigit()
    ]
    return [word for word in words if word not in STOP_WORDS] + joined


@dataclass(frozen=True)
class KeywordIndex:
    """For every keyword, the chunks it is in. A chunk is known by its position in `chunk_ids`."""

    built_at: str  # the same value as in Chroma, to check that both are from one build
    chunk_ids: list[str]
    lengths: list[int]  # number of keywords in each chunk
    postings: dict[str, list[list[int]]]  # keyword -> [chunk position, times it occurs], ...

    @classmethod
    def build(cls, chunks: list[Chunk], built_at: str) -> KeywordIndex:
        """Count the keywords of every chunk, including its context line (ADR 0006)."""
        lengths: list[int] = []
        postings: defaultdict[str, list[list[int]]] = defaultdict(list)
        for position, chunk in enumerate(chunks):
            words = split_words(chunk.embedding_text)
            lengths.append(len(words))
            for word, count in Counter(words).items():
                postings[word].append([position, count])
        return cls(built_at, [chunk.chunk_id for chunk in chunks], lengths, dict(postings))

    def search(
        self, question: str, k: int = 20, allowed: set[str] | None = None
    ) -> list[tuple[str, float]]:
        """Return up to `k` (chunk_id, score) pairs, best first.

        With `allowed`, only chunks with those ids are returned (the chapter filter, ADR 0012).
        Words are still weighed over all chunks, so a chunk's score is the same with or without it.

        Only chunks with at least one keyword of the question are returned, so the list can be
        short or empty. Chunks with equal scores stay in document order.
        """
        total = len(self.chunk_ids)
        average = sum(self.lengths) / max(total, 1)
        scores: defaultdict[int, float] = defaultdict(float)
        for word in dict.fromkeys(split_words(question)):  # each word once, in a fixed order
            found = self.postings.get(word, [])
            # Rare words weigh more. The "1 +" keeps the weight above zero for very common words.
            weight = math.log(1 + (total - len(found) + 0.5) / (len(found) + 0.5))
            for position, count in found:
                # Above 1 for chunks longer than average, below 1 for shorter ones.
                length = 1 - B + B * self.lengths[position] / average
                scores[position] += weight * count * (K1 + 1) / (count + K1 * length)
        if allowed is not None:  # before taking the best k, so there can still be k of them
            scores = {pos: s for pos, s in scores.items() if self.chunk_ids[pos] in allowed}
        best = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [(self.chunk_ids[position], score) for position, score in best]

    def save(self, path: Path) -> None:
        """Write the keywords to `path` as JSON."""
        data = {"version": VERSION, "chunk_count": len(self.chunk_ids), **asdict(self)}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: Path) -> KeywordIndex:
        """Read the keywords saved in `index_dir` by the last build."""
        try:
            data = json.loads((index_dir / KEYWORDS_FILE).read_text(encoding="utf-8"))
            if data["version"] != VERSION:
                raise ValueError(f"version {data['version']}, expected {VERSION}")
            index = cls(data["built_at"], data["chunk_ids"], data["lengths"], data["postings"])
            if not data["chunk_count"] == len(index.chunk_ids) == len(index.lengths):
                raise ValueError("the number of chunks does not match")
            return index
        except (OSError, ValueError, KeyError, TypeError) as exc:  # missing, damaged or old file
            raise KeywordIndexError(
                f"The standard is not ready to search yet. Run {REBUILD_COMMAND} to prepare it, "
                "then try again."
            ) from exc
