"""Tests for rag.keyword (FR-3, ADR 0008).

The texts and questions here are small made-up test examples, not the evaluation set.
"""

import json
import math

import pytest

from rag.chunk import Chunk
from rag.keyword import KEYWORDS_FILE, VERSION, KeywordIndex, KeywordIndexError, split_words


def make_chunk(n: int, text: str, section: str | None = None, title: str | None = None) -> Chunk:
    return Chunk(f"c11-{n:04d}", "chapter11.pdf", 11, section, title, n + 1, f"11-{n + 1}", text)


def make_index(*texts: str) -> KeywordIndex:
    chunks = [make_chunk(n, text) for n, text in enumerate(texts)]
    return KeywordIndex.build(chunks, "2026-12-19T10:00:00+00:00")


def found(index: KeywordIndex, question: str, k: int = 20) -> list[str]:
    return [chunk_id for chunk_id, _ in index.search(question, k)]


# split_words


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("(0xEB25).", ["0xeb25"]),
        ("RCC", ["rcc"]),
        ("see 4.3.2.", ["see", "4.3.2"]),  # the full stop is not part of the number
        ("A.1 IEEE 802.3", ["a.1", "ieee", "802.3"]),
        ("65,535 or 134,217,728", ["65535", "134217728"]),
        ("bits 1,2", ["bits", "1", "2"]),  # a list, not a thousands comma
        ("Intra-Packet SUB-\nCHANNEL", ["intra", "packet", "sub", "channel"]),
        (r"R\CDT ident_number", ["r", "cdt", "ident_number"]),
        ("Biφ-L", ["biφ", "l"]),
        ("Format 1", ["format", "1", "format 1"]),
        ("the data format of 1", ["data", "format", "1"]),  # not next to each other
        ("What is the Class I?", ["class", "i"]),
        ("ch10dir001", ["ch10dir001"]),
        ("What is the", []),
        ("", []),
    ],
)
def test_split_words(text, expected):
    assert split_words(text) == expected


@pytest.mark.parametrize("text", ["Ch10", "CH10", "Ch 10", "ch. 10", "Chapter 10", "Chapter\n10"])
def test_every_way_to_write_a_chapter_gives_the_same_keywords(text):
    assert split_words(text) == ["chapter", "10", "chapter 10"]


# search


def test_score_matches_the_formula_worked_out_by_hand():
    # Built directly, so the numbers are easy to follow: 2 chunks of 4 and 2 keywords (average 3),
    # and "sync" occurs twice in the first one only.
    index = KeywordIndex("", ["c4-0000", "c4-0001"], [4, 2], {"sync": [[0, 2]]})
    weight = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))  # = log 2
    length = 0.25 + 0.75 * 4 / 3  # = 1.25
    expected = weight * 2 * 2.5 / (2 + 1.5 * length)

    [(chunk_id, score)] = index.search("sync")

    assert chunk_id == "c4-0000"
    assert score == pytest.approx(expected)
    assert score == pytest.approx(0.8944, abs=1e-4)


def test_a_rare_word_counts_more_than_a_common_one():
    index = make_index("packet alpha", "packet beta", "packet gamma", "trailer delta")
    assert found(index, "packet trailer")[0] == "c11-0003"


def test_the_shorter_chunk_wins_when_the_word_occurs_equally_often():
    index = make_index("sync one two three four five six", "sync one")
    assert found(index, "sync") == ["c11-0001", "c11-0000"]


def test_repeating_a_word_in_the_question_changes_nothing():
    index = make_index("sync pattern", "packet trailer")
    assert index.search("sync sync") == index.search("sync")


def test_results_are_best_first_and_at_most_k():
    index = make_index("sync", "sync sync sync", "sync sync", "other")
    results = index.search("sync", k=2)
    assert [chunk_id for chunk_id, _ in results] == ["c11-0001", "c11-0002"]
    assert results[0][1] > results[1][1]


def test_equal_scores_stay_in_document_order():
    index = make_index("sync pattern", "sync pattern", "sync pattern")
    assert found(index, "sync") == ["c11-0000", "c11-0001", "c11-0002"]


@pytest.mark.parametrize("question", ["telescope", "what is the", "", "?!"])
def test_no_matching_keyword_gives_an_empty_list(question):
    assert make_index("sync pattern").search(question) == []


def test_exact_terms_are_found():
    index = make_index(
        "The sync pattern is 0xEB25.", "Defined by the RCC.", "Format 1 data", "Format 2, 1 bit"
    )
    assert found(index, "0xeb25") == ["c11-0000"]
    assert found(index, "rcc") == ["c11-0001"]
    assert found(index, "format 1")[0] == "c11-0002"


def test_a_later_chunk_is_found_by_the_section_number_and_title_in_its_context_line():
    chunks = [
        make_chunk(0, "Other words", "11.2.1.2", "Secondary Header"),
        make_chunk(1, "Bits 7-0 are reserved", "11.2.1.4", "Packet Trailer"),
    ]
    index = KeywordIndex.build(chunks, "")
    assert found(index, "11.2.1.4") == ["c11-0001"]
    assert found(index, "trailer") == ["c11-0001"]


def test_allowed_is_applied_before_taking_the_best_k():
    index = make_index("sync sync sync", "sync sync", "sync one two", "sync one two three", "other")
    assert found(index, "sync", k=2) == ["c11-0000", "c11-0001"]

    # The two best chunks are not allowed, and there are still two results.
    allowed = {"c11-0002", "c11-0003", "c11-0004"}
    results = index.search("sync", k=2, allowed=allowed)

    assert [chunk_id for chunk_id, _ in results] == ["c11-0002", "c11-0003"]
    # Their scores are the same as without the filter.
    assert results == [row for row in index.search("sync") if row[0] in allowed]


def test_nothing_allowed_gives_an_empty_list():
    assert make_index("sync").search("sync", allowed=set()) == []


# save and load


def test_saved_keywords_give_the_same_results_after_loading(tmp_path):
    index = make_index("Biφ-L sync pattern 0xEB25", "packet trailer")
    index.save(tmp_path / KEYWORDS_FILE)

    loaded = KeywordIndex.load(tmp_path)

    assert loaded == index
    assert loaded.search("Biφ 0xEB25") == index.search("Biφ 0xEB25") != []


def test_the_file_is_json_with_version_and_count(tmp_path):
    make_index("one", "two").save(tmp_path / KEYWORDS_FILE)
    data = json.loads((tmp_path / KEYWORDS_FILE).read_text(encoding="utf-8"))
    assert (data["version"], data["chunk_count"]) == (VERSION, 2)


GOOD = {
    "version": VERSION,
    "chunk_count": 1,
    "built_at": "",
    "chunk_ids": ["c4-0000"],
    "lengths": [1],
    "postings": {"sync": [[0, 1]]},
}


@pytest.mark.parametrize(
    "content",
    [
        None,  # no file
        "{ cut off",
        "[]",
        json.dumps({**GOOD, "version": VERSION + 1}),
        json.dumps({**GOOD, "chunk_count": 2}),
        json.dumps({key: value for key, value in GOOD.items() if key != "postings"}),
    ],
)
def test_a_missing_damaged_or_old_file_gives_a_plain_message(tmp_path, content):
    if content is not None:
        (tmp_path / KEYWORDS_FILE).write_text(content, encoding="utf-8")
    with pytest.raises(KeywordIndexError, match="rag.ingest") as info:
        KeywordIndex.load(tmp_path)
    assert "index" not in str(info.value)  # no internal terms (NFR-10)
