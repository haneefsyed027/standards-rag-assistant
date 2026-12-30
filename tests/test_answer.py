"""Tests for rag.answer: citations, "Not found", errors and the command (FR-5, FR-6, FR-7).

The LLM is a fake that returns a fixed reply, so there is no network call and no API key. The
search runs for real on a few made-up chunks, with `FakeEmbedder`.
"""

import logging

import pytest

from rag import answer
from rag.answer import (
    EMPTY_REPLY_MESSAGE,
    MULTI_CHAPTER_RULES,
    NOT_FOUND,
    NOT_FOUND_MESSAGE,
    SYSTEM_PROMPT,
    AnswerError,
    Passage,
    answer_question,
    build_prompt,
    describe_source,
    extract_citations,
    format_answer,
    is_not_found,
    main,
)
from rag.chunk import Chunk
from rag.config import Settings
from rag.index import build_index, check_search_data
from rag.llm.base import LLM, EmbeddingError, LLMError
from rag.retrieve import MAX_RRF_SCORE, SearchResult


class FakeLLM(LLM):
    """Returns `reply`, or raises it if it is an error. Remembers the prompts it was sent."""

    def __init__(self, reply: str | Exception = "A minor frame has a sync pattern [1].") -> None:
        self.reply = reply
        self.calls: list[tuple[str, str | None]] = []

    def generate(self, prompt, system=None):
        self.calls.append((prompt, system))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    def stream(self, prompt, system=None):
        raise NotImplementedError


def make_chunk(chapter: int, n: int) -> Chunk:
    return Chunk(
        chunk_id=f"c{chapter}-{n:04d}",
        source=f"chapter{chapter:02d}.pdf",
        chapter=chapter,
        section=f"{chapter}.{n + 1}",
        title=f"Title {n}",
        page_index=n + 1,
        page_label=f"{chapter}-{n + 1}",
        text=f"Minor frame rule {n} of chapter {chapter}.",
    )


@pytest.fixture
def data(tmp_path, fake_embedder):
    chunks = [make_chunk(4, n) for n in range(10)] + [make_chunk(10, n) for n in range(3)]
    build_index(chunks, fake_embedder, tmp_path / "index")
    return check_search_data(tmp_path / "index", fake_embedder.model)


def make_passage(number: int, chapter: int = 4) -> Passage:
    return Passage(
        number=number,
        chunk_id=f"c{chapter}-{number:04d}",
        chapter=chapter,
        section=f"{chapter}.{number}",
        title=f"Title {number}",
        page=f"{chapter}-{number}",
        text=f"Text {number}",
    )


PASSAGES = [make_passage(1), make_passage(2), make_passage(3, chapter=10)]


def fix_search(monkeypatch, similarity: float | None, chapters: tuple[int, ...] = (4,)) -> None:
    """Replace the search with fixed results, one per chapter given."""
    results = [
        SearchResult(f"c{ch}-{n}", ch, f"{ch}.1", "Title", f"{ch}-1", "Text", 0.03)
        for n, ch in enumerate(chapters)
    ]
    monkeypatch.setattr(
        answer, "hybrid_search_with_similarity", lambda *args, **kwargs: (results, similarity)
    )


# Citations


@pytest.mark.parametrize(
    ("reply", "text", "numbers"),
    [
        ("A [1]. B [3].", "A [1]. B [3].", [1, 3]),
        ("A [3][1].", "A [3][1].", [3, 1]),  # order of first use
        ("A [1, 3].", "A [1][3].", [1, 3]),
        ("A [1]. B [1].", "A [1]. B [1].", [1]),  # listed once
        ("A [1]. B [9].", "A [1]. B.", [1]),  # 9 was not given
        ("A [2, 9].", "A [2].", [2]),
        ("A [0].", "A.", []),
        ("A.", "A.", []),
        ("- A [1]\n- B [2]", "- A [1]\n- B [2]", [1, 2]),  # line breaks are kept
    ],
)
def test_extract_citations_maps_numbers_and_drops_unknown_ones(reply, text, numbers):
    cleaned, citations = extract_citations(reply, PASSAGES)
    assert cleaned == text
    assert [citation.number for citation in citations] == numbers


def test_citation_details_come_from_the_passage():
    _, [citation] = extract_citations("A [3].", PASSAGES)
    assert citation.model_dump() == {
        "number": 3,
        "chunk_id": "c10-0003",
        "chapter": 10,
        "section": "10.3",
        "title": "Title 3",
        "page": "10-3",
    }


def test_describe_source_handles_appendices_and_missing_details():
    passage = make_passage(1)
    assert describe_source(passage) == "Chapter 4, Section 4.1 Title 1, Page 4-1"
    appendix = passage.model_copy(update={"section": "Appendix 4-A", "page": "A-1"})
    assert describe_source(appendix) == "Chapter 4, Appendix 4-A Title 1, Page A-1"
    bare = passage.model_copy(update={"section": None, "title": None, "page": None})
    assert describe_source(bare) == "Chapter 4"


def test_build_prompt_numbers_the_passages_and_ends_with_the_question():
    prompt = build_prompt("What is {this}?", PASSAGES[:2])
    assert "[1] Chapter 4, Section 4.1 Title 1, Page 4-1\nText 1" in prompt
    assert "[2] Chapter 4, Section 4.2 Title 2, Page 4-2\nText 2" in prompt
    assert prompt.endswith("Question: What is {this}?\n")


# The whole path


def test_answered_with_one_part_citations_and_passages(data, fake_embedder):
    llm = FakeLLM("The rule is this [2].")
    result = answer_question("minor frame rule", data, fake_embedder, llm, threshold=0)

    assert (result.status, result.reason, result.searched_chapter) == ("answered", None, None)
    assert [passage.number for passage in result.passages] == list(range(1, 9))  # 13 chunks, top 8
    [part] = result.parts
    assert part.text == "The rule is this [2]."
    assert [c.chunk_id for c in part.citations] == [result.passages[1].chunk_id]
    assert part.chapter == result.passages[1].chapter
    [(prompt, system)] = llm.calls
    assert system == SYSTEM_PROMPT
    assert all(passage.text in prompt for passage in result.passages)


def test_chapter_is_none_when_citations_span_chapters(data, fake_embedder, monkeypatch):
    fix_search(monkeypatch, similarity=0.9, chapters=(4, 10))
    llm = FakeLLM("A [1]. B [2].")
    result = answer_question("minor frame", data, fake_embedder, llm, threshold=0.6)
    assert result.parts[0].chapter is None


def test_only_the_named_chapter_is_searched(data, fake_embedder):
    llm = FakeLLM()
    result = answer_question("minor frame in Chapter 10", data, fake_embedder, llm, threshold=0)
    assert result.searched_chapter == 10
    assert {passage.chapter for passage in result.passages} == {10}


def test_the_callers_chapter_wins_over_the_question(data, fake_embedder):
    llm = FakeLLM()
    result = answer_question(
        "minor frame in Chapter 10", data, fake_embedder, llm, threshold=0, chapter=4
    )
    assert result.searched_chapter == 4


def test_a_chapter_we_do_not_have_is_reported(data, fake_embedder):
    result = answer_question("frame in Chapter 6", data, fake_embedder, FakeLLM(), threshold=0)
    assert result.searched_chapter is None
    assert result.unavailable_chapters == [6]
    assert result.message == (
        "Chapter 6 is not included in this assistant, "
        "so all available chapters were searched: 4 and 10."
    )
    shown = format_answer(result)
    assert shown.startswith(f"{result.message}\n\nA minor frame")


def test_message_is_empty_for_a_normal_answer(data, fake_embedder):
    result = answer_question("minor frame", data, fake_embedder, FakeLLM(), threshold=0)
    assert result.status == "answered"
    assert result.message is None


@pytest.mark.parametrize(("reply", "threshold"), [(NOT_FOUND, 0), ("unused", 1), ("A.", 0)])
def test_every_not_found_says_what_to_do_next(data, fake_embedder, reply, threshold):
    result = answer_question("other", data, fake_embedder, FakeLLM(reply), threshold=threshold)
    assert result.status == "not_found"
    assert result.message == NOT_FOUND_MESSAGE


# One part per chapter (FR-15). Passages are numbered from 1 in the order of `chapters`.


@pytest.fixture
def ask(data, fake_embedder, monkeypatch):
    """Ask with a fixed reply and fixed (chapter, score from 0 to 1) search results."""

    def run(reply, *scores, **options):
        results = [
            SearchResult(f"c{ch}-{n}", ch, f"{ch}.1", "T", f"{ch}-1", "Text", score * MAX_RRF_SCORE)
            for n, (ch, score) in enumerate(scores)
        ]
        monkeypatch.setattr(
            answer, "hybrid_search_with_similarity", lambda *args, **kwargs: (results, 0.9)
        )
        llm = FakeLLM(reply)
        result = answer_question("minor frame", data, fake_embedder, llm, 0.6, **options)
        assert len(llm.calls) == 1  # never one call per chapter
        return result, llm

    return run


CLEAR = [(11, 0.94), (10, 0.49)]  # [1] is Chapter 11, [2] is Chapter 10
CLOSE = [(11, 1.0), (10, 0.93)]


def shown(result):
    """The parts as (chapter, text, cited numbers)."""
    return [(p.chapter, p.text, [c.number for c in p.citations]) for p in result.parts]


def test_one_chapter_uses_the_same_prompt_as_before(ask):
    result, llm = ask("A [1]. B [2].", (4, 1.0), (4, 0.9))
    assert shown(result) == [(4, "A [1]. B [2].", [1, 2])]
    assert result.parts[0].chapter_title == "Pulse Code Modulation Standards"
    assert result.format_fallback is False
    assert llm.calls == [(build_prompt("minor frame", result.passages), SYSTEM_PROMPT)]
    assert "Chapter order" not in llm.calls[0][0]


def test_two_chapters_in_score_order(ask):
    reply = "=== Chapter 11 ===\nA [1].\n\n=== Chapter 10 ===\nB [2]."
    result, llm = ask(reply, *CLEAR)
    assert shown(result) == [(11, "A [1].", [1]), (10, "B [2].", [2])]
    assert [part.chapter_title for part in result.parts] == [
        "Recorder Data Packet Format Standard",
        "Digital Recording Standards",
    ]
    assert result.format_fallback is False
    [(prompt, system)] = llm.calls
    assert prompt.endswith("Question: minor frame\n\nChapter order: 11, 10\n")
    assert system == SYSTEM_PROMPT + MULTI_CHAPTER_RULES


def test_close_chapters_are_in_number_order_even_if_the_model_swaps_them(ask):
    reply = "=== Chapter 11 ===\nA [1].\n=== Chapter 10 ===\nB [2]."
    result, llm = ask(reply, *CLOSE)
    assert [part.chapter for part in result.parts] == [10, 11]
    assert "Chapter order: 10, 11" in llm.calls[0][0]
    result, _ = ask(reply, *CLOSE, margin=0.01)
    assert [part.chapter for part in result.parts] == [11, 10]


def test_a_chain_of_three_chapters(ask):
    reply = "=== Chapter 4 ===\nC [3].\n=== Chapter 10 ===\nB [2].\n=== Chapter 11 ===\nA [1]."
    result, _ = ask(reply, (11, 1.0), (10, 0.93), (4, 0.86))
    assert [part.chapter for part in result.parts] == [10, 11, 4]


@pytest.mark.parametrize(
    "reply",
    [
        "=== Chapter 11 ===\nA [1].",  # the model left Chapter 10 out
        "=== Chapter 11 ===\nA [1].\n=== Chapter 10 ===\nNothing relevant.",
        "=== Chapter 11 ===\nA [1].\n=== Chapter 10 ===\nB [9].",  # 9 was not given
        "=== Chapter 11 ===\nA [1].\n=== Chapter 10 ===\nNot found in IRIG 106 [2].",
        "Here is the answer.\n=== Chapter 11 ===\nA [1].",  # uncited text before the first line
    ],
)
def test_a_chapter_that_is_not_cited_gets_no_part(ask, reply):
    result, _ = ask(reply, *CLEAR)
    assert shown(result) == [(11, "A [1].", [1])]
    assert result.format_fallback is False
    assert "Chapter 11:" not in format_answer(result)  # one part has no heading


def test_a_sentence_citing_two_chapters_stays_in_its_section(ask):
    result, _ = ask("=== Chapter 11 ===\nA [1][2].", *CLEAR)
    assert shown(result) == [(11, "A [1][2].", [1, 2])]
    assert result.format_fallback is False


@pytest.mark.parametrize(
    ("reply", "part"),
    [
        ("A [1]. B [2].", (None, "A [1]. B [2].", [1, 2])),  # no chapter lines
        ("A [1].", (11, "A [1].", [1])),
        ("A [1].\n=== Chapter 10 ===\nB [2].", (None, "A [1].\n\nB [2].", [1, 2])),
        ("=== Chapter 6 ===\nA [1].", (11, "A [1].", [1])),  # a chapter that was not given
        ("=== Chapter 10 ===\nA [1].", (11, "A [1].", [1])),  # wrong chapter for its citation
    ],
)
def test_format_not_followed_gives_one_part_and_is_counted(ask, reply, part, caplog):
    with caplog.at_level(logging.WARNING):
        result, _ = ask(reply, *CLEAR)
    assert shown(result) == [part]
    assert result.format_fallback is True
    assert "did not follow the chapter format" in caplog.text


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        ("=== Chapter 11 ===\nNot found in IRIG 106", "model_not_found"),
        ("=== Chapter 11 ===\nNot found in IRIG 106 [1].", "model_not_found"),
        ("=== Chapter 11 ===\nA.\n=== Chapter 10 ===\nB.", "no_valid_citation"),
    ],
)
def test_no_part_left_is_not_found(ask, reply, reason):
    result, _ = ask(reply, *CLEAR)
    assert (result.status, result.reason, result.parts) == ("not_found", reason, [])


def test_format_answer_shows_a_heading_per_chapter(ask):
    result, _ = ask("=== Chapter 11 ===\nA [1].\n=== Chapter 10 ===\nB [2].", *CLEAR)
    assert format_answer(result).splitlines() == [
        "Chapter 11: Recorder Data Packet Format Standard",
        "",
        "A [1].",
        "",
        "Citations:",
        "  [1] Chapter 11, Section 11.1 T, Page 11-1",
        "",
        "Chapter 10: Digital Recording Standards",
        "",
        "B [2].",
        "",
        "Citations:",
        "  [2] Chapter 10, Section 10.1 T, Page 10-1",
        "",
        "Status: answered",
    ]


# Not found


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (NOT_FOUND, True),
        ("not found in irig 106.", True),
        ('"Not found in IRIG 106"', True),
        ("  **Not found in\nIRIG 106**\n", True),
        ("Not found in IRIG 106. The passages are about recorders [1].", True),
        ("The length is 8 bits [1]. The rate is not found in IRIG 106.", False),
        ("The sync pattern was not found [1].", False),
    ],
)
def test_is_not_found_looks_at_the_start_of_the_reply(reply, expected):
    assert is_not_found(reply) is expected


@pytest.mark.parametrize("reply", [NOT_FOUND, "Sorry, this is not found in IRIG 106."])
def test_model_says_not_found(data, fake_embedder, reply):
    result = answer_question("minor frame", data, fake_embedder, FakeLLM(reply), threshold=0)
    assert (result.status, result.reason) == ("not_found", "model_not_found")
    assert result.parts == []
    assert len(result.passages) == 8  # still returned, so the user can check


@pytest.mark.parametrize("reply", ["The length is 8 bits.", "The length is 8 bits [9]."])
def test_no_valid_citation_is_not_found_with_its_own_reason(data, fake_embedder, reply, caplog):
    with caplog.at_level(logging.WARNING):
        result = answer_question("minor frame", data, fake_embedder, FakeLLM(reply), threshold=0)
    assert (result.status, result.reason) == ("not_found", "no_valid_citation")
    assert result.parts == []
    assert "no valid citation" in caplog.text


@pytest.mark.parametrize(("similarity", "status"), [(0.599, "not_found"), (0.6, "answered")])
def test_threshold(data, fake_embedder, monkeypatch, similarity, status):
    fix_search(monkeypatch, similarity)
    llm = FakeLLM()
    result = answer_question("minor frame", data, fake_embedder, llm, threshold=0.6)
    assert result.status == status
    assert result.reason == ("low_similarity" if status == "not_found" else None)
    assert len(llm.calls) == (0 if status == "not_found" else 1)


def test_no_search_results_is_not_found_without_calling_the_llm(data, fake_embedder, monkeypatch):
    fix_search(monkeypatch, similarity=None, chapters=())
    llm = FakeLLM()
    result = answer_question("minor frame", data, fake_embedder, llm, threshold=0)
    assert (result.status, result.reason, result.passages) == ("not_found", "no_results", [])
    assert llm.calls == []


# Failures


def test_llm_error_keeps_its_plain_message(data, fake_embedder):
    llm = FakeLLM(LLMError("The limit was reached. Wait a minute."))
    with pytest.raises(AnswerError, match="The limit was reached. Wait a minute.") as caught:
        answer_question("minor frame", data, fake_embedder, llm, threshold=0)
    assert isinstance(caught.value.__cause__, LLMError)


def test_embedding_error_becomes_an_answer_error(data, fake_embedder, monkeypatch):
    def fail(text):
        raise EmbeddingError("The search model stopped.")

    monkeypatch.setattr(fake_embedder, "embed_query", fail)
    with pytest.raises(AnswerError, match="The search model stopped."):
        answer_question("minor frame", data, fake_embedder, FakeLLM(), threshold=0)


def test_empty_reply_is_an_error_not_a_not_found(data, fake_embedder):
    with pytest.raises(AnswerError, match=EMPTY_REPLY_MESSAGE):
        answer_question("minor frame", data, fake_embedder, FakeLLM(" \n"), threshold=0)


# The command


@pytest.fixture
def settings(data, fake_embedder, tmp_path, monkeypatch):
    monkeypatch.setattr(answer, "get_embedder", lambda *args: fake_embedder)
    return Settings(
        _env_file=None,
        embedding_model=fake_embedder.model,
        index_dir=tmp_path / "index",
        gemini_api_key="fake-secret-key",
        not_found_threshold=0,
    )


def test_main_prints_answer_citations_and_status_but_never_the_key(settings, monkeypatch, capsys):
    monkeypatch.setattr(answer, "get_llm", lambda *args: FakeLLM("The rule is this [1]."))
    assert main(["minor", "frame", "in", "Chapter", "10"], settings) == 0
    shown = capsys.readouterr()
    assert "The rule is this [1]." in shown.out
    assert "  [1] Chapter 10, Section 10." in shown.out
    assert "Searched Chapter 10 only" in shown.out
    assert "Status: answered" in shown.out
    assert "fake-secret-key" not in shown.out + shown.err


def test_main_shows_a_plain_message_when_the_llm_fails(settings, monkeypatch, capsys):
    monkeypatch.setattr(answer, "get_llm", lambda *args: FakeLLM(LLMError("Try again later.")))
    assert main(["minor frame"], settings) == 1
    assert capsys.readouterr().out == "Try again later.\n"


def test_main_says_when_the_key_is_missing(settings, capsys):
    no_key = settings.model_copy(update={"gemini_api_key": type(settings.gemini_api_key)("")})
    assert main(["minor frame"], no_key) == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().out


def test_main_says_what_to_do_without_data_or_question(tmp_path, capsys):
    empty = Settings(_env_file=None, index_dir=tmp_path / "nothing")
    assert main(["minor frame"], empty) == 1
    assert "uv run python -m rag.ingest" in capsys.readouterr().out
    assert main([], empty) == 1
    assert "Add a question" in capsys.readouterr().out


def test_format_answer_for_not_found_names_a_missing_chapter(data, fake_embedder):
    llm = FakeLLM(NOT_FOUND)
    result = answer_question("frame in Chapter 6", data, fake_embedder, llm, threshold=0)
    shown = format_answer(result)
    assert shown.startswith(f"{NOT_FOUND_MESSAGE} Chapter 6 is not included in this assistant")
    assert "Status: not_found (model_not_found)" in shown
