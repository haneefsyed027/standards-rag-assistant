"""Tests for rag.eval: the evaluation set and retrieval scoring (FR-9, NFR-1).

Most tests use small made-up CSV files and made-up search results. The last group checks the real eval/questions.csv, and one
test compares it with the built search data when that exists (it is skipped otherwise).
"""

import json
import re
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from rag.chunk import Chunk
from rag.config import get_settings
from rag.eval import (
    COLUMNS,
    LANGCHAIN_UNFILTERED,
    QUESTIONS_FILE,
    EvalQuestion,
    EvalSetError,
    QuestionScore,
    build_results,
    first_rank,
    format_table,
    hit_rate,
    load_questions,
    main,
    mean_reciprocal_rank,
    question_rank,
    run_eval,
    save_results,
    score_method,
    section_matches,
    split_multi,
)
from rag.index import build_index, check_search_data
from rag.retrieve import SearchResult

HEADER = ",".join(COLUMNS)
GOOD_ROW = '1,4,lookup,What is X?,"X is\nthe thing.",4.3.2,4-7'


def write_csv(
    tmp_path: Path, *rows: str, header: str = HEADER, encoding: str = "utf-8", newline: str = "\n"
) -> Path:
    path = tmp_path / "questions.csv"
    path.write_text("\n".join([header, *rows]) + "\n", encoding=encoding, newline=newline)
    return path


# split_multi


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("4.3.2", ("4.3.2",)),
        ("10.5.1;11.2.7.2", ("10.5.1", "11.2.7.2")),
        (" Appendix 10-A ; Appendix 11-A ", ("Appendix 10-A", "Appendix 11-A")),
        ("4-7;", ("4-7",)),  # an empty part is dropped
        ("", ()),
    ],
)
def test_split_multi(value, expected):
    assert split_multi(value) == expected


# load_questions on made-up files


def test_load_questions_reads_a_row_into_typed_fields(tmp_path):
    path = write_csv(
        tmp_path, GOOD_ROW, "2,10;11,multi_chapter,What is Y?,Y.,10.5.1;11.2.7.2,10-17;11-50"
    )

    first, second = load_questions(path)

    assert first == EvalQuestion(
        1, (4,), "lookup", "What is X?", "X is\nthe thing.", ("4.3.2",), ("4-7",)
    )
    assert second.chapters == (10, 11)
    assert second.sections == ("10.5.1", "11.2.7.2")
    assert second.pages == ("10-17", "11-50")


def test_load_questions_keeps_section_numbers_as_text(tmp_path):
    path = write_csv(tmp_path, "1,4,lookup,What is a tagged data format?,A format.,4.6,4-9")
    assert load_questions(path)[0].sections == ("4.6",)


def test_load_questions_accepts_a_byte_order_mark(tmp_path):
    # Excel adds one when it saves "CSV UTF-8"; without utf-8-sig the first column would be "\ufeffid".
    path = write_csv(tmp_path, GOOD_ROW, encoding="utf-8-sig")
    assert load_questions(path)[0].id == 1


def test_load_questions_keeps_line_breaks_in_answers_as_newline(tmp_path):
    # Git on Windows can check the file out with "\r\n" line endings, also inside answers.
    path = write_csv(tmp_path, GOOD_ROW, newline="\r\n")
    assert load_questions(path)[0].expected_answer == "X is\nthe thing."


def test_load_questions_allows_an_unanswerable_question_without_section(tmp_path):
    path = write_csv(tmp_path, "1,4,unanswerable,What is the price of a recorder?,,,")
    question = load_questions(path)[0]
    assert question.sections == ()
    assert question.pages == ()


def test_load_questions_names_missing_columns(tmp_path):
    path = write_csv(tmp_path, header="id,chapter,question,expected_answer,source_section,page")
    with pytest.raises(EvalSetError, match="missing the column.*type"):
        load_questions(path)


@pytest.mark.parametrize(
    ("row", "problem"),
    [
        ("x,4,lookup,Q?,A.,4.3.2,4-7", "whole numbers"),
        ("1,four,lookup,Q?,A.,4.3.2,4-7", "whole numbers"),
        ("1,,lookup,Q?,A.,4.3.2,4-7", "chapter is empty"),
        ("1,4,lookups,Q?,A.,4.3.2,4-7", "type must be one of"),
        ("1,4,lookup, ,A.,4.3.2,4-7", "question is empty"),
        ("1,4,multi_chapter,Q?,A.,4.3.2,4-7", "two or more chapters"),
        ("1,4,lookup,Q?,A.,,", "source_section is empty"),
        ("1,10;11,multi_chapter,Q?,A.,Appendix 10-A;Appendix 11-A,A-1", "one page per section"),
        ("1,4,lookup,Q?", "source_section is empty"),  # a short row: the missing fields are empty
    ],
)
def test_load_questions_rejects_a_wrong_row_and_says_which(tmp_path, row, problem):
    path = write_csv(tmp_path, GOOD_ROW.replace("1,", "9,", 1), row)
    with pytest.raises(EvalSetError, match=f"question row 2: .*{problem}"):
        load_questions(path)


def test_load_questions_rejects_a_repeated_id(tmp_path):
    path = write_csv(tmp_path, GOOD_ROW, GOOD_ROW)
    with pytest.raises(EvalSetError, match="id 1 is used more than once"):
        load_questions(path)


# The real evaluation set


@pytest.fixture(scope="module")
def questions() -> dict[int, EvalQuestion]:
    return {question.id: question for question in load_questions(QUESTIONS_FILE)}


def test_eval_set_has_21_numbered_questions(questions):
    assert sorted(questions) == list(range(1, 22))


def test_eval_set_pages_are_page_labels_not_dates(questions):
    # Excel turned pages such as "4-7" into dates; the conversion turned them back.
    label = re.compile(r"(\d+|[A-Z])-\d+")
    pages = [page for question in questions.values() for page in question.pages]
    assert all(label.fullmatch(page) for page in pages), pages
    assert questions[1].pages == ("4-7",)


def test_eval_set_multi_value_rows(questions):
    assert questions[4].sections == ("4.6",)
    assert questions[11].chapters == (10, 11)
    assert questions[11].sections == ("10.5.1", "11.2.7.2")
    assert questions[11].pages == ("10-17", "11-50")
    assert questions[18].chapters == (10, 11)
    assert questions[18].sections == ("Appendix 10-A", "Appendix 11-A")
    assert questions[18].pages == ("A-1", "A-1")
    assert questions[18].question == "what is absolute time"
    # Either appendix answers it, so it is a lookup, not a multi_chapter question (ADR 0010).
    assert questions[18].type == "lookup"
    assert questions[11].type == "multi_chapter"


def test_eval_set_sections_exist_in_the_built_search_data(questions):
    """Every expected section is found on its expected page in the built passages.

    This catches questions that no longer match after chunking or heading detection change.
    It reads the real data/index/ (read only) and is skipped when nothing has been built there.
    """
    data = check_search_data(Path("data/index"), get_settings().embedding_model)
    if data is None:
        pytest.skip("No search data built in data/index/; run `uv run python -m rag.ingest`.")
    built = {
        (metadata.get("section"), metadata.get("page_label"))
        for metadata in data.collection.get(include=["metadatas"])["metadatas"]
    }

    missing = [
        (question.id, section, page)
        for question in questions.values()
        for section, page in zip(question.sections, question.pages, strict=True)
        if (section, page) not in built
    ]
    assert missing == []


# Scoring retrieval: small made-up results, no built data needed (ADR 0010)


def result(section: str | None, chapter: int = 4, n: int = 0, page: str = "4-1") -> SearchResult:
    return SearchResult(f"c{chapter}-{n:04d}", chapter, section, None, page, "text", 0.5)


def question(sections, chapters=(4,), type="lookup", id=1) -> EvalQuestion:
    return EvalQuestion(
        id, tuple(chapters), type, "Q?", "A.", tuple(sections), ("4-1",) * len(sections)
    )


ALL = (4, 10, 11)


@pytest.mark.parametrize(
    ("section", "chapter", "expected", "chapters", "matches"),
    [
        ("4.3.2", 4, "4.3.2", ALL, True),  # the same section
        ("4.3.2.1", 4, "4.3.2", ALL, True),  # a subsection
        ("4.3.2.1.5", 4, "4.3.2", ALL, True),  # deeper still
        ("4.3.20", 4, "4.3.2", ALL, False),  # another section starting with the same digits
        ("4.3", 4, "4.3.2", ALL, False),  # the parent is too broad
        ("4.3.2", 4, "4.3.2", (10,), False),  # not one of the question's chapters
        (None, 4, "4.3.2", ALL, False),  # text before the first heading
        ("Appendix 10-B", 10, "Appendix 10-B", ALL, True),
        ("B.1", 10, "Appendix 10-B", ALL, True),  # inside the appendix
        ("B.1.2", 10, "Appendix 10-B", ALL, True),
        ("B.1", 11, "Appendix 10-B", ALL, False),  # Chapter 11's B.1 is in Appendix 11-B
        ("A.1", 10, "Appendix 10-B", ALL, False),  # another appendix of the same chapter
        ("B.1", 10, "B.1", ALL, True),  # an appendix subsection expected by its own number
    ],
)
def test_section_matches(section, chapter, expected, chapters, matches):
    assert section_matches(result(section, chapter), expected, chapters) is matches


def test_section_matches_appendix_subsection_by_its_chapter():
    # Chapter 10 "B.1" is inside "Appendix 10-B", and only when 10 is one of the chapters.
    assert section_matches(result("B.1", chapter=10), "Appendix 10-B", (10,))
    assert not section_matches(result("B.1", chapter=10), "Appendix 10-B", (11,))


def test_first_rank_counts_from_one_and_finds_the_first_match():
    results = [result("4.1"), result("4.3.2.1"), result("4.3.2")]
    assert first_rank(results, "4.3.2", (4,)) == 2
    assert first_rank(results, "4.9", (4,)) is None
    assert first_rank([], "4.3.2", (4,)) is None


def test_question_rank_lookup_needs_any_section():
    results = [result("10.1", 10), result("Appendix 11-A", 11), result("A.3", 10)]
    q = question(["Appendix 10-A", "Appendix 11-A"], chapters=(10, 11))
    assert question_rank(q, results) == (2, [3, 2])


def test_question_rank_multi_chapter_needs_every_section():
    results = [result("10.5.1", 10), result("10.2", 10), result("11.2.7.2", 11)]
    q = question(["10.5.1", "11.2.7.2"], chapters=(10, 11), type="multi_chapter")
    assert question_rank(q, results) == (3, [1, 3])  # answered once the last one appears


def test_question_rank_multi_chapter_with_a_section_missing_is_not_found():
    q = question(["10.5.1", "11.2.7.2"], chapters=(10, 11), type="multi_chapter")
    assert question_rank(q, [result("10.5.1", 10)]) == (None, [1, None])


def test_hit_rate():
    assert hit_rate([1, 5, 6, None]) == 0.5
    assert hit_rate([1, 2], at=1) == 0.5
    assert hit_rate([]) == 0.0


def test_mean_reciprocal_rank():
    assert mean_reciprocal_rank([1, 2, 4, None]) == pytest.approx((1 + 0.5 + 0.25 + 0) / 4)
    assert mean_reciprocal_rank([None]) == 0.0
    assert mean_reciprocal_rank([]) == 0.0


def test_score_method_skips_unanswerable_and_keeps_the_top_five():
    questions = [
        question(["4.3.2"], id=1),
        EvalQuestion(2, (4,), "unanswerable", "Q?", "", (), ()),
    ]
    found = [result("4.1", n=n) for n in range(7)] + [result("4.3.2", n=7)]
    asked = []

    def search(text):
        asked.append(text)
        return found

    scores = score_method(questions, search)
    assert len(asked) == 1  # the unanswerable question is not searched
    assert [(s.question.id, s.rank, s.section_ranks) for s in scores] == [(1, 8, [8])]
    assert scores[0].top == found[:5]


WHEN = datetime(2026, 12, 22, 14, 30, 5)
SETTINGS = {"embedding_model": "fake/embedder", "k": 20, "hit_at": 5}


def sample_results() -> dict:
    q = question(["4.3.2"], id=7)
    scores = {
        "vector": [QuestionScore(q, 2, [2], [result("4.1"), result("4.3.2", n=1, page="4-7")])],
        "keyword": [QuestionScore(q, None, [None], [result("4.1")])],
    }
    return build_results(scores, SETTINGS, WHEN)


def test_build_results_has_summary_and_a_row_per_question():
    results = sample_results()
    assert results["date"] == "2026-12-22T14:30:05"
    assert results["settings"] == SETTINGS
    assert results["summary"] == {
        "vector": {"questions": 1, "hits": 1, "hit_rate": 1.0, "mrr": 0.5},
        "keyword": {"questions": 1, "hits": 0, "hit_rate": 0.0, "mrr": 0.0},
    }
    (row,) = results["questions"]
    assert row["id"] == 7
    assert row["sections"] == ["4.3.2"]
    assert row["vector"]["rank"] == 2
    assert row["vector"]["top5"][1] == {
        "chunk_id": "c4-0001",
        "chapter": 4,
        "section": "4.3.2",
        "page_label": "4-7",
        "score": 0.5,
    }
    assert row["keyword"]["rank"] is None


def test_save_results_writes_a_dated_file_without_passage_text(tmp_path):
    path = save_results(sample_results(), tmp_path / "results", WHEN)

    assert path.name == "retrieval-2026-12-22-1430.json"
    content = path.read_text(encoding="utf-8")
    assert json.loads(content) == sample_results()
    assert '"text"' not in content  # passages are never saved
    # One result per line, so a diff shows which result changed.
    assert (
        '{"chunk_id": "c4-0001", "chapter": 4, "section": "4.3.2", "page_label": "4-7", ' in content
    )


def test_format_table_shows_scores_and_misses():
    table = format_table(sample_results())
    assert "vector     1/1  100%     0.50" in table
    assert "keyword    0/1  0%       0.00" in table
    assert "keyword    Q7" in table
    assert "vector     none" in table


@pytest.fixture
def built(tmp_path, fake_embedder):
    """Two made-up chunks, built into a temporary folder."""
    chunks = [
        Chunk(f"c4-{n:04d}", "chapter04.pdf", 4, section, "Title", n, f"4-{n + 1}", text)
        for n, (section, text) in enumerate([("4.1", "sync pattern"), ("4.2", "download port")])
    ]
    build_index(chunks, fake_embedder, tmp_path / "built")
    return check_search_data(tmp_path / "built", fake_embedder.model)


def test_run_eval_scores_vector_keyword_and_hybrid(built, fake_embedder):
    results = run_eval([question(["4.2"])], built, fake_embedder)

    assert list(results["summary"]) == ["vector", "keyword", "hybrid"]
    (row,) = results["questions"]
    assert len(row["hybrid"]["top5"]) == 2
    assert row["hybrid"]["rank"] in (1, 2)
    assert "hybrid " in format_table(results)


def test_run_eval_adds_langchain_only_when_given(built, fake_embedder):
    def search(text):
        return [replace(result("4.2"), score=None)]  # LangChain gives no scores

    results = run_eval([question(["4.2"])], built, fake_embedder, langchain_search=search)

    assert list(results["summary"]) == ["vector", "keyword", "hybrid", "langchain"]
    assert results["questions"][0]["langchain"]["top5"][0]["score"] is None
    assert "langchain  1/1" in format_table(results)
    assert LANGCHAIN_UNFILTERED in format_table(results)


def test_run_eval_searches_only_the_chapter_a_question_names(tmp_path, fake_embedder):
    chunks = [
        Chunk(f"c{ch}-0001", f"{ch}.pdf", ch, f"{ch}.1", None, 1, f"{ch}-1", "sync pattern")
        for ch in (4, 10)
    ]
    build_index(chunks, fake_embedder, tmp_path)
    data = check_search_data(tmp_path, fake_embedder.model)
    named = replace(question(["4.1"], id=1), question="sync pattern in Chapter 4")
    plain = replace(question(["4.1"], id=2), question="sync pattern")

    results = run_eval([named, plain], data, fake_embedder)

    first, second = results["questions"]
    assert (first["searched_chapter"], second["searched_chapter"]) == (4, None)
    for method in ("vector", "keyword", "hybrid"):
        assert {row["chapter"] for row in first[method]["top5"]} == {4}
        assert {row["chapter"] for row in second[method]["top5"]} == {4, 10}
    assert LANGCHAIN_UNFILTERED not in format_table(results)


def test_main_skips_langchain_with_a_plain_note(
    built, fake_embedder, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr("rag.eval.langchain_installed", lambda: False)
    monkeypatch.setattr("rag.eval.check_search_data", lambda *args: built)
    monkeypatch.setattr("rag.eval.get_embedder", lambda *args: fake_embedder)

    assert main(results_dir=tmp_path / "results") == 0

    out = capsys.readouterr().out
    assert "LangChain comparison skipped. To include it, run `uv sync --group compare`" in out
    (path,) = (tmp_path / "results").iterdir()
    summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
    assert list(summary) == ["vector", "keyword", "hybrid"]


def test_main_says_what_to_run_when_nothing_is_built(tmp_path, capsys):
    # conftest points INDEX_DIR at an empty temporary folder.
    code = main(results_dir=tmp_path / "results")

    out = capsys.readouterr().out
    assert code == 1
    assert "not ready to search yet" in out
    assert "uv run python -m rag.ingest" in out
    assert "Traceback" not in out
    assert not (tmp_path / "results").exists()


def test_main_reports_a_broken_eval_set_plainly(tmp_path, monkeypatch, capsys):
    path = write_csv(tmp_path, "1,4,guess,Q?,A.,4.3.2,4-7")
    monkeypatch.setattr("rag.eval.load_questions", lambda: load_questions(path))

    assert main(results_dir=tmp_path / "results") == 1
    assert "question row 1: type must be one of" in capsys.readouterr().out
