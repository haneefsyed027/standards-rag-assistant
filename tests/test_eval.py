"""Tests for rag.eval: reading and checking the evaluation set (FR-9, NFR-1).

Most tests use small made-up CSV files. The last group checks the real eval/questions.csv, and one
test compares it with the built search data when that exists (it is skipped otherwise).
"""

import re
from pathlib import Path

import pytest

from rag.config import get_settings
from rag.eval import (
    COLUMNS,
    QUESTIONS_FILE,
    EvalQuestion,
    EvalSetError,
    load_questions,
    split_multi,
)
from rag.index import check_search_data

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
