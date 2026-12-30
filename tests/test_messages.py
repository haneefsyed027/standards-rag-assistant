"""Tests for the plain messages about a question (NFR-10, UI-6)."""

import pytest

from rag.messages import (
    CHAPTER_NOT_VALID,
    QUESTION_MISSING,
    QUESTION_NOT_READABLE,
    QUESTION_TOO_LONG,
    QUESTION_TOO_SHORT,
    question_error_message,
    unavailable_chapters_message,
)


@pytest.mark.parametrize(
    ("field", "error_type", "expected"),
    [
        ("text", "string_too_short", QUESTION_TOO_SHORT),
        ("text", "string_too_long", QUESTION_TOO_LONG),
        ("text", "missing", QUESTION_MISSING),
        ("text", "string_type", QUESTION_MISSING),
        ("chapter", "int_parsing", CHAPTER_NOT_VALID),
        ("chapter", "int_parsing_size", CHAPTER_NOT_VALID),
        ("chapter", "int_from_float", CHAPTER_NOT_VALID),
        ("chapter", "int_type", CHAPTER_NOT_VALID),
        ("chapter", "finite_number", CHAPTER_NOT_VALID),
        ("chapter", "greater_than_equal", CHAPTER_NOT_VALID),
    ],
)
def test_each_known_problem_has_its_message(field, error_type, expected):
    assert question_error_message(field, error_type) == expected


@pytest.mark.parametrize(
    ("field", "error_type"),
    [
        ("body", "json_invalid"),
        ("body", "missing"),  # the whole request is empty, not only the question
        ("body", "model_attributes_type"),
        ("text", "something_new"),
        ("chapter", "something_new"),
        ("something_new", "string_too_short"),
        ("", ""),
    ],
)
def test_anything_else_gets_the_general_message(field, error_type):
    assert question_error_message(field, error_type) == QUESTION_NOT_READABLE


@pytest.mark.parametrize(
    ("unavailable", "available", "expected"),
    [
        ([7], [11, 4, 9, 10], ("Chapter 7 is", "4, 9, 10 and 11.")),
        ([7, 6], [4, 9], ("Chapters 6 and 7 are", "4 and 9.")),
        ([8, 7, 6], [4], ("Chapters 6, 7 and 8 are", "4.")),
    ],
)
def test_unavailable_chapters(unavailable, available, expected):
    start, searched = expected
    assert unavailable_chapters_message(unavailable, available) == (
        f"{start} not included in this assistant, "
        f"so all available chapters were searched: {searched}"
    )
