"""Plain messages about a question: what is wrong with it, or a chapter we don't have.

(NFR-10, UI-6)
"""

from collections.abc import Collection

QUESTION_TOO_SHORT = "Your question is too short. Type at least 3 characters."
QUESTION_TOO_LONG = "Your question is too long. Shorten it to 1000 characters or fewer."
QUESTION_MISSING = "Type a question, then send it again."
CHAPTER_NOT_VALID = (
    "The chapter must be a whole number of 1 or more, such as 4. "
    "Leave it out to search all chapters."
)
QUESTION_NOT_READABLE = "The question could not be read. Check it and send it again."


def question_error_message(field: str, error_type: str) -> str:
    """Return the plain message for one problem with a question sent to `/ask`.

    `field` is the part of the request that is wrong: "text" (the question), "chapter", or "body"
    (the request as a whole). `error_type` is the name FastAPI gives the problem.

    Return this constant for each (field, error_type) pair:

    QUESTION_TOO_SHORT
        ("text", "string_too_short")       fewer than 3 characters, or only spaces
    QUESTION_TOO_LONG
        ("text", "string_too_long")        more than 1000 characters
    QUESTION_MISSING
        ("text", "missing")                no question was sent
        ("text", "string_type")            the question is not text, e.g. 5 or null
    CHAPTER_NOT_VALID
        ("chapter", "int_parsing")         text that is not a whole number, e.g. "four"
        ("chapter", "int_parsing_size")    text with far too many digits
        ("chapter", "int_from_float")      a number with a fraction, e.g. 4.5
        ("chapter", "int_type")            not a number at all, e.g. a list
        ("chapter", "finite_number")       not a real number, e.g. NaN
        ("chapter", "greater_than_equal")  0 or less
    QUESTION_NOT_READABLE
        any other pair, e.g. ("body", "json_invalid"), ("body", "missing"), or a pair
        that is not in this list. Never raise an error.

    Both values matter: "missing" means something different for "text" and for "body".
    """
    if field == "text" and error_type == "string_too_short":
        return QUESTION_TOO_SHORT
    if field == "text" and error_type == "string_too_long":
        return QUESTION_TOO_LONG
    if field == "text" and error_type in ("missing", "string_type"):
        return QUESTION_MISSING
    if field == "chapter" and error_type in (
        "int_parsing",
        "int_parsing_size",
        "int_from_float",
        "int_type",
        "finite_number",
        "greater_than_equal",
    ):
        return CHAPTER_NOT_VALID
    return QUESTION_NOT_READABLE


def join_numbers(numbers: Collection[int]) -> str:
    """In order, with "and" before the last one: "4", "4 and 9", "4, 9 and 10"."""
    words = [str(number) for number in sorted(numbers)]
    if len(words) < 2:
        return "".join(words)
    return f"{', '.join(words[:-1])} and {words[-1]}"


def unavailable_chapters_message(unavailable: Collection[int], available: Collection[int]) -> str:
    """Say which chapters asked for are not included, and what was searched instead (ADR 0012)."""
    subject = "Chapter {} is" if len(unavailable) == 1 else "Chapters {} are"
    return (
        f"{subject.format(join_numbers(unavailable))} not included in this assistant, "
        f"so all available chapters were searched: {join_numbers(available)}."
    )
