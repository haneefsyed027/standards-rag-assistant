"""The evaluation set: questions with their expected answers, sections and pages (FR-9, NFR-1).

`eval/questions.csv` has one question per row. Fields that can hold several values (chapter,
source_section, page) separate them with ";". Sections and pages pair up by position:
"10.5.1;11.2.7.2" with "10-17;11-50" means section 10.5.1 on page 10-17 and section 11.2.7.2 on
page 11-50. For a multi-chapter question, the chapters are listed in the expected answer order
(FR-15). Pages are the printed page labels, as text ("4-7", "A-1"), never numbers or dates.

Later tasks add the runner, `uv run python -m rag.eval`, to this module.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

QUESTIONS_FILE = Path("eval/questions.csv")  # relative to the repo root, where commands run

COLUMNS = ("id", "chapter", "type", "question", "expected_answer", "source_section", "page")

# Question types from the evaluation plan in docs/design.md.
QUESTION_TYPES = frozenset({"lookup", "table", "multi_chapter", "names_chapter", "unanswerable"})


class EvalSetError(Exception):
    """Raised when the evaluation set cannot be read. The message says which row and what to fix."""


@dataclass(frozen=True)
class EvalQuestion:
    """One row of the evaluation set."""

    id: int
    chapters: tuple[int, ...]  # in the expected answer order
    type: str  # one of QUESTION_TYPES
    question: str
    expected_answer: str  # empty for unanswerable questions
    sections: tuple[str, ...]  # e.g. ("4.3.2",) or ("Appendix 10-A", "Appendix 11-A")
    pages: tuple[str, ...]  # printed page labels, one per section, e.g. ("4-7",)


def split_multi(value: str) -> tuple[str, ...]:
    """Split a field such as "10.5.1; 11.2.7.2" into its values, without spaces or empty parts."""
    return tuple(part.strip() for part in value.split(";") if part.strip())


def parse_row(row: dict[str, str]) -> EvalQuestion:
    """Turn one CSV row into an EvalQuestion, checking it. Raises EvalSetError saying what to fix."""
    # A short row has None at the end. Git on Windows (core.autocrlf) or Excel may save line breaks
    # inside an answer as "\r\n"; keep them as "\n", so the answer is the same on every computer.
    row = {column: (row.get(column) or "").replace("\r\n", "\n") for column in COLUMNS}
    try:
        question_id = int(row["id"])
        chapters = tuple(int(chapter) for chapter in split_multi(row["chapter"]))
    except ValueError:
        raise EvalSetError("id and chapter must be whole numbers, e.g. 4 or 10;11.") from None
    question_type = row["type"].strip()
    question = row["question"].strip()
    sections = split_multi(row["source_section"])
    pages = split_multi(row["page"])

    if question_type not in QUESTION_TYPES:
        raise EvalSetError(f"type must be one of {', '.join(sorted(QUESTION_TYPES))}.")
    if not question:
        raise EvalSetError("the question is empty.")
    if not chapters:
        raise EvalSetError("the chapter is empty.")
    if question_type == "multi_chapter" and len(chapters) < 2:
        raise EvalSetError("a multi_chapter question needs two or more chapters, e.g. 10;11.")
    if question_type != "unanswerable" and not sections:
        raise EvalSetError("source_section is empty; only unanswerable questions have no section.")
    if len(pages) != len(sections):
        raise EvalSetError("give one page per section, in the same order, separated by ';'.")

    return EvalQuestion(
        id=question_id,
        chapters=chapters,
        type=question_type,
        question=question,
        expected_answer=row["expected_answer"].strip(),
        sections=sections,
        pages=pages,
    )


def load_questions(path: Path = QUESTIONS_FILE) -> list[EvalQuestion]:
    """Read and check the evaluation set. Raises EvalSetError if a row is wrong."""
    # utf-8-sig also reads the file if Excel saved it with a byte order mark.
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = [column for column in COLUMNS if column not in (reader.fieldnames or [])]
        if missing:
            raise EvalSetError(f"{path} is missing the column(s): {', '.join(missing)}.")
        questions = []
        # Rows are counted from 1 after the header; answers can span several lines of the file.
        for number, row in enumerate(reader, start=1):
            try:
                questions.append(parse_row(row))
            except EvalSetError as exc:
                raise EvalSetError(f"{path}, question row {number}: {exc}") from None

    seen: set[int] = set()
    for question in questions:
        if question.id in seen:
            raise EvalSetError(f"{path}: question id {question.id} is used more than once.")
        seen.add(question.id)
    return questions
