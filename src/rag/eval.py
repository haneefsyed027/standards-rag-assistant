"""The evaluation set: questions with their expected answers, sections and pages (FR-9, NFR-1).

`eval/questions.csv` has one question per row. Fields that can hold several values (chapter,
source_section, page) separate them with ";". Sections and pages pair up by position:
"10.5.1;11.2.7.2" with "10-17;11-50" means section 10.5.1 on page 10-17 and section 11.2.7.2 on
page 11-50. For a multi-chapter question, the chapters are listed in the expected answer order
(FR-15). Pages are the printed page labels, as text ("4-7", "A-1"), never numbers or dates.

`uv run python -m rag.eval` scores how well each search method finds the expected sections, prints
a short table and saves the scores to a dated file in `eval/results/` (ADR 0010).
"""

import csv
import json
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib.util import find_spec
from pathlib import Path

from rag.config import REBUILD_COMMAND, Settings, get_settings
from rag.index import SearchData, check_search_data
from rag.llm import Embedder, EmbeddingError, get_embedder
from rag.retrieve import (
    TOP_K,
    SearchResult,
    available_chapters,
    choose_chapter,
    hybrid_search,
    keyword_search,
    vector_search,
)

QUESTIONS_FILE = Path("eval/questions.csv")  # relative to the repo root, where commands run
RESULTS_DIR = Path("eval/results")
HIT_AT = 5  # NFR-1: the right section must be in the top 5
LANGCHAIN_SKIPPED = (
    "LangChain comparison skipped. To include it, run `uv sync --group compare`, "
    "then run this again."
)
LANGCHAIN_UNFILTERED = (
    "Note: langchain always searches all chapters. The other methods search only one chapter "
    "when the question names it."
)

COLUMNS = ("id", "chapter", "type", "question", "expected_answer", "source_section", "page")

# Question types from the evaluation plan in docs/design.md.
# TODO (T21): add names_chapter questions, including one like "What is the sync pattern in a
# Chapter 10 packet header?", whose answer is in Chapter 11 (a known limit, ADR 0012).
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


# Scoring retrieval (ADR 0010)

# Sections inside an appendix are numbered by its letter: "B.1" or "B.1.2" in Chapter 10.
APPENDIX_PART_RE = re.compile(r"([A-Z])\.\d")

Search = Callable[[str], list[SearchResult]]  # a question in, its results out, best first


def section_matches(result: SearchResult, expected: str, chapters: Sequence[int]) -> bool:
    """True if `result` comes from the `expected` section, or from a subsection of it.

    "4.3.2.1" is inside "4.3.2", but "4.3.20" is not, and the parent "4.3" is too broad to count.
    In Chapter C, a section "X.n" is inside "Appendix C-X". The result's chapter must be one of the
    question's `chapters`, because appendix sections such as "A.1" repeat in every chapter.
    """
    section = result.section
    if section is None or result.chapter not in chapters:
        return False
    if section == expected or section.startswith(f"{expected}."):
        return True
    part = APPENDIX_PART_RE.match(section)
    return part is not None and expected == f"Appendix {result.chapter}-{part.group(1)}"


def first_rank(
    results: Sequence[SearchResult], expected: str, chapters: Sequence[int]
) -> int | None:
    """The position (1 = best) of the first result from the `expected` section, or None."""
    for rank, result in enumerate(results, start=1):
        if section_matches(result, expected, chapters):
            return rank
    return None


def question_rank(
    question: EvalQuestion, results: Sequence[SearchResult]
) -> tuple[int | None, list[int | None]]:
    """The rank at which `results` answer the question, and the rank of each expected section.

    A multi_chapter question needs every section, so its rank is where the last one appears.
    For other questions any one section is enough, so their rank is the best one.
    """
    section_ranks = [
        first_rank(results, section, question.chapters) for section in question.sections
    ]
    found = [rank for rank in section_ranks if rank is not None]
    if question.type == "multi_chapter":
        rank = max(found) if len(found) == len(section_ranks) else None
    else:
        rank = min(found, default=None)
    return rank, section_ranks


def hit_rate(ranks: Sequence[int | None], at: int = HIT_AT) -> float:
    """Share of questions answered within the top `at` results (0 for no questions)."""
    if not ranks:
        return 0.0
    return sum(rank is not None and rank <= at for rank in ranks) / len(ranks)


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    """Average of 1/rank; a question not found counts as 0 (0 for no questions)."""
    if not ranks:
        return 0.0
    return sum(1 / rank for rank in ranks if rank is not None) / len(ranks)


@dataclass(frozen=True)
class QuestionScore:
    """How one search method did on one question."""

    question: EvalQuestion
    rank: int | None
    section_ranks: list[int | None]
    top: list[SearchResult]  # the first HIT_AT results, to see what was found instead


def score_method(questions: Sequence[EvalQuestion], search: Search) -> list[QuestionScore]:
    """Run `search` on every answerable question and rank the expected sections in its results."""
    scores = []
    for question in questions:
        if question.type == "unanswerable":
            continue  # nothing to find; these are scored on the answer instead (NFR-4)
        results = search(question.question)
        rank, section_ranks = question_rank(question, results)
        scores.append(QuestionScore(question, rank, section_ranks, results[:HIT_AT]))
    return scores


def result_record(result: SearchResult) -> dict:
    """What the results file keeps of a result: where it is from and its score, never its text."""
    return {
        "chunk_id": result.chunk_id,
        "chapter": result.chapter,
        "section": result.section,
        "page_label": result.page_label,
        "score": None if result.score is None else round(result.score, 4),
    }


def build_results(scores: dict[str, list[QuestionScore]], settings: dict, when: datetime) -> dict:
    """Put the scores of each method (e.g. "vector", "keyword") in the shape of the results file."""
    summary = {
        method: {
            "questions": len(rows),
            "hits": sum(row.rank is not None and row.rank <= HIT_AT for row in rows),
            "hit_rate": round(hit_rate([row.rank for row in rows]), 4),
            "mrr": round(mean_reciprocal_rank([row.rank for row in rows]), 4),
        }
        for method, rows in scores.items()
    }
    questions = []
    by_method = list(scores.items())
    # Every method scored the same questions in the same order, so their rows line up.
    for rows in zip(*(rows for _, rows in by_method), strict=True):
        question = rows[0].question
        record = {
            "id": question.id,
            "type": question.type,
            "chapters": list(question.chapters),
            "sections": list(question.sections),
            "pages": list(question.pages),
        }
        for (method, _), row in zip(by_method, rows, strict=True):
            record[method] = {
                "rank": row.rank,
                "section_ranks": row.section_ranks,
                "top5": [result_record(result) for result in row.top],
            }
        questions.append(record)
    return {
        "date": when.isoformat(timespec="seconds"),
        "settings": settings,
        "summary": summary,
        "questions": questions,
    }


def to_json(value: object, level: int = 0) -> str:
    """JSON with one result per line: a list or object holding only plain values stays on one line.

    That keeps the file short, and a diff shows which result changed for which question.
    """
    pad, inner = "  " * level, "  " * (level + 1)
    if isinstance(value, dict) and any(isinstance(item, dict | list) for item in value.values()):
        items = [
            f"{inner}{json.dumps(key)}: {to_json(item, level + 1)}" for key, item in value.items()
        ]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    if isinstance(value, list) and any(isinstance(item, dict | list) for item in value):
        items = [f"{inner}{to_json(item, level + 1)}" for item in value]
        return "[\n" + ",\n".join(items) + f"\n{pad}]"
    return json.dumps(value, ensure_ascii=False)


def save_results(results: dict, results_dir: Path, when: datetime) -> Path:
    """Write `results` to e.g. eval/results/retrieval-2026-12-22-1430.json and return the path."""
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"retrieval-{when:%Y-%m-%d-%H%M}.json"
    path.write_text(to_json(results) + "\n", encoding="utf-8")
    return path


def format_table(results: dict) -> str:
    """A short summary for the terminal: hit rate and MRR per method, and the questions missed."""
    count = next(iter(results["summary"].values()))["questions"]
    k = results["settings"]["k"]
    lines = [
        f"Retrieval, {count} answerable questions (k={k}, target hit@{HIT_AT} >= 85%)",
        f"{'Method':<11}{'Hit@' + str(HIT_AT):<14}MRR",
    ]
    for method, row in results["summary"].items():
        hits = f"{row['hits']}/{row['questions']}  {row['hit_rate']:.0%}"
        lines.append(f"{method:<11}{hits:<14}{row['mrr']:.2f}")
    lines.append(f"Not in top {HIT_AT}:")
    for method in results["summary"]:
        missed = [
            f"Q{question['id']}"
            for question in results["questions"]
            if question[method]["rank"] is None or question[method]["rank"] > HIT_AT
        ]
        lines.append(f"  {method:<11}{', '.join(missed) or 'none'}")
    if "langchain" in results["summary"]:
        lines.append(LANGCHAIN_UNFILTERED)
    return "\n".join(lines)


def search_settings(data: SearchData, k: int) -> dict:
    """The settings that decide the scores, read from the build itself so they are never stale."""
    saved = data.collection.metadata or {}
    keys = ("embedding_model", "max_tokens", "overlap_tokens", "chunk_count", "built_at")
    return {**{key: saved.get(key) for key in keys}, "k": k, "hit_at": HIT_AT}


def langchain_installed() -> bool:
    """True if every package of the optional "compare" group is installed (see pyproject.toml)."""
    packages = ("langchain_chroma", "langchain_classic", "langchain_community", "rank_bm25")
    return all(find_spec(package) is not None for package in packages)


def run_eval(
    questions: Sequence[EvalQuestion],
    data: SearchData,
    embedder: Embedder,
    k: int = TOP_K,
    langchain_search: Search | None = None,
) -> dict:
    """Score vector, keyword and hybrid search on `questions`, and return the results.

    A question that names one chapter is searched in that chapter only, as in the app (FR-10).
    LangChain's hybrid search is scored too when `langchain_search` is given, always over all
    chapters. The results say which chapter was searched for each question (None for all).
    """
    available = available_chapters(data.collection)

    def chapter(question: str) -> int | None:
        return choose_chapter(question, available).searched_chapter

    scores = {
        "vector": score_method(
            questions, lambda q: vector_search(q, data.collection, embedder, k, chapter(q))
        ),
        "keyword": score_method(questions, lambda q: keyword_search(q, data, k, chapter(q))),
        "hybrid": score_method(
            questions, lambda q: hybrid_search(q, data, embedder, k, chapter(q))
        ),
    }
    if langchain_search is not None:
        scores["langchain"] = score_method(questions, langchain_search)
    results = build_results(scores, search_settings(data, k), datetime.now().astimezone())
    texts = {question.id: question.question for question in questions}
    for record in results["questions"]:
        record["searched_chapter"] = chapter(texts[record["id"]])
    return results


def main(settings: Settings | None = None, results_dir: Path = RESULTS_DIR) -> int:
    """Run the evaluation: print the table, save the results file. Returns the exit code."""
    settings = settings or get_settings()
    try:
        questions = load_questions()
    except EvalSetError as exc:
        print(f"The evaluation questions could not be read: {exc}")
        return 1
    data = check_search_data(settings.index_dir, settings.embedding_model)
    if data is None:
        print(
            f"The standard is not ready to search yet. Run {REBUILD_COMMAND} to prepare it, "
            "then run this again."
        )
        return 1
    try:
        embedder = get_embedder(settings.embedding_model, settings.embedding_cache_dir)
        langchain_search = None
        if langchain_installed():
            # Imported here because the packages are optional.
            from rag.compare_langchain import build_langchain_search

            langchain_search = build_langchain_search(data, embedder, settings.index_dir)
        else:
            print(LANGCHAIN_SKIPPED)
        results = run_eval(questions, data, embedder, langchain_search=langchain_search)
    except EmbeddingError as exc:
        print(exc)
        return 1
    path = save_results(results, results_dir, datetime.fromisoformat(results["date"]))
    print(format_table(results))
    print(f"Saved to {path.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
