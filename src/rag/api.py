"""FastAPI entry point: `/health`, and `/ask` for answers with citations (FR-4, FR-7, FR-8)."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, StringConstraints
from starlette.exceptions import HTTPException

from rag.answer import AnswerError, AnswerResult
from rag.config import get_settings
from rag.llm import EmbeddingError, LLMError
from rag.messages import QUESTION_NOT_READABLE, question_error_message
from rag.safe_log import error_for_log
from rag.service import AnswerService, SearchNotReady
from rag.startup import PREPARING_MESSAGE, SearchSetup, Status

UNEXPECTED_ERROR_MESSAGE = (
    "Something went wrong while answering. Try again; if it keeps happening, restart the app."
)

# The web server's own log, so these lines show in the terminal without any extra setup.
logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Runs when the server starts: prepare the standard for search if needed (FR-3)."""
    settings = get_settings()
    app.state.service = AnswerService(settings)  # creates nothing slow until the first question
    app.state.setup = SearchSetup(settings)
    app.state.setup.start()  # returns quickly; a build continues in the background
    yield


app = FastAPI(title="Standards RAG Assistant", lifespan=lifespan)


class Question(BaseModel):
    # Spaces at the ends are removed first, so they don't count and are never searched.
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1000)]
    chapter: int | None = Field(
        default=None,
        ge=1,
        description="Search only this chapter. Leave it out to search all of them.",
    )


class ErrorMessage(BaseModel):
    """What `/ask` returns when something failed. The message is plain language (NFR-10)."""

    status: Literal["error"] = "error"
    message: str


def status_response(status: Status) -> JSONResponse:
    """200 when ready, otherwise 503 ("service unavailable"), with the plain message (FR-8)."""
    code = 200 if status.status == "ready" else 503
    return JSONResponse(status.model_dump(exclude_none=True), status_code=code)


def error_response(code: int, message: str, cause: BaseException) -> JSONResponse:
    """The plain message for the user. The error's own text goes to the log, without keys (NFR-7)."""
    logger.error("Question not answered (%d): %s", code, error_for_log(cause))
    return message_response(code, message)


def message_response(code: int, message: str) -> JSONResponse:
    return JSONResponse(ErrorMessage(message=message).model_dump(), status_code=code)


@app.exception_handler(RequestValidationError)
def question_not_valid(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Say what to fix, instead of FastAPI's technical reply. Only the first problem is shown."""
    problem = exc.errors()[0]
    # Where the problem is: ("body", "text"), or ("body",) or ("body", 0) for the whole request.
    place = problem["loc"]
    field = place[1] if len(place) > 1 and isinstance(place[1], str) else "body"
    return message_response(422, question_error_message(field, problem["type"]))


@app.exception_handler(HTTPException)
async def request_not_readable(request: Request, exc: HTTPException) -> Response:
    """FastAPI replies 400 when it cannot read a request at all, e.g. text that is not UTF-8."""
    if exc.status_code == 400:
        return message_response(400, QUESTION_NOT_READABLE)
    return await http_exception_handler(request, exc)  # wrong address, wrong method, ...


# Both endpoints are plain functions, not async, so FastAPI runs them in worker threads and a slow
# answer does not hold up other requests.
@app.get("/health", response_model=Status, responses={503: {"model": Status}})
def health(request: Request) -> JSONResponse:
    return status_response(request.app.state.setup.status())


@app.post(
    "/ask",
    response_model=AnswerResult,
    responses={
        400: {"model": ErrorMessage, "description": "The request could not be read"},
        422: {"model": ErrorMessage, "description": "The question or the chapter is not valid"},
        500: {"model": ErrorMessage, "description": "Unexpected error"},
        502: {"model": ErrorMessage, "description": "The answer service (LLM) failed"},
        503: {
            "model": Status | ErrorMessage,
            "description": "The standard is not ready, or the app is not set up completely",
        },
    },
)
def ask(question: Question, request: Request) -> AnswerResult | JSONResponse:
    """Answer a question from IRIG 106, with a citation for each part of the answer."""
    state = request.app.state
    try:
        return state.service.ask(question.text, question.chapter)
    except SearchNotReady:
        status = state.setup.status()
        if status.status == "ready":  # it became ready just now; don't reply "ready" to a question
            status = Status(status="preparing", message=PREPARING_MESSAGE)
        return status_response(status)
    except (LLMError, EmbeddingError) as exc:  # could not start: no key, model not downloaded, ...
        return error_response(503, str(exc), exc)
    except AnswerError as exc:  # failed while answering
        cause = exc.__cause__ or exc
        return error_response(503 if isinstance(cause, EmbeddingError) else 502, str(exc), cause)
    except Exception as exc:  # noqa: BLE001 - logged by error_response, without the stack trace
        return error_response(500, UNEXPECTED_ERROR_MESSAGE, exc)
