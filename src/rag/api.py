"""FastAPI entry point: a health check and, until retrieval is built, a stub /ask endpoint."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rag.config import get_settings
from rag.startup import SearchSetup, Status


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Runs when the server starts: prepare the standard for search if needed (FR-3)."""
    app.state.setup = SearchSetup(get_settings())
    app.state.setup.start()  # returns quickly; a build continues in the background
    yield


app = FastAPI(title="Standards RAG Assistant", lifespan=lifespan)


class Question(BaseModel):
    text: str = Field(min_length=3, max_length=1000)


class Answer(BaseModel):
    answer: str
    citations: list[str] = []


def status_response(status: Status) -> JSONResponse:
    """200 when ready, otherwise 503 ("service unavailable"), with the plain message (FR-8)."""
    code = 200 if status.status == "ready" else 503
    return JSONResponse(status.model_dump(exclude_none=True), status_code=code)


# Both endpoints are plain functions, not async, so FastAPI runs them in worker threads and the
# short check of the search data does not hold up other requests.
@app.get("/health", response_model=Status, responses={503: {"model": Status}})
def health(request: Request) -> JSONResponse:
    return status_response(request.app.state.setup.status())


@app.post("/ask", response_model=Answer, responses={503: {"model": Status}})
def ask(question: Question, request: Request) -> Answer | JSONResponse:
    status = request.app.state.setup.status()
    if status.status != "ready":
        return status_response(status)
    # TODO (week 2): replace with retrieval + LLM call
    return Answer(answer="Not implemented yet.", citations=[])
