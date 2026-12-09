"""FastAPI entry point. Week 1: a health check and a stub /ask endpoint."""

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Standards RAG Assistant")


class Question(BaseModel):
    text: str = Field(min_length=3, max_length=1000)


class Answer(BaseModel):
    answer: str
    citations: list[str] = []


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=Answer)
def ask(question: Question) -> Answer:
    # TODO (week 2): replace with retrieval + LLM call
    return Answer(answer="Not implemented yet.", citations=[])
