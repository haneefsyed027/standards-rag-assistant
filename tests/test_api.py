"""Tests for the API while the standard is ready, being prepared, or cannot be prepared (FR-8)."""

import pytest
from fastapi.testclient import TestClient

from rag.api import app
from rag.startup import Status

QUESTION = {"text": "What is a minor frame?"}


@pytest.fixture
def client():
    with TestClient(app) as client:  # "with" runs the startup code
        yield client


def show(monkeypatch, **fields):
    monkeypatch.setattr(app.state.setup, "status", lambda: Status(**fields))


def test_ready(client, monkeypatch):
    show(monkeypatch, status="ready", message="Ready to answer questions.")

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "message": "Ready to answer questions."}
    assert client.post("/ask", json=QUESTION).status_code == 200


def test_not_ready_gives_503_with_the_same_message_from_both(client, monkeypatch):
    body = {"status": "preparing", "message": "Please wait.", "done": 300, "total": 789}
    show(monkeypatch, **body)

    for response in (client.get("/health"), client.post("/ask", json=QUESTION)):
        assert response.status_code == 503
        assert response.json() == body


def test_starting_without_pdfs_says_where_to_download_them(client):
    body = client.get("/health").json()
    assert body["status"] == "pdfs_missing"
    assert "https://www.trmc.osd.mil/wiki/x/V6H9Ew" in body["message"]


def test_ask_rejects_empty_question_even_when_not_ready(client):
    assert client.post("/ask", json={"text": ""}).status_code == 422
