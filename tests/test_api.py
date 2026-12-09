from fastapi.testclient import TestClient

from rag.api import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_rejects_empty_question():
    assert client.post("/ask", json={"text": ""}).status_code == 422
