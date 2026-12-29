from pathlib import Path

import pytest
from pydantic import ValidationError

from rag.config import Settings

ENV_NAMES = ("LLM_PROVIDER", "LLM_MODEL", "GEMINI_API_KEY", "EMBEDDING_MODEL", "RAW_DIR")


def test_defaults_match_env_example(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=None)  # ignore the developer's real .env
    assert settings.llm_provider == "gemini"
    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.gemini_api_key.get_secret_value() == ""


def test_reads_environment_variables(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "other")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("EMBEDDING_MODEL", "other/model")
    settings = Settings(_env_file=None)
    assert settings.embedding_model == "other/model"
    assert settings.llm_provider == "other"
    assert settings.llm_model == "some-model"
    assert settings.gemini_api_key.get_secret_value() == "fake-key"


def test_key_is_hidden_when_printed(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    settings = Settings(_env_file=None)
    assert "fake-key" not in repr(settings)
    assert "fake-key" not in str(settings)


def test_not_found_threshold_default_override_and_limits(monkeypatch):
    monkeypatch.delenv("NOT_FOUND_THRESHOLD", raising=False)
    assert Settings(_env_file=None).not_found_threshold == 0.60
    monkeypatch.setenv("NOT_FOUND_THRESHOLD", "0.7")
    assert Settings(_env_file=None).not_found_threshold == 0.7
    monkeypatch.setenv("NOT_FOUND_THRESHOLD", "60")  # a percentage by mistake
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_multi_chapter_margin_default_override_and_limits(monkeypatch):
    monkeypatch.delenv("MULTI_CHAPTER_MARGIN", raising=False)
    assert Settings(_env_file=None).multi_chapter_margin == 0.10
    monkeypatch.setenv("MULTI_CHAPTER_MARGIN", "0.2")
    assert Settings(_env_file=None).multi_chapter_margin == 0.2
    monkeypatch.setenv("MULTI_CHAPTER_MARGIN", "10")  # a percentage by mistake
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_llm_timeout_default_override_and_limits(monkeypatch):
    monkeypatch.delenv("LLM_TIMEOUT_SECONDS", raising=False)
    assert Settings(_env_file=None).llm_timeout_seconds == 30
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "60")
    assert Settings(_env_file=None).llm_timeout_seconds == 60
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "5")  # Gemini refuses less than 10
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_raw_dir_default_and_override(monkeypatch):
    monkeypatch.delenv("RAW_DIR", raising=False)
    assert Settings(_env_file=None).raw_dir == Path("data/raw")
    monkeypatch.setenv("RAW_DIR", "other/pdfs")
    assert Settings(_env_file=None).raw_dir == Path("other/pdfs")


def test_index_and_model_folders_default_and_override(monkeypatch):
    monkeypatch.delenv("INDEX_DIR", raising=False)
    monkeypatch.delenv("EMBEDDING_CACHE_DIR", raising=False)
    settings = Settings(_env_file=None)
    assert settings.index_dir == Path("data/index")
    assert settings.embedding_cache_dir == Path("data/models")
    monkeypatch.setenv("INDEX_DIR", "other/index")
    monkeypatch.setenv("EMBEDDING_CACHE_DIR", "other/models")
    settings = Settings(_env_file=None)
    assert settings.index_dir == Path("other/index")
    assert settings.embedding_cache_dir == Path("other/models")
