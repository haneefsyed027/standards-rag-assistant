import pytest

from rag.llm import GeminiLLM, LLMError, get_llm


def test_get_llm_returns_gemini():
    llm = get_llm("gemini", model="gemini-test", api_key="fake-key")
    assert isinstance(llm, GeminiLLM)
    assert llm.model == "gemini-test"


def test_get_llm_ignores_case_and_spaces():
    assert isinstance(get_llm(" Gemini ", model="m", api_key="fake-key"), GeminiLLM)


def test_get_llm_unknown_provider_lists_valid_names():
    with pytest.raises(LLMError, match="Use one of: gemini"):
        get_llm("nope", model="m", api_key="fake-key")
