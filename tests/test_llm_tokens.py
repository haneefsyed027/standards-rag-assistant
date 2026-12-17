"""Tests for rag.llm.tokens. The tokenizer is a tiny one built here; nothing is downloaded."""

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from rag.llm import tokens
from rag.llm.tokens import TokenizerError, load_token_counter


class FakeHub:
    """Stands in for the Tokenizer class: from_pretrained returns `result` or raises it."""

    def __init__(self, result):
        self.result = result

    def from_pretrained(self, model):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_counts_all_tokens_without_special_tokens_or_truncation(monkeypatch):
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[CLS]": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(single="[CLS] $A", special_tokens=[("[CLS]", 1)])
    tokenizer.enable_truncation(3)
    monkeypatch.setattr(tokens, "Tokenizer", FakeHub(tokenizer))

    count_tokens = load_token_counter("any-model")

    assert count_tokens("") == 0
    assert count_tokens("one two three four five") == 5


def test_failed_download_gives_a_plain_message(monkeypatch):
    monkeypatch.setattr(tokens, "Tokenizer", FakeHub(OSError("HTTP 404 internal detail")))

    with pytest.raises(TokenizerError) as error:
        load_token_counter("some/model")

    message = str(error.value)
    assert "some/model" in message
    assert "internet connection" in message
    assert "404" not in message
