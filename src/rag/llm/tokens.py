"""Count tokens the way the embedding model does (FR-2, FR-12).

An embedding model reads only a limited number of tokens and ignores the rest, so chunk sizes
must be measured with that model's own tokenizer, not estimated from characters (ADR 0006).
"""

from collections.abc import Callable

from tokenizers import Tokenizer

from rag.config import REBUILD_COMMAND

TokenCounter = Callable[[str], int]


class TokenizerError(Exception):
    """Raised when the tokenizer cannot be loaded. The message is plain language (NFR-10)."""


def load_token_counter(model: str) -> TokenCounter:
    """Return a function that counts the tokens in a text, as `model` would split it.

    The first call downloads a small file from Hugging Face; later calls use the saved copy.
    The special tokens a model adds around every text are not counted.
    """
    try:
        tokenizer = Tokenizer.from_pretrained(model)
    except Exception as exc:  # the library raises many types: no network, unknown model, ...
        raise TokenizerError(
            f"Could not download the files for the search model '{model}'. Check your internet "
            f"connection and the EMBEDDING_MODEL name in .env, then run {REBUILD_COMMAND}."
        ) from exc
    tokenizer.no_truncation()  # some models cut long texts here, which would hide the real length

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return count_tokens
