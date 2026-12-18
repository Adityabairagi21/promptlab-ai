"""Tokenizers. Each counter says whether its counts are exact for the selected model."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from promptlab.schemas import Message


@dataclass
class TokenPiece:
    id: int
    text: str


class TokenCounter:
    def __init__(self, name: str, exact: bool, encode: Callable[[str], list[int]] | None,
                 decode: Callable[[int], str] | None = None, chat: Callable[[list[Message]], int] | None = None):
        self.name, self.exact = name, exact
        self._encode, self._decode, self._chat = encode, decode, chat

    @property
    def real(self) -> bool:
        """False when no tokenizer could be loaded and counts are only characters / 4."""
        return self._encode is not None

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._encode(text)) if self._encode else math.ceil(len(text) / 4)

    def count_messages(self, messages: list[Message]) -> int:
        if self._chat:
            return self._chat(messages)
        # about 4 tokens of role markers per message plus 3 that start the reply
        return sum(self.count(m.content) + 4 for m in messages) + 3

    def pieces(self, text: str) -> list[TokenPiece]:
        if not self._encode or not self._decode:
            return []
        return [TokenPiece(i, self._decode(i)) for i in self._encode(text)]

    @classmethod
    def for_local(cls, client) -> "TokenCounter":
        return cls(client.model.split("/")[-1], True,
                   encode=lambda t: client.tokenizer(t, add_special_tokens=False)["input_ids"],
                   decode=lambda i: client.tokenizer.decode([i]), chat=lambda m: len(client.encode_chat(m)))


@lru_cache(maxsize=8)
def _encoding(name: str):
    import tiktoken
    return tiktoken.get_encoding(name)


def encoding_counter(name: str, exact: bool = False) -> TokenCounter:
    """A tiktoken encoding; falls back to characters / 4 if its file cannot be downloaded."""
    try:
        enc = _encoding(name)
    except Exception:  # offline on the first use
        return TokenCounter("characters / 4 (rough estimate)", False, None)
    return TokenCounter(name, exact, encode=lambda t: enc.encode(t, disallowed_special=()),
                        decode=lambda i: enc.decode_single_token_bytes(i).decode("utf-8", errors="replace"))


def tiktoken_counter(model: str, exact: bool) -> TokenCounter:
    """`exact` is True only for OpenAI models. Others use a GPT tokenizer as an estimate."""
    import tiktoken
    try:
        name = tiktoken.encoding_name_for_model(model)
    except KeyError:
        name, exact = "o200k_base", False
    return encoding_counter(name, exact)
