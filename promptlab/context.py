"""Keeps prompts inside the context window."""
from __future__ import annotations

from dataclasses import dataclass

from promptlab.schemas import Message
from promptlab.tokens import TokenCounter


class PromptTooLarge(ValueError):
    pass


@dataclass
class FitResult:
    messages: list[Message]
    input_tokens: int
    dropped: int  # old chat messages removed to make room


class ContextManager:
    def __init__(self, counter: TokenCounter, context_window: int, max_input_tokens: int):
        self.counter, self.window, self.max_input = counter, context_window, max_input_tokens

    def budget(self, max_output: int) -> int:
        """Input tokens available after reserving room for the answer."""
        return min(self.max_input, self.window - max_output)

    def fit(self, messages: list[Message], max_output: int, trim_history: bool = False) -> FitResult:
        """Check the size. With trim_history, drop the oldest chat turns first; the system
        message and the latest user message always stay."""
        limit = self.budget(max_output)
        if limit <= 0:
            raise PromptTooLarge(f"Maximum output ({max_output:,} tokens) leaves no room for a prompt in the "
                                 f"{self.window:,}-token context window. Lower it.")
        system = [m for m in messages if m.role == "system"]
        rest = [m for m in messages if m.role != "system"]
        dropped = 0
        while True:
            current = system + rest
            used = self.counter.count_messages(current)
            if used <= limit:
                return FitResult(current, used, dropped)
            if not trim_history or len(rest) <= 1:
                raise PromptTooLarge(f"The prompt is about {used:,} tokens; the limit is {limit:,}. Shorten the text"
                                     + (" or raise MAX_INPUT_TOKENS in .env." if limit == self.max_input else "."))
            rest = rest[1:]
            dropped += 1
            while len(rest) > 1 and rest[0].role == "assistant":  # never start with an orphaned answer
                rest = rest[1:]
                dropped += 1
