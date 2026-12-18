"""The interface every provider implements."""
from __future__ import annotations

from abc import ABC, abstractmethod

from promptlab.schemas import GenerationParams, LLMResult, Message


class LLMError(RuntimeError):
    """A failed model call. The message is written for the user and never contains a key."""


class LLMClient(ABC):
    provider: str
    label: str
    model: str
    context_window: int
    supported_params: tuple[str, ...]

    @abstractmethod
    def complete(self, messages: list[Message], params: GenerationParams) -> LLMResult:
        """Send the messages to the model. Raises LLMError on any failure."""
