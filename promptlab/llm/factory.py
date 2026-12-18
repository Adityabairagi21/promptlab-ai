from __future__ import annotations

from promptlab.config import Settings
from promptlab.llm.base import LLMClient
from promptlab.tokens import TokenCounter, tiktoken_counter


def create_client(settings: Settings) -> tuple[LLMClient, TokenCounter]:
    """The model client and the tokenizer that matches it."""
    if settings.provider == "local":
        from promptlab.llm.local import LocalTransformerClient
        client = LocalTransformerClient(settings.model, settings.context_window)
        return client, TokenCounter.for_local(client)
    from promptlab.llm.openai_compat import OpenAICompatibleClient
    counter = tiktoken_counter(settings.model, exact=settings.provider == "openai")
    return OpenAICompatibleClient(settings, counter), counter
