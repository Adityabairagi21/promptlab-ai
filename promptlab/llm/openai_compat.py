"""OpenAI, Gemini (through its OpenAI-compatible endpoint) and compatible servers."""
from __future__ import annotations

import time

import openai

from promptlab.config import Settings
from promptlab.llm.base import LLMClient, LLMError
from promptlab.schemas import GenerationParams, LLMResult, Message, Usage
from promptlab.tokens import TokenCounter


class OpenAICompatibleClient(LLMClient):
    def __init__(self, settings: Settings, counter: TokenCounter):
        self.provider, self.model = settings.provider, settings.model
        self.label = settings.spec.label
        self.context_window = settings.context_window
        self.supported_params = settings.spec.params
        self._key = settings.api_key
        self._counter = counter
        # the SDK itself retries timeouts, 429 and 5xx twice with exponential backoff
        self._api = openai.OpenAI(api_key=settings.api_key or "not-needed", base_url=settings.base_url or None,
                                  timeout=settings.timeout_s, max_retries=2)

    def complete(self, messages: list[Message], params: GenerationParams) -> LLMResult:
        sent, ignored = params.split(self.supported_params)
        body = {"model": self.model, "messages": [m.model_dump() for m in messages], **sent}
        start = time.perf_counter()
        resp = self._send(body)
        latency = time.perf_counter() - start
        choice = resp.choices[0] if getattr(resp, "choices", None) else None
        if choice is None or choice.message is None:
            raise LLMError("The provider returned a response without an answer. Try again.")
        text = (choice.message.content or "").strip()
        finish = choice.finish_reason or "stop"
        if not text:
            if finish == "length":
                raise LLMError("The model used all its output tokens before writing an answer. "
                               "Increase the maximum output tokens.")
            raise LLMError("The model returned an empty answer. It may have declined the request.")
        if resp.usage:
            usage = Usage(input_tokens=resp.usage.prompt_tokens or 0,
                          output_tokens=resp.usage.completion_tokens or 0, source="reported")
        else:
            usage = Usage(input_tokens=self._counter.count_messages(messages),
                          output_tokens=self._counter.count(text), source="estimated")
        return LLMResult(text=text, provider=self.provider, model=resp.model or self.model, usage=usage,
                         latency_s=round(latency, 3), finish_reason=finish, sent_params=sent, ignored_params=ignored)

    def _send(self, body: dict):
        try:
            try:
                return self._api.chat.completions.create(**body)
            except openai.BadRequestError as exc:
                # newer OpenAI models renamed this parameter
                if "max_completion_tokens" in str(exc) and "max_tokens" in body:
                    body = {**body, "max_completion_tokens": body["max_tokens"]}
                    del body["max_tokens"]
                    return self._api.chat.completions.create(**body)
                raise
        except openai.AuthenticationError as exc:
            raise LLMError("The provider rejected the API key. Check it in your .env file.") from exc
        except openai.PermissionDeniedError as exc:
            raise LLMError("This API key has no access to the selected model.") from exc
        except openai.NotFoundError as exc:
            raise LLMError(f"The provider does not know the model {self.model}. Check LLM_MODEL in .env.") from exc
        except openai.RateLimitError as exc:
            raise LLMError("Rate limit or quota reached. Wait a minute, or check your plan with the provider.") from exc
        except openai.APITimeoutError as exc:
            raise LLMError("The provider did not answer in time. Try again or ask for fewer output tokens.") from exc
        except openai.APIConnectionError as exc:
            raise LLMError("Could not reach the provider. Check the internet connection and LLM_BASE_URL.") from exc
        except openai.BadRequestError as exc:
            raise LLMError(f"The provider rejected the request: {self._redact(str(exc))[:300]}") from exc
        except openai.APIStatusError as exc:
            raise LLMError(f"The provider had a problem (HTTP {exc.status_code}). Try again shortly.") from exc
        except (openai.OpenAIError, ValueError) as exc:
            raise LLMError("The provider's response could not be read. Try again.") from exc

    def _redact(self, text: str) -> str:
        return text.replace(self._key, "[key hidden]") if self._key else text
