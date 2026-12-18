"""The API client over real HTTP against a local server, plus configuration rules."""
from __future__ import annotations

import pytest

from promptlab.config import ConfigError, Settings, load_settings
from promptlab.llm import LLMError
from promptlab.llm.openai_compat import OpenAICompatibleClient
from promptlab.schemas import GenerationParams, Message
from tests.conftest import word_counter

KEY = "sk-test-very-secret"
HI = [Message(role="user", content="one two")]


def ok(text="Hello", finish="stop", usage=True):
    body = {"id": "x", "object": "chat.completion", "created": 1, "model": "m-2026",
            "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": text}}]}
    if usage:
        body["usage"] = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
    return 200, body


def fail(status, message):
    return status, {"error": {"message": message, "type": "x"}}


def client(server, provider="custom"):
    return OpenAICompatibleClient(Settings(provider, "m", server.url, 8000, 6000, 5.0, KEY), word_counter())


def test_request_and_reported_usage(api_server):
    api_server.script = [ok()]
    r = client(api_server).complete(HI, GenerationParams(temperature=0.3, top_k=9))
    req = api_server.requests[0]
    assert req["path"] == "/v1/chat/completions" and req["auth"] == f"Bearer {KEY}"
    assert req["body"] == {"model": "m", "messages": [{"role": "user", "content": "one two"}], "temperature": 0.3,
                           "max_tokens": 256, "top_p": 1.0}
    assert r.text == "Hello" and r.model == "m-2026" and r.usage.total == 10 and r.usage.source == "reported"
    assert r.ignored_params == {"top_k": 9}


def test_missing_usage_is_labelled_estimated(api_server):
    api_server.script = [ok("a b c", usage=False)]
    u = client(api_server).complete(HI, GenerationParams()).usage
    assert u.source == "estimated" and u.output_tokens == 3


@pytest.mark.parametrize("status,text", [(401, "rejected the API key"), (403, "no access"), (404, "does not know"),
                                         (429, "Rate limit"), (400, "rejected the request"), (500, "had a problem")])
def test_errors_are_friendly_and_hide_the_key(api_server, status, text):
    api_server.script = [fail(status, f"bad key {KEY}")]
    with pytest.raises(LLMError, match=text) as e:
        client(api_server).complete(HI, GenerationParams())
    assert KEY not in str(e.value)


def test_temporary_error_is_retried(api_server):
    api_server.script = [fail(429, "slow down"), ok()]
    assert client(api_server).complete(HI, GenerationParams()).text == "Hello"
    assert len(api_server.requests) == 2


def test_renamed_token_parameter(api_server):
    api_server.script = [fail(400, "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead."), ok()]
    client(api_server).complete(HI, GenerationParams(max_tokens=50))
    body = api_server.requests[1]["body"]
    assert body["max_completion_tokens"] == 50 and "max_tokens" not in body


@pytest.mark.parametrize("reply,text", [((200, {"choices": []}), "without an answer"), (ok("", "length"), "all its output tokens"),
                                        (ok(""), "empty answer"), ((200, "not json"), "could not|without an answer")])
def test_unusable_replies(api_server, reply, text):
    api_server.script = [reply]
    with pytest.raises(LLMError, match=text):
        client(api_server).complete(HI, GenerationParams())


def test_unreachable_server():
    c = OpenAICompatibleClient(Settings("custom", "m", "http://127.0.0.1:9/v1", 8000, 6000, 1.0), word_counter())
    with pytest.raises(LLMError, match="reach the provider|in time"):
        c.complete(HI, GenerationParams())


@pytest.fixture
def clean_env(monkeypatch):
    for n in ("LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL", "LLM_CONTEXT_WINDOW", "GEMINI_API_KEY", "OPENAI_API_KEY", "MAX_INPUT_TOKENS"):
        monkeypatch.setenv(n, "")
    return monkeypatch


def test_blank_settings_use_defaults(clean_env):
    s = load_settings()
    assert s.provider == "local" and s.max_input_tokens == 6000


def test_gemini_key_only_goes_to_gemini(clean_env):
    clean_env.setenv("LLM_PROVIDER", "gemini")
    clean_env.setenv("GEMINI_API_KEY", KEY)
    clean_env.setenv("LLM_BASE_URL", "http://elsewhere")
    s = load_settings()
    assert "generativelanguage.googleapis.com" in s.base_url and KEY not in repr(s)


@pytest.mark.parametrize("name,value", [("LLM_PROVIDER", "nope"), ("LLM_PROVIDER", "openai"), ("MAX_INPUT_TOKENS", "many"),
                                        ("LLM_CONTEXT_WINDOW", "-5")])
def test_bad_settings_explain_themselves(clean_env, name, value):
    clean_env.setenv(name, value)
    with pytest.raises(ConfigError):
        load_settings()
