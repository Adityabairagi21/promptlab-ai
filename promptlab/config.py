"""Settings from environment variables / .env. No secrets are stored in code."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SAMPLES_DIR = DATA_DIR / "samples"
load_dotenv(ROOT / ".env")


class ConfigError(ValueError):
    """A setup problem the user can fix in .env."""


def env(name: str, default: str = "") -> str:
    """A blank line in .env counts as unset."""
    return os.environ.get(name, "").strip() or default


@dataclass(frozen=True)
class ProviderSpec:
    label: str
    default_model: str
    params: tuple[str, ...]  # generation parameters that are really sent to this provider
    key_env: str = ""
    base_url: str = ""
    context_window: int = 8192


PROVIDERS: dict[str, ProviderSpec] = {
    "local": ProviderSpec("Local open-source model", "Qwen/Qwen2.5-0.5B-Instruct",
                          ("temperature", "max_tokens", "top_p", "top_k", "repetition_penalty", "seed"),
                          context_window=32768),
    "openai": ProviderSpec("OpenAI", "gpt-4o-mini",
                           ("temperature", "max_tokens", "top_p", "frequency_penalty", "presence_penalty", "seed"),
                           key_env="OPENAI_API_KEY", context_window=128_000),
    "gemini": ProviderSpec("Google Gemini", "gemini-2.5-flash", ("temperature", "max_tokens", "top_p"),
                           key_env="GEMINI_API_KEY",
                           base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                           context_window=1_048_576),
    "custom": ProviderSpec("OpenAI-compatible server", "llama3.2", ("temperature", "max_tokens", "top_p", "seed"),
                           key_env="LLM_API_KEY", base_url="http://localhost:11434/v1"),
}


def _number(name: str, default: str, kind=int):
    raw = env(name, default)
    try:
        value = kind(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, not {raw!r}.") from exc
    if value <= 0:
        raise ConfigError(f"{name} must be greater than 0.")
    return value


@dataclass(frozen=True)
class Settings:
    provider: str
    model: str
    base_url: str
    context_window: int
    max_input_tokens: int
    timeout_s: float
    api_key: str = field(repr=False, default="")  # kept out of repr() and logs

    @property
    def spec(self) -> ProviderSpec:
        return PROVIDERS[self.provider]


def load_settings() -> Settings:
    provider = env("LLM_PROVIDER", "local").lower()
    if provider not in PROVIDERS:
        raise ConfigError(f"LLM_PROVIDER={provider!r} is not supported. Use one of: {', '.join(PROVIDERS)}.")
    spec = PROVIDERS[provider]
    key = env(spec.key_env) if spec.key_env else ""
    if provider in ("openai", "gemini") and not key:
        raise ConfigError(f"{spec.label} needs {spec.key_env} in your .env file. "
                          "Set LLM_PROVIDER=local to work without a key.")
    return Settings(provider=provider, model=env("LLM_MODEL", spec.default_model),
                    base_url=env("LLM_BASE_URL", spec.base_url) if provider == "custom" else spec.base_url,
                    context_window=_number("LLM_CONTEXT_WINDOW", str(spec.context_window)),
                    max_input_tokens=_number("MAX_INPUT_TOKENS", "6000"),
                    timeout_s=_number("LLM_TIMEOUT_S", "60", float), api_key=key)
