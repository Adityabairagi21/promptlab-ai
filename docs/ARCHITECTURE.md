# Architecture

The interface never talks to a model directly. Every page builds messages and hands them to one service class, `PromptLab`, which checks, runs and records each call.

```mermaid
flowchart LR
    UI["ui/views<br>Streamlit pages"] --> P["prompts.py<br>structured.py<br>build messages"]
    UI --> L["lab.py<br>PromptLab service"]
    L --> C["context.py<br>size check"]
    C --> T["tokens.py<br>tokenizers"]
    L --> M{"LLMClient"}
    M --> Q["llm/local.py<br>Qwen2.5 on this computer"]
    M --> A["llm/openai_compat.py<br>OpenAI, Gemini, others"]
    L --> E["evaluation.py<br>heuristic scores"]
    L --> H["history.py<br>SQLite, CSV"]
```

## What happens in one run

1. A page collects the input and calls a builder such as `few_shot()`. The builder returns the exact list of messages.
2. `ContextManager.fit()` counts the tokens and reserves room for the answer. Chat drops its oldest turns when full. Other pages refuse an oversized prompt with an explanation.
3. The selected `LLMClient` sends only the parameters its provider supports. It returns the text, token usage, latency, and the parameters it did not use.
4. The call is saved as an `Experiment`. A failed call raises `LLMError` and is not saved.

## Modules

| File | Responsibility |
|---|---|
| `promptlab/config.py` | Reads `.env`, lists providers and their supported parameters |
| `promptlab/schemas.py` | Pydantic types: messages, parameters, results, experiments |
| `promptlab/prompts.py` | One builder per prompting technique |
| `promptlab/structured.py` | Format instructions, JSON extraction, Pydantic validation, table and template checks |
| `promptlab/tokens.py` | Tokenizers, each marked exact or estimated |
| `promptlab/context.py` | Context-window budget and chat trimming |
| `promptlab/llm/` | The `LLMClient` interface and its two implementations |
| `promptlab/evaluation.py` | Automatic, heuristic measurements |
| `promptlab/sampling.py` | Softmax with temperature and top-p, used for teaching |
| `promptlab/history.py` | Experiment storage and CSV export |
| `promptlab/lab.py` | The service layer that joins all of the above |
| `ui/` | Pages, charts, theme and shared components |

## Design decisions

**A real local model is the default.** The project has to work without an API key, and a mock would not be an LLM application. Qwen2.5-0.5B-Instruct is small enough for a laptop CPU. Its weights are open, so the app can also show real attention weights and next-token probabilities, which an API does not expose.

**Parameters are never shown if they do nothing.** Each provider declares what it supports, and the interface builds its controls from that list. For the local model every sampling setting is passed explicitly, because the model's bundled configuration would otherwise apply its own top-k, top-p and repetition penalty without telling the user.

**Token counts carry their source.** Usage is "reported" when the model or provider counted it and "estimated" otherwise.

**Scores can be missing.** Accuracy needs reference facts and completeness needs required points. Without them the value is "not measured", not zero and not a guess.

**Secrets stay in `.env`.** The key is excluded from the settings' printed form, removed from error messages, and sent only to the provider it belongs to.

## Adding a provider

For an OpenAI-compatible API, add a `ProviderSpec` to `PROVIDERS` in `config.py`. For anything else, subclass `LLMClient`, implement `complete()`, and return it from `llm/factory.py`.
