# PromptLab AI

A laboratory for learning how language models work and how prompts change their answers. It runs every experiment on a real model, with no API key required.

![Prompt comparison](docs/screenshots/compare.png)

## Start

You need Python 3.12 or newer, about 3 GB of free memory, and internet for the first run.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

On macOS or Linux, use `source .venv/bin/activate` and `cp`. The first prompt downloads Qwen2.5-0.5B-Instruct (about 1 GB). After that, set `HF_HUB_OFFLINE=1` in `.env` to work offline.

On Linux, install the smaller CPU build of PyTorch first: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Use an API instead

Set these in `.env` and restart the app.

| Provider | Settings |
|---|---|
| OpenAI | `LLM_PROVIDER=openai`, `OPENAI_API_KEY=...` |
| Google Gemini | `LLM_PROVIDER=gemini`, `GEMINI_API_KEY=...` |
| Ollama or another compatible server | `LLM_PROVIDER=custom`, `LLM_BASE_URL=...`, `LLM_MODEL=...` |

Change the model with `LLM_MODEL`. The API client is tested over HTTP against a local test server. It has not been run against the paid services.

## What is inside

| Page | What you can do |
|---|---|
| AI chat | Talk to the model and change its instructions and parameters |
| Prompt comparison | Run one task with four techniques and compare answers, tokens and latency |
| Temperature playground | Run one prompt under up to four settings |
| Token explorer | See how text is split and how much of the context window it uses |
| Zero-shot, Few-shot, Contextual, Structured | Practise each technique on its own |
| System instructions | Five preset personalities, plus your own |
| Transformer fundamentals | Diagrams, real attention weights and real next-token probabilities |
| Demo experiments | Six recorded experiments that need no model |
| Experiment history | Search, rate, annotate and export every run |

## Tests

```
python -m pytest                  # everything, including the real local model
python -m pytest -m "not model"   # about 20 seconds, no model needed
```

To check by hand: open Prompt comparison, run the example, then find the same runs in Experiment history and export them.

## Repeat the demo experiments

```
python -m scripts.run_demo_experiments
```

This overwrites `data/samples/` with new results from the model in `.env`. Seeds are fixed for providers that support them. Latency always varies.

## Documents

- [Experiment report](docs/EXPERIMENT_REPORT.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Screenshots](docs/SCREENSHOTS.md)
- [Sample experiment dataset](data/samples/sample_experiments.csv)

## Limitations

- The default model has 0.5 billion parameters. It is fast enough for a laptop but often wrong, which makes prompt effects easy to see. Larger models behave differently.
- Automatic scores check words and layout. They cannot judge truth or writing quality, so the app also takes your own ratings.
- The app is built for one person on one computer. Experiment history has no user accounts.

The Qwen2.5-0.5B-Instruct model is published by Alibaba Cloud under the Apache 2.0 licence and is downloaded separately.
