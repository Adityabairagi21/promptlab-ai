"""Integration tests on the real local model. Skip them with: pytest -m "not model" """
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from promptlab import prompts
from promptlab.config import PROVIDERS, ROOT
from promptlab.llm import LLMError
from promptlab.llm.local import LocalTransformerClient
from promptlab.sampling import probabilities
from promptlab.schemas import GenerationParams
from promptlab.tokens import TokenCounter

pytestmark = pytest.mark.model
MSGS = prompts.zero_shot("Name one primary colour.")


@pytest.fixture(scope="module")
def client():
    spec = PROVIDERS["local"]
    c = LocalTransformerClient(spec.default_model, spec.context_window)
    try:
        c.tokenizer, c._load()
    except LLMError as exc:
        pytest.skip(str(exc))
    return c


def test_generates_and_reports_exact_tokens(client):
    r = client.complete(MSGS, GenerationParams(temperature=0, max_tokens=20, seed=1))
    assert r.text and r.usage.input_tokens == TokenCounter.for_local(client).count_messages(MSGS)
    assert 0 < r.usage.output_tokens <= 20 and "seed" in r.ignored_params


def test_greedy_and_seeded_runs_repeat(client):
    cold, hot = GenerationParams(temperature=0, max_tokens=12), GenerationParams(temperature=1.5, max_tokens=12, seed=4)
    assert client.complete(MSGS, cold).text == client.complete(MSGS, cold).text
    assert client.complete(MSGS, hot).text == client.complete(MSGS, hot).text
    assert len({client.complete(MSGS, hot.model_copy(update={"seed": s})).text for s in range(4)}) > 1


def test_output_limit_is_reported(client):
    assert client.complete(prompts.zero_shot("Write a long story."), GenerationParams(temperature=0, max_tokens=5)).truncated


def test_attention_is_causal_and_normalised(client):
    w = client.attention("The cat sat down")["weights"]
    assert np.allclose(w.sum(-1), 1, atol=1e-3) and np.allclose(np.triu(w, 1), 0, atol=1e-6)


def test_next_token_knows_paris(client):
    name, logits = client.next_logits("The capital of France is")
    assert name(int(logits.argmax())).strip() == "Paris" and abs(probabilities(logits).sum() - 1) < 1e-6


def test_first_use_from_several_sessions_at_once(client):
    """A fresh process, because the import race only exists before transformers is loaded."""
    code = ("from concurrent.futures import ThreadPoolExecutor as T\n"
            "from promptlab.config import PROVIDERS\n"
            "from promptlab.llm.local import LocalTransformerClient as C\n"
            "c = C(PROVIDERS['local'].default_model, 1000)\n"
            "fs = [lambda: c.tokenizer, c.architecture] * 4\n"
            "with T(8) as t: [f.result() for f in [t.submit(g) for g in fs]]\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=90)
    assert done.returncode == 0, done.stderr[-500:]


def test_fundamentals_page(client, monkeypatch, make_lab):
    from streamlit.testing.v1 import AppTest

    import ui.views.fundamentals as f
    monkeypatch.setattr(f, "inspector", lambda: client)
    monkeypatch.setattr(f, "get_lab", lambda: make_lab())
    at = AppTest.from_string("from ui.views import fundamentals\nfundamentals.render()", default_timeout=90).run()
    for label in ("Compare embeddings", "Show attention", "Predict the next token"):
        next(b for b in at.button if b.label == label).click().run()
        assert not at.exception and not at.error
