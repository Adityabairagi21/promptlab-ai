"""Runs the six demonstration experiments on the configured model and records the real results.

    python -m scripts.run_demo_experiments

Writes data/samples/demo_experiments.json and data/samples/sample_experiments.csv.
"""
from __future__ import annotations

import json
import tempfile
from datetime import datetime
from pathlib import Path

from promptlab import demos, prompts
from promptlab import evaluation as ev
from promptlab import structured as so
from promptlab.config import PROVIDERS, SAMPLES_DIR
from promptlab.history import to_csv
from promptlab.lab import create_lab
from promptlab.prompts import ContextBundle
from promptlab.schemas import Example, GenerationParams, Message

REPEATS = 3


def build_prompts(d: dict) -> dict[str, list[Message]]:
    task = d["task"]
    return {"zero_shot": prompts.zero_shot(task),
            "few_shot": prompts.few_shot(task, [Example(input=a, output=b) for a, b in d["examples"]]),
            "contextual": prompts.contextual(task, ContextBundle(documents=d["context"])),
            "structured": prompts.structured(task, so.instructions("json"))}


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        lab = create_lab(history_path=Path(tmp) / "demo.db")
        seed = 11 if "seed" in lab.client.supported_params else None
        params = GenerationParams(temperature=0.7, max_tokens=224, seed=seed)
        # one unsaved call first, so loading the model is not counted in the first latency
        lab.client.complete(prompts.zero_shot("Say hello."), GenerationParams(max_tokens=8))
        comparison = {}
        for name, d in (("private", demos.PRIVATE), ("general", demos.GENERAL)):
            rows = lab.compare(d["task"], build_prompts(d), params, REPEATS, d["facts"], d["points"],
                               progress=lambda i, n, msg: print(f"[{name} {i + 1}/{n}] {msg}", flush=True))
            out = []
            for r in rows:
                rec = {"technique": r.technique, "metrics": r.metrics, "prompt": r.runs[0].experiment.prompt,
                       "answers": [x.result.text for x in r.runs]}
                if r.technique == "structured":
                    checks = [so.validate_json(a) for a in rec["answers"]]
                    rec["valid_json"] = [c.ok for c in checks]
                    rec["errors"] = [c.errors for c in checks]
                out.append(rec)
            comparison[name] = {"task": d["task"], "facts": d["facts"], "points": d["points"], "rows": out}

        temps = []
        for t in demos.TEMPERATURES:
            print(f"[temperature {t}]", flush=True)
            answers = [lab.run("Temperature test", prompts.zero_shot(demos.TEMPERATURE_PROMPT),
                               GenerationParams(temperature=t, max_tokens=80, seed=None if seed is None else seed + i),
                               observations=f"temperature {t}").result for i in range(5)]
            texts = [a.text for a in answers]
            temps.append({"temperature": t, "answers": texts, "word_overlap": ev.word_overlap(texts),
                          "distinct": len(set(texts)),
                          "output_tokens": ev.mean(a.usage.output_tokens for a in answers)})

        # Experiment 6: one growing document, measured with the model's own tokenizer
        growth = []
        for copies in (1, 5, 10, 25, 50):
            msgs = prompts.contextual(demos.PRIVATE["task"],
                                      ContextBundle(documents="\n".join([demos.LIBRARY_NOTE] * copies)))
            growth.append({"copies": copies, "tokens": lab.counter.count_messages(msgs)})
        timing = []
        for copies in (1, 5, 10):
            print(f"[context size x{copies}]", flush=True)
            msgs = prompts.contextual(demos.PRIVATE["task"],
                                      ContextBundle(documents="\n".join([demos.LIBRARY_NOTE] * copies)))
            r = lab.run("Context size test", msgs, GenerationParams(temperature=0, max_tokens=48),
                        observations=f"document repeated {copies} times").result
            timing.append({"copies": copies, "input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens,
                           "latency_s": r.latency_s, "answer": r.text})

        result = {
            "meta": {"date": f"{datetime.now():%Y-%m-%d}", "provider": lab.client.label, "model": lab.client.model,
                     "context_window": lab.client.context_window, "parameters": params.model_dump(exclude_none=True),
                     "repeats": REPEATS, "tokenizer": lab.counter.name, "tokenizer_exact": lab.counter.exact},
            "comparison": comparison, "temperature": {"prompt": demos.TEMPERATURE_PROMPT, "rows": temps},
            "context": {"growth": growth, "timing": timing,
                        "windows": {s.default_model: s.context_window for k, s in PROVIDERS.items() if k != "custom"}},
        }
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        demos.DEMO_FILE.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
        (SAMPLES_DIR / "sample_experiments.csv").write_bytes(to_csv(lab.history.all()[::-1]))
        print("Saved", demos.DEMO_FILE)


if __name__ == "__main__":
    main()
