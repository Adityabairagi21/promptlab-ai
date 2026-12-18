"""The service layer: checks a prompt, runs it, records it. The interface only talks to this class."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from pydantic import BaseModel

from promptlab import evaluation as ev
from promptlab import structured as so
from promptlab.config import Settings
from promptlab.context import ContextManager
from promptlab.history import HistoryStore
from promptlab.llm.base import LLMClient
from promptlab.prompts import TECHNIQUES, render
from promptlab.schemas import Experiment, GenerationParams, LLMResult, Message
from promptlab.tokens import TokenCounter


@dataclass
class Run:
    result: LLMResult
    experiment: Experiment
    dropped: int = 0


@dataclass
class StructuredRun:
    run: Run
    validation: so.Validation
    attempts: int = 1


@dataclass
class ComparisonRow:
    technique: str
    runs: list[Run] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


class PromptLab:
    def __init__(self, settings: Settings, client: LLMClient, counter: TokenCounter, history: HistoryStore):
        self.settings, self.client, self.counter, self.history = settings, client, counter, history
        self.context = ContextManager(counter, client.context_window, settings.max_input_tokens)

    def run(self, technique: str, messages: list[Message], params: GenerationParams, observations: str = "",
            trim_history: bool = False) -> Run:
        fitted = self.context.fit(messages, params.max_tokens, trim_history)
        res = self.client.complete(fitted.messages, params)
        exp = Experiment(provider=res.provider, model=res.model, technique=technique, prompt=render(fitted.messages),
                         parameters=res.sent_params, output=res.text, input_tokens=res.usage.input_tokens,
                         output_tokens=res.usage.output_tokens, usage_source=res.usage.source, latency_s=res.latency_s,
                         finish_reason=res.finish_reason, observations=observations)
        self.history.save(exp)
        return Run(res, exp, fitted.dropped)

    def run_structured(self, messages: list[Message], params: GenerationParams, fmt: str,
                       schema: type[BaseModel] = so.StructuredAnswer, columns: list[str] | None = None,
                       template: str = "", repair: bool = True) -> StructuredRun:
        """Validate the reply; on failure tell the model what was wrong and ask once more."""
        name = f"Structured ({so.FORMATS[fmt]})"

        def attempt(msgs: list[Message], label: str) -> tuple[Run, so.Validation]:
            r = self.run(label, msgs, params)
            v = so.validate_output(fmt, r.result.text, schema, columns, template)
            if r.result.truncated:
                v.notes.append("The reply was cut off at the output limit. Increase the maximum output tokens.")
            r.experiment.observations = "Format valid" if v.ok else "Format invalid: " + "; ".join(v.errors)
            self.history.annotate(r.experiment.id, observations=r.experiment.observations)
            return r, v

        run, check = attempt(messages, name)
        if check.ok or not repair:
            return StructuredRun(run, check)
        retry = [*messages, Message(role="assistant", content=run.result.text or "(empty)"),
                 Message(role="user", content=so.repair_request(check.errors))]
        run, check = attempt(retry, f"{name}, repair")
        return StructuredRun(run, check, attempts=2)

    def compare(self, task: str, prompts: dict[str, list[Message]], params: GenerationParams, repeats: int = 1,
                facts: list[str] | None = None, points: list[str] | None = None,
                progress: Callable[[int, int, str], None] | None = None) -> list[ComparisonRow]:
        """Run the same task with each technique. Every prompt is size-checked before the first call."""
        for msgs in prompts.values():
            self.context.fit(msgs, params.max_tokens)
        rows, total, done = [], len(prompts) * repeats, 0
        for tech, msgs in prompts.items():
            row = ComparisonRow(tech)
            for i in range(repeats):
                if progress:
                    progress(done, total, f"{TECHNIQUES[tech]}, run {i + 1} of {repeats}")
                # a fixed seed would make every repeat identical, so step it
                p = params.model_copy(update={"seed": params.seed + i}) if params.seed is not None else params
                row.runs.append(self.run(TECHNIQUES[tech], msgs, p))
                done += 1
            row.metrics = summarize(task, row.runs, facts or [], points or [])
            rows.append(row)
        return rows


def summarize(task: str, runs: list[Run], facts: list[str], points: list[str]) -> dict:
    answers = [r.result.text for r in runs]
    return {
        "relevance": ev.mean(ev.relevance(task, a) for a in answers),
        "accuracy": ev.mean(ev.coverage(facts, a) for a in answers),
        "completeness": ev.mean(ev.coverage(points, a) for a in answers),
        "format_consistency": ev.format_consistency(answers),
        "input_tokens": ev.mean(r.result.usage.input_tokens for r in runs),
        "output_tokens": ev.mean(r.result.usage.output_tokens for r in runs),
        "latency_s": ev.mean(r.result.latency_s for r in runs),
        "truncated": sum(r.result.truncated for r in runs),
        "runs": len(runs),
    }


def create_lab(settings: Settings | None = None, history_path=None) -> PromptLab:
    from promptlab.config import DATA_DIR, load_settings
    from promptlab.llm import create_client
    settings = settings or load_settings()
    client, counter = create_client(settings)
    return PromptLab(settings, client, counter, HistoryStore(history_path or DATA_DIR / "history.db"))
