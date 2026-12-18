"""Prompts, tokens, context limits, structured output, evaluation, history and the service layer."""
from __future__ import annotations

import csv
import io

import numpy as np
import pytest
from pydantic import ValidationError

from promptlab import evaluation as ev
from promptlab import prompts
from promptlab import structured as so
from promptlab.context import ContextManager, PromptTooLarge
from promptlab.history import HistoryStore, to_csv
from promptlab.llm import LLMError
from promptlab.personas import PRESETS, PersonaStore
from promptlab.sampling import probabilities
from promptlab.schemas import Example, Experiment, GenerationParams, Message
from promptlab.tokens import TokenCounter
from tests.conftest import word_counter


# -- prompts ---------------------------------------------------------------
def test_zero_shot_has_no_examples():
    assert [m.role for m in prompts.zero_shot("Do it", "Be kind")] == ["system", "user"]
    assert [m.role for m in prompts.zero_shot("Do it", "  ")] == ["user"]


def test_few_shot_sends_examples_as_turns():
    m = prompts.few_shot("c", [Example(input="a", output="b")], "")
    assert [(x.role, x.content) for x in m] == [("user", "a"), ("assistant", "b"), ("user", "c")]


def test_contextual_separates_context_from_task():
    ctx = prompts.ContextBundle(documents="DOC", requirements="Two lines")
    text = prompts.contextual("Q?", ctx)[-1].content
    assert "<documents>\nDOC\n</documents>" in text and "only the context" in text and "Task: Q?" in text
    assert "General knowledge:" in prompts.contextual("Q?", ctx, only_context=False)[-1].content


@pytest.mark.parametrize("build", [
    lambda: prompts.zero_shot("  "), lambda: prompts.few_shot("x", []),
    lambda: prompts.contextual("x", prompts.ContextBundle(requirements="only rules"))])
def test_incomplete_prompts_are_rejected(build):
    with pytest.raises(prompts.PromptError):
        build()


def test_prompt_characteristics():
    found = [c["found"] for c in prompts.characteristics("Explain recursion to me for a beginner in 3 sentences as a table")]
    assert found == [True, True, True, True]
    assert not any(c["found"] for c in prompts.characteristics("recursion"))


# -- parameters --------------------------------------------------------------
def test_unsupported_parameters_are_reported_not_hidden():
    sent, ignored = GenerationParams(temperature=1, top_k=5).split(("temperature", "max_tokens"))
    assert "top_k" not in sent and ignored["top_k"] == 5


@pytest.mark.parametrize("bad", [{"temperature": 2.1}, {"max_tokens": 0}, {"top_p": 0}, {"nonsense": 1}])
def test_invalid_parameters_rejected(bad):
    with pytest.raises(ValidationError):
        GenerationParams(**bad)


def test_temperature_changes_the_distribution():
    z = [2.0, 1.0, 0.0]
    cold, normal, hot = (probabilities(z, t) for t in (0.5, 1, 2))
    assert cold[0] > normal[0] > hot[0] and np.allclose([p.sum() for p in (cold, normal, hot)], 1)
    assert probabilities(z, 0).tolist() == [1, 0, 0]
    assert np.allclose(normal, np.exp(z) / np.exp(z).sum())


def test_top_p_keeps_the_smallest_sufficient_set():
    p = probabilities(np.log([0.5, 0.3, 0.2]), 1, 0.6)
    assert np.allclose(p, [0.625, 0.375, 0])


# -- tokens and context ---------------------------------------------------------
def test_estimate_without_a_tokenizer():
    c = TokenCounter("estimate", False, None)
    assert not c.real and c.count("abcde") == 2 and c.count("") == 0 and c.pieces("abc") == []


def msgs(*words):
    roles = ["user", "assistant"]
    return [Message(role="system", content="s")] + [Message(role=roles[i % 2], content="w " * n) for i, n in enumerate(words)]


def test_chat_history_is_trimmed_from_the_oldest():
    cm = ContextManager(word_counter(), 1000, 60)
    fit = cm.fit(msgs(40, 10, 10), 100, trim_history=True)
    assert fit.dropped == 2 and [m.role for m in fit.messages] == ["system", "user"]
    assert fit.messages[-1].content.split() == ["w"] * 10 and fit.input_tokens <= 60


def test_oversized_prompt_is_refused():
    cm = ContextManager(word_counter(), 1000, 50)
    for trim in (False, True):
        with pytest.raises(PromptTooLarge, match="limit is 50"):
            cm.fit(msgs(80), 100, trim)
    with pytest.raises(PromptTooLarge, match="no room"):
        cm.fit(msgs(1), 1000)


# -- structured output ------------------------------------------------------------
GOOD = '{"title": "T", "summary": "S", "key_points": ["a"]}'


@pytest.mark.parametrize("text,clean", [(GOOD, True), (f"```json\n{GOOD}\n```", False), (f"Sure! {GOOD} Hope it helps", False)])
def test_json_is_found_and_validated(text, clean):
    v = so.validate_json(text)
    assert v.ok and v.data["title"] == "T" and bool(v.notes) is not clean


@pytest.mark.parametrize("text", ["", "no json", '{"title": "T"', '{"title": "T"}', "[1, 2]",
                                  '{"title": "T", "summary": "S", "key_points": "a"}',
                                  '{"title": "T", "summary": "S", "key_points": ["a"], "extra": 1}'])
def test_bad_json_gives_errors_not_exceptions(text):
    v = so.validate_json(text)
    assert not v.ok and v.errors


def test_custom_schema():
    s = so.build_schema([("word", "text"), ("score", "number"), ("tags", "list of text"), ("ok", "true/false")])
    assert so.validate_json('{"word": "x", "score": 3, "tags": [], "ok": true}', s).ok
    assert not so.validate_json('{"word": "x", "score": "high", "tags": [], "ok": true}', s).ok
    assert '"score": 0' in so.instructions("json", s)
    for bad in ([], [("two words", "text")], [("a", "text"), ("a", "text")], [("model_dump", "text")]):
        with pytest.raises(ValueError):
            so.build_schema(bad)


def test_table_markdown_and_template_checks():
    table = "Here:\n| A | B |\n|---|---|\n| 1 | 2 |"
    assert so.validate_output("table", table, columns=["a", "B"]).data.iloc[0].tolist() == ["1", "2"]
    assert so.validate_output("table", table, columns=["C"]).errors == ["missing column: C"]
    assert not so.validate_output("table", "| A | B |\n|---|---|\n| 1 |").ok
    assert so.validate_output("markdown", "## T\n- a").ok and not so.validate_output("markdown", "plain").ok
    tpl = "Name: {{name}}\nAge: {{age}}"
    assert so.validate_output("template", "Name: Al\nAge: 3", template=tpl).ok
    assert len(so.validate_output("template", "Name: {{name}}", template=tpl).errors) == 2


# -- evaluation -----------------------------------------------------------------
def test_accuracy_is_not_invented():
    assert ev.coverage([], "anything") is None and ev.format_consistency(["one"]) is None
    assert ev.coverage(["6 / six", "3 rupees"], "Six books. The fine is 30 rupees.") == 0.5


def test_fact_match_is_whole_word():
    assert not ev.contains("16 books", "6") and ev.contains("costs 1,000 rupees", "1000") and ev.contains("fine: ₹3.", "₹3")


def test_relevance_and_consistency_by_hand():
    assert ev.relevance("borrow library books", "You can borrow books") == pytest.approx(2 / 3)
    assert ev.format_consistency(["- a", "- b", "plain"]) == pytest.approx(1 / 3)
    assert ev.word_overlap(["a b", "b c"]) == pytest.approx(1 / 3)


# -- service layer -------------------------------------------------------------------
def test_run_is_saved_with_every_field(make_lab):
    lab = make_lab("hello")
    run = lab.run("Zero-shot", prompts.zero_shot("Hi", "Sys"), GenerationParams(top_p=0.5, seed=3), "note")
    e = lab.history.all()[0]
    assert e == run.experiment and e.prompt == "[system]\nSys\n\n[user]\nHi"
    assert (e.technique, e.output, e.input_tokens, e.output_tokens, e.latency_s, e.observations) == \
        ("Zero-shot", "hello", 10, 5, 0.5, "note")
    assert e.parameters == {"temperature": 0.7, "max_tokens": 256, "seed": 3}  # only what was really sent


def test_failed_call_is_not_saved(make_lab):
    lab = make_lab(LLMError("down"))
    with pytest.raises(LLMError):
        lab.run("Zero-shot", prompts.zero_shot("Hi"), GenerationParams())
    assert lab.history.all() == []


def test_structured_repair_uses_the_errors(make_lab):
    lab = make_lab("not json", GOOD)
    r = lab.run_structured(prompts.zero_shot("x"), GenerationParams(), "json")
    assert r.validation.ok and r.attempts == 2
    assert "did not match" in lab.client.calls[1][0][-1].content and len(lab.history.all()) == 2
    lab = make_lab("still bad")
    r = lab.run_structured(prompts.zero_shot("x"), GenerationParams(), "json")
    assert not r.validation.ok and r.attempts == 2


def test_compare_steps_the_seed_and_measures(make_lab):
    lab = make_lab("6 books", "- six books")
    rows = lab.compare("How many books?", {"zero_shot": prompts.zero_shot("q")}, GenerationParams(seed=5), 2, ["6 / six"])
    m = rows[0].metrics
    assert [c[1].seed for c in lab.client.calls] == [5, 6]
    assert m["accuracy"] == 1 and m["completeness"] is None and m["format_consistency"] == 0 and m["runs"] == 2


def test_compare_checks_every_size_before_calling(make_lab):
    lab = make_lab("x", max_input=20)
    with pytest.raises(PromptTooLarge):
        lab.compare("q", {"zero_shot": prompts.zero_shot("ok", ""), "structured": prompts.zero_shot("w " * 50)}, GenerationParams())
    assert lab.client.calls == []


# -- history and personas ---------------------------------------------------------
def experiment(**kw):
    base = dict(provider="p", model="m", technique="t", prompt="q", parameters={}, output="o", input_tokens=1,
                output_tokens=1, usage_source="reported", latency_s=1.0, finish_reason="stop")
    return Experiment(**{**base, **kw})


def test_csv_round_trip_unicode_and_formula_safety():
    rows = list(csv.DictReader(io.StringIO(to_csv([experiment(output='=HYPERLINK("x")'), experiment(output='नमस्ते, "hi"\nline')]).decode("utf-8-sig"))))
    assert rows[0]["output"].startswith("'=") and rows[1]["output"] == 'नमस्ते, "hi"\nline'


def test_history_annotate_persists(tmp_path):
    h, e = HistoryStore(tmp_path / "a" / "h.db"), experiment()
    h.save(e)
    h.annotate(e.id, " seen ", {"Accuracy": 4})
    again = HistoryStore(tmp_path / "a" / "h.db").all()[0]
    assert again.observations == "seen" and again.ratings == {"Accuracy": 4}
    h.clear()
    assert h.all() == []


def test_personas(tmp_path):
    p = PersonaStore(tmp_path / "p.json")
    p.save("Pirate", "Talk like a pirate")
    assert p.all()["Pirate"] and len(p.all()) == len(PRESETS) + 1 == 6
    with pytest.raises(ValueError):
        p.save("Creative writer", "x")
    p.delete("Pirate")
    assert p.custom() == {}
    p.path.write_text("{broken")
    assert p.all() == PRESETS
