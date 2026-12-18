"""Every page renders and its main button works, using Streamlit's headless AppTest."""
from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from promptlab.llm import LLMError

PAGES = ["home", "chat", "compare", "temperature", "tokens", "zero_shot", "few_shot", "contextual", "structured",
         "personas", "fundamentals", "demos", "history"]


@pytest.fixture
def open_page(make_lab, monkeypatch, tmp_path):
    import ui.components as c
    from promptlab.personas import PersonaStore

    def start(name, *replies):
        import importlib
        lab = make_lab(*replies)
        view = importlib.import_module(f"ui.views.{name}")
        for mod in (c, view):
            if hasattr(mod, "get_lab"):
                monkeypatch.setattr(mod, "get_lab", lambda: lab)
            if hasattr(mod, "get_personas"):
                monkeypatch.setattr(mod, "get_personas", lambda: PersonaStore(tmp_path / "p.json"))
        at = AppTest.from_string(f"from ui.views import {name}\n{name}.render()", default_timeout=60).run()
        assert not at.exception, at.exception[0].value
        return at, lab
    return start


def click(at, label):
    next(b for b in at.button if b.label.startswith(label)).click().run()
    assert not at.exception, at.exception[0].value
    return at


@pytest.mark.parametrize("name", [p for p in PAGES if p != "fundamentals"])
def test_page_renders_empty(open_page, name):
    at, _ = open_page(name)
    assert at.title[0].value


JSON = '{"title": "T", "summary": "S", "key_points": ["a"]}'


@pytest.mark.parametrize("name,button,calls", [("zero_shot", "Run prompt", 1), ("few_shot", "Run prompt", 2),
                                               ("contextual", "Run prompt", 2), ("structured", "Run prompt", 1),
                                               ("personas", "Run both", 2), ("temperature", "Run all", 9),
                                               ("compare", "Run 8", 8)])
def test_run_button_calls_the_model_and_saves(open_page, name, button, calls):
    at, lab = open_page(name, JSON)
    click(at, button)
    assert not at.error and len(lab.client.calls) == calls == len(lab.history.all())


@pytest.mark.parametrize("name,button", [("zero_shot", "Run prompt"), ("compare", "Run 8"), ("temperature", "Run all")])
def test_provider_failure_is_shown(open_page, name, button):
    at, lab = open_page(name, LLMError("Rate limit reached."))
    click(at, button)
    assert at.error[0].value == "Rate limit reached." and lab.history.all() == []


def test_empty_prompt_is_explained(open_page):
    at, lab = open_page("zero_shot")
    at.text_area[0].set_value("  ")
    click(at, "Run prompt")
    assert "empty" in at.error[0].value and lab.client.calls == []


def test_invalid_structured_reply_is_explained(open_page):
    at, _ = open_page("structured", "I cannot do JSON")
    click(at, "Run prompt")
    assert "does not match" in at.error[0].value


def test_chat_remembers_and_clears(open_page):
    at, lab = open_page("chat", "first answer", "second answer")
    at.chat_input[0].set_value("one").run()
    at.chat_input[0].set_value("two").run()
    assert not at.exception
    assert [m.content for m in lab.client.calls[1][0][1:]] == ["one", "first answer", "two"]
    click(at, "Clear conversation")
    assert at.session_state["chat_turns"] == []


def test_history_page_with_data(open_page):
    at, lab = open_page("zero_shot", "answer")
    click(at, "Run prompt")
    import ui.views.history as h
    h.get_lab = lambda: lab
    at = AppTest.from_string("from ui.views import history\nhistory.render()", default_timeout=60).run()
    assert not at.exception and len(at.dataframe) == 1
