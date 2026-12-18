from __future__ import annotations

import streamlit as st

from promptlab import evaluation as ev
from promptlab import prompts
from promptlab.demos import LIBRARY_NOTE
from ui.components import get_lab, guard, header, notes_box, params_panel, show_run, system_box


def render() -> None:
    lab = get_lab()
    header("Contextual prompting", "Put the facts the model needs inside the prompt. This is how a model answers "
                                   "questions about private or recent information it never saw in training.")
    left, right = st.columns([1.6, 1], gap="large")
    with right:
        params = params_panel(lab, "ctx", temperature=0.2)
        only = st.radio("Which knowledge may the model use?", ["Only the supplied context", "Context plus its training"],
                        help="The second option asks the model to mark its own knowledge with 'General knowledge:'.")
        without = st.toggle("Also run without the context", value=True)
    with left:
        task = st.text_area("Question or task", "How many books can a student borrow, and what is the late fine?", height=80)
        ctx = prompts.ContextBundle(
            documents=st.text_area("Document or text", LIBRARY_NOTE, height=150),
            background=st.text_area("Background", "The reader is a new student.", height=68),
            requirements=st.text_area("Requirements", "Answer in at most two sentences.", height=68),
            extra=st.text_area("Additional context", "", height=68, placeholder="Anything else the model should know"))
        system = system_box("ctx")
        go = st.button("Run prompt", type="primary")
    if go:
        with guard():
            run = lab.run("Contextual", prompts.contextual(task, ctx, system, only.startswith("Only")), params)
            base = lab.run("Zero-shot", prompts.zero_shot(task, system), params) if without else None
            st.session_state["ctx_run"] = (run, base, " ".join(t for _, t in ctx.sections()))
    if "ctx_run" not in st.session_state:
        st.info("Run the prompt to see the answer with and without the supplied context.")
        return
    run, base, supplied = st.session_state["ctx_run"]
    cols = st.columns(2, gap="large") if base else [st.container()]
    with cols[0]:
        st.subheader("From the supplied context", anchor=False)
        show_run(run)
    if base:
        with cols[1]:
            st.subheader("From training only", anchor=False)
            show_run(base)
            st.caption("The model had no document here. Any specific detail is recalled or guessed, not looked up.")
    words = ev.content_words(run.result.text)
    if words:
        found = words & ev.content_words(supplied)
        st.markdown(f"**{len(found) / len(words):.0%}** of the content words in the contextual answer also appear in your "
                    "context.")
        st.caption("A rough signal of where the wording came from. It does not prove that each statement is correct.")
    notes_box(lab, run, "ctx")
