from __future__ import annotations

import streamlit as st

from promptlab import prompts
from promptlab.personas import PRESETS
from ui.components import get_lab, get_personas, guard, header, params_panel, show_run


def render() -> None:
    lab, store = get_lab(), get_personas()
    header("System instructions", "The system instruction comes before the conversation and sets the model's role, tone "
                                  "and rules. Run one question under two instructions to see the difference.")
    people = store.all()
    names = list(people)
    left, right = st.columns([1.6, 1], gap="large")
    with right:
        params = params_panel(lab, "per")
    with left:
        a, b = st.columns(2)
        first = a.selectbox("First personality", names, index=2)
        second = b.selectbox("Second personality", names, index=4)
        # the key contains the name, so choosing another preset loads its text
        sys_a = a.text_area("Instruction", people[first], height=150, key=f"per_a_{first}")
        sys_b = b.text_area("Instruction", people[second], height=150, key=f"per_b_{second}")
        task = st.text_area("Question for both", "What is a variable?", height=68)
        go = st.button("Run both", type="primary")
    if go:
        with guard():
            st.session_state["per_run"] = [(n, lab.run(f"System instruction ({n})", prompts.zero_shot(task, s), params))
                                           for n, s in ((first, sys_a), (second, sys_b))]
    if "per_run" in st.session_state:
        for col, (name, run) in zip(st.columns(2, gap="large"), st.session_state["per_run"]):
            with col:
                st.subheader(name, anchor=False)
                show_run(run)
    else:
        st.info("Run both to compare the two personalities.")

    st.subheader("How system instructions work", anchor=False)
    st.markdown("""
- The instruction is ordinary text placed at the start of the prompt with the role `system`. It costs input tokens on every request.
- Chat models are trained to give it priority, so it shapes tone, length, format and what the model declines.
- It guides the model but does not guarantee behaviour. Small models drift from it, and a user message can work against it. Never put a secret in it.
""")
    st.subheader("Save your own", anchor=False)
    with st.form("new_persona", clear_on_submit=True):
        name = st.text_input("Name")
        text = st.text_area("Instruction", height=90)
        if st.form_submit_button("Save personality"):
            try:
                store.save(name, text)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    mine = [n for n in names if n not in PRESETS]
    if mine:
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        victim = c1.selectbox("Your personalities", mine)
        if c2.button("Delete", width="stretch"):
            store.delete(victim)
            st.rerun()
