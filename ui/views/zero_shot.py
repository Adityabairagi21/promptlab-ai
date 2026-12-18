from __future__ import annotations

import streamlit as st

from promptlab import prompts
from ui.components import get_lab, guard, header, notes_box, params_panel, show_run, system_box


def render() -> None:
    lab = get_lab()
    header("Zero-shot prompting", "Give an instruction with no examples. The model relies only on what it learned in "
                                  "training, so the wording of the instruction does all the work.")
    left, right = st.columns([1.6, 1], gap="large")
    with right:
        params = params_panel(lab, "zero")
    with left:
        task = st.text_area("Instruction", "Explain recursion to a beginner in three sentences.", height=110)
        system = system_box("zero")
        go = st.button("Run prompt", type="primary")
    if go:
        with guard():
            st.session_state["zero_run"] = (task, lab.run("Zero-shot", prompts.zero_shot(task, system), params))
    if "zero_run" not in st.session_state:
        st.info("Run the prompt to see the answer, the prompt's characteristics and the token usage.")
        return
    used, run = st.session_state["zero_run"]
    st.subheader("Response", anchor=False)
    show_run(run)
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Prompt characteristics", anchor=False)
        for c in prompts.characteristics(used):
            st.markdown(f":material/{'check' if c['found'] else 'remove'}: {c['check']}"
                        + (f"  \n:gray[{c['tip']}]" if c["tip"] else ""))
        st.caption(f"{len(used.split())} words, {lab.counter.count(used)} tokens, 0 examples. These are pattern checks "
                   "on the wording, not a quality score.")
    with b:
        st.subheader("Observations", anchor=False)
        notes_box(lab, run, "zero")
