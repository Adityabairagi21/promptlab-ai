from __future__ import annotations

import streamlit as st

from promptlab import evaluation as ev
from promptlab import prompts
from ui.components import examples_editor, get_lab, guard, header, notes_box, params_panel, show_run, system_box

EXAMPLES = [("The delivery was two days late and nobody called.", "negative | delivery"),
            ("Setup took five minutes, very smooth.", "positive | setup"),
            ("The charger works but the cable is short.", "mixed | accessories")]


def render() -> None:
    lab = get_lab()
    header("Few-shot prompting", "Show the model a few input and output pairs. It copies their pattern, which is often "
                                 "a better way to fix the format than describing it.")
    left, right = st.columns([1.6, 1], gap="large")
    with right:
        params = params_panel(lab, "few", max_tokens=128, temperature=0.3)
        also_zero = st.toggle("Also run without examples", value=True,
                              help="Runs the same input zero-shot, so you can see what the examples changed.")
    with left:
        st.markdown("**Examples**")
        examples = examples_editor("few", EXAMPLES)
        task = st.text_area("New input", "The screen is gorgeous, but the battery dies by lunch.", height=80)
        system = system_box("few", "You label customer reviews.")
        go = st.button("Run prompt", type="primary")
    if go:
        with guard():
            few = lab.run("Few-shot", prompts.few_shot(task, examples, system), params)
            zero = lab.run("Zero-shot", prompts.zero_shot(task, system), params) if also_zero else None
            st.session_state["few_run"] = (few, zero, examples)
    if "few_run" not in st.session_state:
        st.info("Run the prompt to compare the answers with and without examples.")
        return
    few, zero, used = st.session_state["few_run"]
    if zero:
        a, b = st.columns(2, gap="large")
        with a:
            st.subheader(f"With {len(used)} example{'s' if len(used) != 1 else ''}", anchor=False)
            show_run(few)
        with b:
            st.subheader("Without examples", anchor=False)
            show_run(zero)
        st.subheader("What the examples changed", anchor=False)
        outs = [e.output for e in used]
        longest = max(len(o.split()) for o in outs)

        def describe(text: str) -> str:
            same = ev.layout(text) in {ev.layout(o) for o in outs} and len(text.split()) <= max(2 * longest, longest + 3)
            return f"{len(text.split())} words, {'matches' if same else 'does not match'} the examples' layout and length"
        st.markdown(f"- **With examples:** {describe(few.result.text)}\n- **Without:** {describe(zero.result.text)}\n"
                    f"- **Cost:** the examples added {few.result.usage.input_tokens - zero.result.usage.input_tokens:,} "
                    "input tokens to every request")
        st.caption("Layout and length are measured automatically. Whether the label is right is for you to judge.")
    else:
        st.subheader("Response", anchor=False)
        show_run(few)
    notes_box(lab, few, "few")
