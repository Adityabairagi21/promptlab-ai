from __future__ import annotations

import pandas as pd
import streamlit as st

from promptlab.evaluation import CRITERIA
from promptlab.history import to_csv
from ui.components import get_lab, header, stats


@st.dialog("Delete all experiments?")
def confirm_clear(count: int) -> None:
    st.write(f"This permanently deletes {count} saved experiments. Export them first if you need them.")
    a, b = st.columns(2)
    if a.button("Delete all", type="primary", width="stretch"):
        get_lab().history.clear()
        st.rerun()
    if b.button("Cancel", width="stretch"):
        st.rerun()


def render() -> None:
    lab = get_lab()
    header("Experiment history", "Every model call is saved here with its prompt, parameters, output, tokens and latency.")
    runs = lab.history.all()
    if not runs:
        st.info("No experiments yet. Run a prompt on any page and it appears here.")
        return
    c1, c2, c3 = st.columns([1.2, 1.2, 1.6])
    tech = c1.selectbox("Technique", ["All", *sorted({r.technique for r in runs})])
    model = c2.selectbox("Model", ["All", *sorted({r.model for r in runs})])
    find = c3.text_input("Search prompts and outputs")
    shown = [r for r in runs if tech in ("All", r.technique) and model in ("All", r.model)
             and find.lower() in (r.prompt + r.output).lower()]
    stats([("Experiments shown", f"{len(shown):,}"), ("Total tokens", f"{sum(r.input_tokens + r.output_tokens for r in shown):,}"),
           ("Average latency", f"{sum(r.latency_s for r in shown) / len(shown):.1f} s" if shown else "none"),
           ("Rated by you", f"{sum(bool(r.ratings) for r in shown)}")])
    if not shown:
        st.info("No experiments match these filters.")
        return
    table = pd.DataFrame([{"ID": r.id, "Time": r.created_at.replace("T", " "), "Technique": r.technique, "Model": r.model,
                           "Prompt": r.prompt.split("[user]\n")[-1][:120], "Output": r.output[:120],
                           "Input tokens": r.input_tokens, "Output tokens": r.output_tokens, "Latency (s)": r.latency_s,
                           "Observations": r.observations} for r in shown])
    st.dataframe(table, hide_index=True, width="stretch", height=360)
    a, b = st.columns([1, 1])
    a.download_button("Export as CSV", to_csv(shown), "promptlab_experiments.csv", "text/csv", type="primary")
    if b.button("Delete all experiments"):
        confirm_clear(len(runs))

    st.subheader("Experiment details", anchor=False)
    by_id = {r.id: r for r in shown}
    r = by_id[st.selectbox("Experiment", list(by_id), format_func=lambda i: f"{i}, {by_id[i].technique}")]
    p, o = st.columns(2, gap="large")
    with p:
        st.markdown("**Prompt**")
        st.code(r.prompt, language=None, wrap_lines=True, height=320)
    with o:
        st.markdown("**Output**")
        st.code(r.output or "(no text)", language=None, wrap_lines=True, height=320)
    st.caption(f"{r.model}, {r.input_tokens} input and {r.output_tokens} output tokens ({r.usage_source}), "
               f"{r.latency_s:.1f} s, finish reason: {r.finish_reason}. Parameters: "
               + ", ".join(f"{k} {v}" for k, v in r.parameters.items()))
    with st.form(f"edit_{r.id}"):
        notes = st.text_area("Observations", r.observations, height=90)
        picks = {c: col.selectbox(c, [None, 1, 2, 3, 4, 5], index=r.ratings.get(c, 0),
                                  format_func=lambda v: "Not rated" if v is None else str(v))
                 for c, col in zip(CRITERIA, st.columns(len(CRITERIA)))}
        if st.form_submit_button("Save"):
            lab.history.annotate(r.id, notes, {c: v for c, v in picks.items() if v})
            st.rerun()
