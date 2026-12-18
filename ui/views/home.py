from __future__ import annotations

import streamlit as st

from promptlab.demos import load_demos
from ui import charts
from ui.components import get_lab, header, stats


def render() -> None:
    lab = get_lab()
    header("PromptLab AI", "A laboratory for seeing how language models read, decide and write. Change the prompt or a "
                           "parameter, run it on a real model, and compare what comes back.")
    runs = lab.history.all()
    stats([("Experiments saved", f"{len(runs):,}"),
           ("Input tokens used", f"{sum(r.input_tokens for r in runs):,}"),
           ("Output tokens written", f"{sum(r.output_tokens for r in runs):,}"),
           ("Average latency", f"{sum(r.latency_s for r in runs) / len(runs):.1f} s" if runs else "no runs yet")])

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.subheader("Where to start", anchor=False)
        st.markdown("""
1. **Prompt comparison**: one task, four prompting techniques, side by side. This is the main experiment.
2. **Temperature playground**: the same prompt under different sampling settings.
3. **Token explorer**: see how text is split and how much of the context window it uses.
4. **Transformer fundamentals**: look at the attention and next-token probabilities of a real model.
""")
        st.caption("Every run is saved in Experiment history and can be exported as CSV.")
    with right:
        demo = load_demos()
        if demo:
            c = demo["comparison"]["private"]
            rows = [{"technique": r["technique"], **r["metrics"]} for r in c["rows"]]
            st.plotly_chart(charts.quality(rows), width="stretch")
            st.caption(f"Recorded on {demo['meta']['date']} with {demo['meta']['model']}. Task: \"{c['task']}\" "
                       "Open Demo experiments for the full answers.")
        else:
            st.info("No demo experiments recorded yet. Run `python -m scripts.run_demo_experiments`.")
