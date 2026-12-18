from __future__ import annotations

import streamlit as st

from promptlab.config import ROOT, SAMPLES_DIR
from promptlab.demos import load_demos
from promptlab.prompts import TECHNIQUES
from ui import charts
from ui.components import header, pct
from ui.views.compare import charts_row, method_notes, metrics_table


def _technique(exp: dict, name: str, number: int, idea: str) -> None:
    st.subheader(f"Experiment {number}: {TECHNIQUES[name]}", anchor=False)
    st.markdown(idea)
    for key, label in (("private", "Question about private information"), ("general", "General knowledge question")):
        part = exp["comparison"][key]
        row = next(r for r in part["rows"] if r["technique"] == name)
        st.markdown(f"**{label}:** {part['task']}")
        for col, ans in zip(st.columns(len(row["answers"])), row["answers"]):
            with col, st.container(border=True):
                if name == "structured":
                    st.code(ans, language=None, wrap_lines=True)
                else:
                    st.markdown(ans)
        if name == "structured":
            st.markdown(f"Valid JSON with the right fields in **{sum(row['valid_json'])} of {len(row['valid_json'])}** runs.")
        with st.expander("Prompt"):
            st.code(row["prompt"], language=None, wrap_lines=True)


def render() -> None:
    header("Demo experiments", "Six experiments recorded on a real model. This page needs no API key and no model: it "
                               "shows saved results and runs nothing.")
    exp = load_demos()
    if exp is None:
        st.info("No recorded experiments found. Run `python -m scripts.run_demo_experiments`.")
        return
    m = exp["meta"]
    st.caption(f"Recorded {m['date']} with {m['model']}, {m['repeats']} runs per technique, temperature "
               f"{m['parameters']['temperature']}, maximum {m['parameters']['max_tokens']} output tokens.")
    tabs = st.tabs(["Summary", "1 Zero-shot", "2 Few-shot", "3 Contextual", "4 Structured", "5 Temperature", "6 Context window"])
    with tabs[0]:
        for key, label in (("private", "Question about private information"), ("general", "General knowledge question")):
            part = exp["comparison"][key]
            st.subheader(label, anchor=False)
            st.markdown(part["task"])
            st.dataframe(metrics_table(part["rows"]), hide_index=True, width="stretch")
        method_notes()
        st.markdown("**Charts for the private-information question**")
        charts_row(exp["comparison"]["private"]["rows"])
        a, b = st.columns(2)
        report, csv = ROOT / "docs" / "EXPERIMENT_REPORT.md", SAMPLES_DIR / "sample_experiments.csv"
        if report.exists():
            a.download_button("Download the report (Markdown)", report.read_bytes(), report.name, "text/markdown", width="stretch")
        if csv.exists():
            b.download_button("Download the dataset (CSV)", csv.read_bytes(), csv.name, "text/csv", width="stretch")
    with tabs[1]:
        _technique(exp, "zero_shot", 1, "The bare question. The model can only use its training.")
    with tabs[2]:
        _technique(exp, "few_shot", 2, "Two example answers come first. They show a format, not the facts for this question.")
    with tabs[3]:
        _technique(exp, "contextual", 3, "The relevant document is part of the prompt.")
    with tabs[4]:
        _technique(exp, "structured", 4, "The prompt asks for JSON with fixed fields, checked with Pydantic.")
    with tabs[5]:
        t = exp["temperature"]
        st.subheader("Experiment 5: temperature", anchor=False)
        st.markdown(f"Prompt: {t['prompt']}")
        for col, r in zip(st.columns(len(t["rows"])), t["rows"]):
            with col:
                st.markdown(f"**Temperature {r['temperature']:g}**  \n{r['distinct']} different answers out of "
                            f"{len(r['answers'])}, word overlap {pct(r['word_overlap'])}")
                for a in r["answers"]:
                    with st.container(border=True):
                        st.markdown(a)
    with tabs[6]:
        c = exp["context"]
        st.subheader("Experiment 6: tokens and the context window", anchor=False)
        st.markdown("The same question with a longer and longer document (the library note repeated).")
        a, b = st.columns(2, gap="large")
        a.plotly_chart(charts.simple_bars([f"{g['copies']} copies" for g in c["growth"]], [g["tokens"] for g in c["growth"]],
                                          "Prompt size in tokens", fmt=",.0f", color=charts.VIOLET), width="stretch")
        b.plotly_chart(charts.simple_bars([f"{g['input_tokens']:,} input tokens" for g in c["timing"]],
                                          [g["latency_s"] for g in c["timing"]], "Time for an answer of up to 48 tokens", " s"),
                       width="stretch")
        st.plotly_chart(charts.window_chart(c["growth"][-1]["tokens"], c["windows"]), width="stretch")
        st.caption("The token count uses the local model's tokenizer, so the shares for other models are approximate.")
