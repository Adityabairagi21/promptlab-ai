from __future__ import annotations

import pandas as pd
import streamlit as st

from promptlab import demos, prompts
from promptlab import evaluation as ev
from promptlab import structured as so
from promptlab.history import to_csv
from promptlab.prompts import TECHNIQUES
from ui import charts
from ui.components import examples_editor, get_lab, guard, header, lines, params_panel, pct, show_run, system_box
from ui.views.structured import finish_options, format_options


def metrics_table(rows: list[dict]) -> pd.DataFrame:
    """rows: {"technique", "metrics"}"""
    return pd.DataFrame([{
        "Technique": TECHNIQUES[r["technique"]], "Relevance": pct(r["metrics"]["relevance"]),
        "Accuracy": pct(r["metrics"]["accuracy"]), "Completeness": pct(r["metrics"]["completeness"]),
        "Format consistency": pct(r["metrics"]["format_consistency"]),
        "Input tokens": round(r["metrics"]["input_tokens"]), "Output tokens": round(r["metrics"]["output_tokens"]),
        "Latency": f"{r['metrics']['latency_s']:.1f} s", "Cut off": f"{r['metrics']['truncated']} of {r['metrics']['runs']}",
    } for r in rows])


def charts_row(rows: list[dict]) -> None:
    st.plotly_chart(charts.quality([{"technique": r["technique"], **r["metrics"]} for r in rows]), width="stretch")
    a, b = st.columns(2, gap="large")
    names = [TECHNIQUES[r["technique"]] for r in rows]
    a.plotly_chart(charts.token_bars(names, [r["metrics"]["input_tokens"] for r in rows],
                                     [r["metrics"]["output_tokens"] for r in rows]), width="stretch")
    b.plotly_chart(charts.simple_bars(names, [r["metrics"]["latency_s"] for r in rows], "Average latency", " s"),
                   width="stretch")


def method_notes() -> None:
    with st.expander("How the automatic scores work"):
        st.markdown("\n".join(f"- **{k}:** {v}" for k, v in ev.METHODS.items()))
        st.markdown("These are word and layout checks. They can miss a correct answer that uses other words, and they "
                    "cannot tell whether an unlisted statement is true. Use your own ratings for the final judgement.")


def _inputs():
    task = st.text_area("Task", demos.PRIVATE["task"], height=80)
    chosen = st.pills("Techniques to run", list(TECHNIQUES), selection_mode="multi", default=list(TECHNIQUES),
                      format_func=TECHNIQUES.get)
    t1, t2, t3, t4 = st.tabs(["Few-shot examples", "Context", "Output format", "How to score it"])
    with t1:
        examples = examples_editor("cmp", demos.PRIVATE["examples"])
    with t2:
        doc = st.text_area("Document or background", demos.LIBRARY_NOTE, height=150)
    with t3:
        opts = format_options("cmp")
    with t4:
        facts = lines(st.text_area("Reference facts, one per line", "\n".join(demos.PRIVATE["facts"]), height=90,
                                   help="Facts a correct answer must state. Write 'a / b' to accept either wording."))
        points = lines(st.text_area("Required points, one per line", "\n".join(demos.PRIVATE["points"]), height=90,
                                    help="Topics a complete answer must mention."))
        st.caption("Leave these empty and accuracy and completeness show as not measured.")
    return task, chosen, examples, doc, opts, facts, points


def render() -> None:
    lab = get_lab()
    header("Prompt comparison", "Run one task with four prompting techniques and compare the answers, the tokens they "
                                "cost and the time they take.")
    left, right = st.columns([1.8, 1], gap="large")
    with left:
        task, chosen, examples, doc, opts, facts, points = _inputs()
    with right:
        params = params_panel(lab, "cmp", max_tokens=224)
        repeats = st.slider("Runs per technique", 1, 5, 2, help="Two or more runs are needed to measure consistency.")
        system = system_box("cmp")
        go = st.button(f"Run {len(chosen) * repeats} prompts", type="primary", width="stretch", disabled=not chosen)
    if go:
        bar = st.progress(0.0, "Checking the prompts...")
        with guard("Comparing techniques..."):
            o = finish_options(opts)
            build = {"zero_shot": lambda: prompts.zero_shot(task, system),
                     "few_shot": lambda: prompts.few_shot(task, examples, system),
                     "contextual": lambda: prompts.contextual(task, prompts.ContextBundle(documents=doc), system),
                     "structured": lambda: prompts.structured(task, so.instructions(**o), system)}
            rows = lab.compare(task, {t: build[t]() for t in TECHNIQUES if t in chosen}, params, repeats, facts, points,
                               progress=lambda i, n, msg: bar.progress(i / n, msg))
            valid = None
            for row in rows:
                if row.technique == "structured":
                    checks = [so.validate_output(text=r.result.text, **o).ok for r in row.runs]
                    valid = (sum(checks), len(checks), so.FORMATS[o["fmt"]])
            st.session_state["cmp_run"] = (task, rows, valid)
        bar.empty()
    if "cmp_run" not in st.session_state:
        st.info("Run the comparison to see the table, charts and answers. The example task asks about a library policy "
                "that only appears in the supplied context.")
        return

    task, rows, valid = st.session_state["cmp_run"]
    plain = [{"technique": r.technique, "metrics": r.metrics} for r in rows]
    st.subheader("Results", anchor=False)
    st.caption(f"Task: {task}")
    st.dataframe(metrics_table(plain), hide_index=True, width="stretch")
    if valid:
        st.markdown(f"Structured output passed the {valid[2]} check in **{valid[0]} of {valid[1]}** runs.")
    method_notes()
    charts_row(plain)

    st.subheader("Answers", anchor=False)
    for tab, row in zip(st.tabs([TECHNIQUES[r.technique] for r in rows]), rows):
        with tab:
            for i, run in enumerate(row.runs, 1):
                if len(row.runs) > 1:
                    st.markdown(f"**Run {i}**")
                show_run(run)

    st.subheader("Your ratings", anchor=False)
    st.caption("Score the first answer of each technique from 1 (poor) to 5 (excellent). Saved with the experiment.")
    empty = pd.DataFrame([{"Technique": TECHNIQUES[r.technique],
                           **{c: r.runs[0].experiment.ratings.get(c) for c in ev.CRITERIA}} for r in rows]
                         ).astype({c: "Int64" for c in ev.CRITERIA})
    edited = st.data_editor(empty, hide_index=True, width="stretch", disabled=["Technique"],
                            key=f"rate_{rows[0].runs[0].experiment.id}",
                            column_config={c: st.column_config.NumberColumn(min_value=1, max_value=5, step=1)
                                           for c in ev.CRITERIA})
    c1, c2 = st.columns([1, 1])
    if c1.button("Save ratings"):
        for row, rec in zip(rows, edited.to_dict("records")):
            scores = {c: int(rec[c]) for c in ev.CRITERIA if not pd.isna(rec[c])}
            row.runs[0].experiment.ratings = scores
            lab.history.annotate(row.runs[0].experiment.id, ratings=scores)
        st.toast("Ratings saved")
    c2.download_button("Download these runs (CSV)", to_csv([r.experiment for row in rows for r in row.runs]),
                       "prompt_comparison.csv", "text/csv")
