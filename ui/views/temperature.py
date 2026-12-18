from __future__ import annotations

import pandas as pd
import streamlit as st

from promptlab import evaluation as ev
from promptlab import prompts
from promptlab.schemas import GenerationParams
from ui.components import PARAM_LABELS, get_lab, guard, header, pct, run_facts, system_box

EDITABLE = ["temperature", "top_p", "max_tokens", "top_k", "repetition_penalty", "frequency_penalty", "presence_penalty"]
DEFAULTS = {"top_p": 1.0, "max_tokens": 96, "top_k": 0, "repetition_penalty": 1.0, "frequency_penalty": 0.0,
            "presence_penalty": 0.0}
LIMITS = {"temperature": (0.0, 2.0, 0.1), "top_p": (0.05, 1.0, 0.05), "max_tokens": (16, 1024, 16), "top_k": (0, 200, 1),
          "repetition_penalty": (0.5, 2.0, 0.05), "frequency_penalty": (-2.0, 2.0, 0.1), "presence_penalty": (-2.0, 2.0, 0.1)}


def explain(label: str, params: dict, texts: list[str]) -> str:
    """A sentence built from what was measured in these runs."""
    if len(set(texts)) == 1 and len(texts) > 1:
        out = f"all {len(texts)} answers are identical"
    elif len(texts) > 1:
        out = f"the answers share {pct(ev.word_overlap(texts))} of their words on average"
    else:
        out = "one answer, so variation was not measured"
    if params.get("temperature") == 0:
        out += "; at temperature 0 the most likely token is always chosen"
    return f"- **{label}:** {out}."


def render() -> None:
    lab = get_lab()
    header("Temperature playground", "Send one prompt under several settings. Repeat each setting a few times: "
                                     "temperature changes how much the answers vary, which one answer cannot show.")
    names = [p for p in EDITABLE if p in lab.client.supported_params]
    prompt = st.text_area("Prompt", "Write a one-sentence slogan for a small coffee shop near a university.", height=80)
    system = system_box("temp")
    st.markdown("**Settings to compare** (one column of results per row, up to 4)")
    table = pd.DataFrame([{**{n: DEFAULTS.get(n) for n in names}, "temperature": t} for t in (0.0, 0.7, 1.3)])[names]
    cfg = {n: st.column_config.NumberColumn(PARAM_LABELS[n], min_value=LIMITS[n][0], max_value=LIMITS[n][1],
                                            step=LIMITS[n][2], required=True) for n in names}
    grid = st.data_editor(table, num_rows="dynamic", hide_index=True, width="stretch", column_config=cfg, key="temp_grid")
    missing = [PARAM_LABELS[p] for p in EDITABLE if p not in names]
    if missing:
        st.caption(f"Not available with {lab.client.label}, so not shown: {', '.join(missing)}.")
    c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
    repeats = c1.number_input("Answers per setting", 1, 5, 3)
    if c2.button("Run all settings", type="primary"):
        with guard("Running every setting..."):
            rows = grid.dropna().to_dict("records")
            if not 1 <= len(rows) <= 4:
                raise ValueError("Enter between 1 and 4 complete settings.")
            msgs, results = prompts.zero_shot(prompt, system), []
            for row in rows:
                row = {k: int(v) if k in ("max_tokens", "top_k") else round(float(v), 3) for k, v in row.items()}
                p = GenerationParams(**row)
                label = ", ".join([f"temperature {p.temperature:g}"] + [
                    f"{PARAM_LABELS[k].lower()} {v:g}" for k, v in row.items() if k != "temperature" and v != DEFAULTS[k]])
                results.append((label, [lab.run("Temperature test", msgs, p, observations=label) for _ in range(repeats)]))
            st.session_state["temp_run"] = results
    if "temp_run" not in st.session_state:
        st.info("Run the settings to see the answers side by side.")
        return
    results = st.session_state["temp_run"]
    for col, (label, runs) in zip(st.columns(len(results)), results):
        with col:
            st.subheader(label[0].upper() + label[1:], anchor=False)
            for r in runs:
                with st.container(border=True):
                    st.markdown(r.result.text or "*no text*")
            run_facts(runs[-1])
    st.subheader("What changed", anchor=False)
    st.markdown("\n".join(explain(lbl, r[0].result.sent_params, [x.result.text for x in r]) for lbl, r in results))
    st.markdown("""
**How to read this.** Before choosing each token the model turns its scores into probabilities. Temperature divides the scores first:
below 1 the favourites get even more likely, above 1 the unlikely tokens catch up. Top-p then removes the long tail of unlikely
tokens. High temperature adds variety, not creativity or knowledge, and very high values produce nonsense.
""")
    st.caption("Word overlap is measured on the exact words. Two answers with the same meaning can still score low.")
