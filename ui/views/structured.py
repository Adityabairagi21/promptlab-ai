from __future__ import annotations

import pandas as pd
import streamlit as st

from promptlab import prompts
from promptlab import structured as so
from ui.components import get_lab, guard, header, notes_box, params_panel, run_facts, system_box

TEMPLATE = "Topic: {{topic}}\nIn one line: {{summary}}\nUse it when: {{use_case}}"


def format_options(key: str, formats: list[str] | None = None) -> dict:
    """Format picker shared with the comparison page. Returns keyword arguments for the structured functions."""
    fmt = st.segmented_control("Output format", formats or list(so.FORMATS), default="json", key=f"{key}_fmt",
                               format_func=so.FORMATS.get) or "json"
    opts: dict = {"fmt": fmt, "schema": so.StructuredAnswer, "columns": None, "template": ""}
    if fmt == "json":
        if st.toggle("Use my own fields", key=f"{key}_own"):
            df = st.data_editor(pd.DataFrame([("definition", "text"), ("examples", "list of text"),
                                              ("difficulty", "number")], columns=["Field", "Type"]),
                                num_rows="dynamic", hide_index=True, width="stretch", key=f"{key}_fields",
                                column_config={"Type": st.column_config.SelectboxColumn(options=list(so.FIELD_TYPES))})
            opts["fields"] = [(str(f), str(t)) for f, t in df.dropna().itertuples(index=False) if str(f).strip()]
        else:
            st.caption("Fields: title (text), summary (text), key_points (list of text).")
    elif fmt == "table":
        cols = st.text_input("Columns, separated by commas", "Concept, Meaning, Example", key=f"{key}_cols")
        opts["columns"] = [c.strip() for c in cols.split(",") if c.strip()]
    elif fmt == "template":
        opts["template"] = st.text_area("Template", TEMPLATE, height=110, key=f"{key}_tpl",
                                        help="Write placeholders as {{name}}.")
    return opts


def finish_options(opts: dict) -> dict:
    """Build the Pydantic schema. Raises ValueError for invalid field names."""
    opts = dict(opts)
    if "fields" in opts:
        opts["schema"] = so.build_schema(opts.pop("fields"))
    return opts


def render() -> None:
    lab = get_lab()
    header("Structured prompting", "Ask for an exact output format, then check that the model followed it. Programs can "
                                   "only use an answer whose shape they can rely on.")
    left, right = st.columns([1.6, 1], gap="large")
    with right:
        params = params_panel(lab, "str", max_tokens=384, temperature=0.2)
        repair = st.toggle("Ask for a correction if the format is wrong", value=True,
                           help="Sends the validation errors back to the model once.")
    with left:
        task = st.text_area("Task", "Compare Python and Java.", height=80)
        opts = format_options("str")
        system = system_box("str")
        go = st.button("Run prompt", type="primary")
    if go:
        with guard():
            o = finish_options(opts)
            msgs = prompts.structured(task, so.instructions(**o), system)
            st.session_state["str_run"] = (o, lab.run_structured(msgs, params, repair=repair, **o))
    if "str_run" not in st.session_state:
        st.info("Run the prompt to see the validated result.")
        return
    o, res = st.session_state["str_run"]
    v = res.validation
    if v.ok:
        st.success(f"Valid {so.FORMATS[o['fmt']]}" + (" after one correction" if res.attempts > 1 else " on the first try")
                   + (", checked with Pydantic." if o["fmt"] == "json" else "."))
    else:
        st.error(f"The reply does not match the {so.FORMATS[o['fmt']]} format"
                 + (", even after one correction." if res.attempts > 1 else "."))
        st.markdown("\n".join(f"- {e}" for e in v.errors))
    for n in v.notes:
        st.caption(n)
    with st.container(border=True):
        if v.ok and o["fmt"] == "json":
            st.json(v.data)
        elif v.ok and o["fmt"] == "table":
            st.dataframe(v.data, hide_index=True, width="stretch")
        elif v.ok and o["fmt"] == "markdown":
            st.markdown(v.data)
        else:
            st.code(res.run.result.text or "(no text)", language=None, wrap_lines=True)
    run_facts(res.run)
    with st.expander("Raw reply and exact prompt"):
        st.code(res.run.result.text, language=None, wrap_lines=True)
        st.code(res.run.experiment.prompt, language=None, wrap_lines=True)
    notes_box(lab, res.run, "str")
