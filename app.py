"""PromptLab AI. Run with: streamlit run app.py"""
from __future__ import annotations

import streamlit as st

from promptlab.config import ROOT, ConfigError
from ui import theme
from ui.components import get_lab, model_status
from ui.views import (chat, compare, contextual, demos, few_shot, fundamentals, history, home, personas, structured,
                      temperature, tokens, zero_shot)


def page(view, title: str, icon: str, path: str, default: bool = False):
    return st.Page(view.render, title=title, icon=f":material/{icon}:", url_path=path, default=default)


st.set_page_config(page_title="PromptLab AI", page_icon=":material/experiment:", layout="wide")
theme.inject()
st.logo(str(ROOT / "ui" / "logo.svg"), size="large")

nav = st.navigation({
    "": [page(home, "Home", "home", "home", default=True)],
    "Laboratory": [page(chat, "AI chat", "forum", "chat"),
                   page(compare, "Prompt comparison", "balance", "compare"),
                   page(temperature, "Temperature playground", "thermostat", "temperature"),
                   page(tokens, "Token explorer", "data_array", "tokens")],
    "Prompt techniques": [page(zero_shot, "Zero-shot", "looks_one", "zero-shot"),
                          page(few_shot, "Few-shot", "format_list_numbered", "few-shot"),
                          page(contextual, "Contextual", "description", "contextual"),
                          page(structured, "Structured", "data_object", "structured"),
                          page(personas, "System instructions", "tune", "system-instructions")],
    "Learn and record": [page(fundamentals, "Transformer fundamentals", "school", "fundamentals"),
                         page(demos, "Demo experiments", "science", "demo-experiments"),
                         page(history, "Experiment history", "history", "history")],
}, expanded=True)

try:
    lab = get_lab()
except ConfigError as exc:
    st.title("Finish the setup")
    st.error(str(exc))
    st.markdown("Edit the `.env` file in the project folder, then restart the app. `.env.example` lists every setting.")
    st.stop()

with st.sidebar:
    model_status(lab)

nav.run()
