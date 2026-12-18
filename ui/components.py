"""Interface pieces shared by several pages."""
from __future__ import annotations

import html
import sqlite3
from contextlib import contextmanager

import pandas as pd
import streamlit as st

from promptlab.config import DATA_DIR
from promptlab.lab import PromptLab, Run, create_lab
from promptlab.llm import LLMError
from promptlab.personas import PersonaStore
from promptlab.prompts import DEFAULT_SYSTEM
from promptlab.schemas import Example, GenerationParams

PARAM_LABELS = {"temperature": "Temperature", "max_tokens": "Maximum output tokens", "top_p": "Top-p", "top_k": "Top-k",
                "repetition_penalty": "Repetition penalty", "frequency_penalty": "Frequency penalty",
                "presence_penalty": "Presence penalty", "seed": "Seed"}


@st.cache_resource(show_spinner="Starting the laboratory...")
def get_lab() -> PromptLab:
    return create_lab()


def get_personas() -> PersonaStore:
    return PersonaStore(DATA_DIR / "personas.json")


def esc(x) -> str:
    return html.escape(str(x))


def header(title: str, lead: str) -> None:
    st.title(title, anchor=False)
    st.markdown(f'<p class="pl-lead">{esc(lead)}</p>', unsafe_allow_html=True)


def model_status(lab: PromptLab) -> None:
    where = "Runs on this computer, no API key" if lab.client.provider == "local" else f"Through {lab.client.label}"
    st.markdown(f'<div class="pl-status"><strong>{esc(lab.client.model)}</strong><br>{esc(where)}<br>'
                f'Context window {lab.client.context_window:,} tokens</div>', unsafe_allow_html=True)


def stats(items: list[tuple[str, str]]) -> None:
    st.markdown('<div class="pl-stats">' + "".join(f"<div><b>{esc(v)}</b><span>{esc(k)}</span></div>" for k, v in items)
                + "</div>", unsafe_allow_html=True)


@contextmanager
def guard(message: str = "The model is working..."):
    """Spinner plus friendly errors for anything that can go wrong in a run."""
    try:
        with st.spinner(message, show_time=True):
            yield
    except (LLMError, ValueError) as exc:  # PromptError, PromptTooLarge and Pydantic errors are ValueErrors
        st.error(str(exc))
    except sqlite3.Error:
        st.error("The experiment history could not be written. Check that the data folder is not read-only.")


def params_panel(lab: PromptLab, key: str, max_tokens: int = 256, temperature: float = 0.7) -> GenerationParams:
    """Only shows controls the selected provider really uses."""
    ok = lab.client.supported_params
    v: dict = {}
    v["temperature"] = st.slider("Temperature", 0.0, 2.0, temperature, 0.1, key=f"{key}_t",
                                 help="0 always picks the most likely token. Higher values allow less likely tokens.")
    v["max_tokens"] = st.slider("Maximum output tokens", 16, 1024, max_tokens, 16, key=f"{key}_m",
                                help="A hard stop. The model does not plan its answer to fit.")
    with st.expander("More parameters"):
        if "top_p" in ok:
            v["top_p"] = st.slider("Top-p", 0.05, 1.0, 1.0, 0.05, key=f"{key}_p",
                                   help="Sample only from the smallest set of tokens whose probabilities add up to p.")
        if "top_k" in ok:
            v["top_k"] = st.number_input("Top-k (0 = off)", 0, 200, 0, key=f"{key}_k",
                                         help="Sample only from the k most likely tokens.")
        if "repetition_penalty" in ok:
            v["repetition_penalty"] = st.slider("Repetition penalty", 1.0, 1.5, 1.0, 0.05, key=f"{key}_r")
        if "frequency_penalty" in ok:
            v["frequency_penalty"] = st.slider("Frequency penalty", -2.0, 2.0, 0.0, 0.1, key=f"{key}_f")
        if "presence_penalty" in ok:
            v["presence_penalty"] = st.slider("Presence penalty", -2.0, 2.0, 0.0, 0.1, key=f"{key}_pp")
        if "seed" in ok:
            v["seed"] = st.number_input("Seed (empty = random)", 0, 2**31 - 1, None, key=f"{key}_s",
                                        help="The same seed and settings repeat the same sampling.")
        missing = [PARAM_LABELS[p] for p in PARAM_LABELS if p not in ok]
        if missing:
            st.caption(f"Not available with {lab.client.label}: {', '.join(missing)}.")
    return GenerationParams(**v)


def system_box(key: str, value: str = DEFAULT_SYSTEM) -> str:
    return st.text_area("System instruction", value, height=80, key=f"{key}_sys",
                        help="Sets the model's role and rules before it sees your prompt.")


def run_facts(run: Run) -> None:
    r = run.result
    source = "reported by the model" if r.usage.source == "reported" else "estimated"
    st.markdown(f'<div class="pl-strip"><span><b>{r.latency_s:.1f} s</b> latency</span>'
                f'<span><b>{r.usage.input_tokens:,}</b> input tokens</span>'
                f'<span><b>{r.usage.output_tokens:,}</b> output tokens</span><span>Tokens {source}</span>'
                f'<span>{esc(r.model)}</span></div>', unsafe_allow_html=True)
    if r.truncated:
        st.warning("The answer was cut off at the output limit. Increase the maximum output tokens.")
    if r.ignored_params:
        names = ", ".join(PARAM_LABELS[p].lower() for p in r.ignored_params)
        st.caption(f"Not used in this run: {names}."
                   + (" At temperature 0 nothing is sampled." if r.sent_params.get("temperature") == 0 else ""))


def show_run(run: Run, prompt_open: bool = False) -> None:
    with st.container(border=True):
        st.markdown(run.result.text or "*The model returned no text.*")
    run_facts(run)
    with st.expander("Exact prompt sent to the model", expanded=prompt_open):
        st.code(run.experiment.prompt, language=None, wrap_lines=True)


def notes_box(lab: PromptLab, run: Run, key: str) -> None:
    """Lets the user record what they observed for a saved run."""
    with st.form(f"{key}_notes_{run.experiment.id}", border=False):
        text = st.text_area("Your observations", run.experiment.observations, height=80,
                            placeholder="What did you notice about this answer?")
        if st.form_submit_button("Save observations"):
            lab.history.annotate(run.experiment.id, observations=text)
            run.experiment.observations = text
            st.toast(f"Saved to {run.experiment.id}")


def examples_editor(key: str, default: list[tuple[str, str]]) -> list[Example]:
    df = st.data_editor(pd.DataFrame(default, columns=["Input", "Output"]), num_rows="dynamic", width="stretch",
                        hide_index=True, key=f"{key}_ex",
                        column_config={"Input": st.column_config.TextColumn(width="medium"),
                                       "Output": st.column_config.TextColumn(width="large")})
    rows = [(str(a or "").strip(), str(b or "").strip()) for a, b in df.fillna("").itertuples(index=False)]
    half = sum(bool(a) != bool(b) for a, b in rows)
    if half:
        st.caption(f"{half} incomplete example(s) will be skipped.")
    return [Example(input=a, output=b) for a, b in rows if a and b]


def lines(text: str) -> list[str]:
    return [x.strip() for x in text.splitlines() if x.strip()]


def pct(v: float | None) -> str:
    return "not measured" if v is None else f"{v * 100:.0f}%"
