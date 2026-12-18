"""Colours and CSS. Fonts and widget colours are in .streamlit/config.toml."""
from __future__ import annotations

import streamlit as st

ORANGE, VIOLET = "#f2883a", "#8f7cf7"
TEXT, MUTED, LINE, PANEL = "#e9e7e2", "#a09fa8", "#2d2e36", "#1b1c21"
GOOD, BAD = "#58c08a", "#ee6f6a"

CSS = f"""
<style>
.block-container {{ max-width: 1240px; padding-top: 3.2rem; padding-bottom: 4rem; }}
h1 {{ font-weight: 800 !important; letter-spacing: -0.03em; font-size: 2.15rem !important; padding-bottom: .2rem !important; }}
h2, h3 {{ letter-spacing: -0.015em; }}
h3 {{ font-size: 1.15rem !important; }}
.pl-lead {{ color: {MUTED}; font-size: 1.02rem; line-height: 1.6; max-width: 70ch; margin: 0 0 1.4rem; }}
.pl-status {{ font-size: .84rem; line-height: 1.55; color: {MUTED}; }}
.pl-status strong {{ color: {TEXT}; font-weight: 600; overflow-wrap: anywhere; }}
.pl-strip {{ display: flex; flex-wrap: wrap; gap: 8px 26px; padding: 10px 0 4px; font-size: .86rem; color: {MUTED}; }}
.pl-strip span b {{ color: {TEXT}; font-weight: 600; font-variant-numeric: tabular-nums; }}
.pl-stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 1px; background: {LINE};
  border: 1px solid {LINE}; border-radius: 12px; overflow: hidden; margin: 4px 0 18px; }}
.pl-stats div {{ background: {PANEL}; padding: 14px 18px; }}
.pl-stats b {{ display: block; font-size: 1.55rem; font-weight: 700; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }}
.pl-stats span {{ color: {MUTED}; font-size: .84rem; }}
.pl-tokens {{ font-family: 'JetBrains Mono', monospace; font-size: .95rem; line-height: 2.1; overflow-wrap: anywhere;
  background: {PANEL}; border: 1px solid {LINE}; border-radius: 12px; padding: 16px 18px; max-height: 340px; overflow-y: auto; }}
.pl-tokens i {{ font-style: normal; padding: 3px 1px; border-radius: 4px; white-space: pre-wrap; }}
.pl-tokens i:nth-of-type(odd) {{ background: rgba(242,136,58,.24); }}
.pl-tokens i:nth-of-type(even) {{ background: rgba(143,124,247,.28); }}
.pl-window {{ display: flex; height: 26px; border-radius: 8px; overflow: hidden; background: {PANEL}; border: 1px solid {LINE}; }}
.pl-window i {{ display: block; min-width: 2px; }}
.pl-key {{ display: flex; flex-wrap: wrap; gap: 6px 20px; margin-top: 8px; font-size: .86rem; color: {MUTED}; }}
.pl-key i {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 7px; }}
.pl-fig {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 12px; padding: 18px; margin: 6px 0 16px; overflow-x: auto; }}
.pl-fig svg {{ display: block; width: 100%; min-width: 560px; height: auto; max-width: 860px; margin: 0 auto; }}
[data-testid="stForm"], [data-testid="stExpander"] details {{ border-color: {LINE}; }}
.stButton button, .stFormSubmitButton button, .stDownloadButton button {{ transition: filter .15s ease, border-color .15s ease; font-weight: 600; }}
button[kind="primary"], button[kind="primaryFormSubmit"] {{ color: #1c0f04 !important; }}
button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover {{ filter: brightness(1.08); }}
@media (max-width: 640px) {{ .block-container {{ padding: 3.2rem 1rem 3rem; }} h1 {{ font-size: 1.7rem !important; }} }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation-duration: .01ms !important; }} }}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
