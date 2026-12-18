"""Plotly figures."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from promptlab.prompts import TECHNIQUES
from ui.theme import LINE, MUTED, ORANGE, PANEL, TEXT, VIOLET

VIOLET_SCALE = [[0, PANEL], [0.5, "#5a4bb0"], [1, "#b9adff"]]


def _style(fig: go.Figure, height: int, title: str = "", legend: bool = False) -> go.Figure:
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Manrope, sans-serif", color=TEXT, size=13), showlegend=legend,
                      title=dict(text=title, font=dict(size=14), x=0, y=0.98, yanchor="top", yref="container"),
                      margin=dict(l=8, r=12, t=72 if legend else 40, b=8),
                      legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0, font=dict(color=MUTED)),
                      hoverlabel=dict(bgcolor=PANEL, bordercolor=LINE, font_color=TEXT))
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE, automargin=True)
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE, automargin=True)
    return fig


def quality(rows: list[dict]) -> go.Figure:
    """rows: {"technique", "relevance", "accuracy", "completeness", "format_consistency"}; None is left out."""
    names = {"relevance": "Relevance", "accuracy": "Accuracy", "completeness": "Completeness",
             "format_consistency": "Format consistency"}
    colors = [ORANGE, VIOLET, "#4fb3bf", "#d3cfc5"]
    fig = go.Figure()
    for (key, label), color in zip(names.items(), colors):
        pts = [(TECHNIQUES[r["technique"]], r[key] * 100) for r in rows if r.get(key) is not None]
        if pts:
            fig.add_bar(x=[p[0] for p in pts], y=[p[1] for p in pts], name=label, marker_color=color,
                        text=["" if p[1] else "0" for p in pts], textposition="outside", textfont_size=11, cliponaxis=False,
                        hovertemplate="%{x}: %{y:.0f}%<extra>" + label + "</extra>")
    fig.update_yaxes(range=[0, 112], tickvals=[0, 25, 50, 75, 100], ticksuffix="%")
    fig.update_layout(barmode="group", bargap=0.3)
    return _style(fig, 360, "Automatic scores (heuristic)", legend=True)


def token_bars(labels: list[str], inputs: list[float], outputs: list[float], title: str = "Tokens per run") -> go.Figure:
    fig = go.Figure()
    fig.add_bar(y=labels, x=inputs, name="Input", orientation="h", marker_color=VIOLET)
    fig.add_bar(y=labels, x=outputs, name="Output", orientation="h", marker_color=ORANGE)
    fig.update_layout(barmode="stack", bargap=0.4, legend_traceorder="normal")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _style(fig, 120 + 42 * len(labels), title, legend=True)


def simple_bars(labels: list[str], values: list[float], title: str, suffix: str = "", fmt: str = ".1f",
                color: str = ORANGE) -> go.Figure:
    fig = go.Figure(go.Bar(y=labels, x=values, orientation="h", marker_color=color, cliponaxis=False,
                           text=[f"{v:{fmt}}{suffix}" for v in values], textposition="outside"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(range=[0, max([*values, 0.001]) * 1.18], ticksuffix=suffix)
    fig.update_layout(bargap=0.4)
    return _style(fig, 90 + 42 * len(labels), title)


def next_token(tokens: list[str], probs: list[float]) -> go.Figure:
    shown = [repr(t)[1:-1].replace(" ", "\u2423") for t in tokens]  # make the leading space visible
    labels = [f"{i + 1}.  {t}" for i, t in enumerate(shown)]
    return simple_bars(labels, [p * 100 for p in probs], "Probability of the next token", "%", color=VIOLET)


def matrix(values, x: list[str], y: list[str], title: str, x_title: str, y_title: str, height: int = 460) -> go.Figure:
    n, m = len(y), len(x)
    fig = go.Figure(go.Heatmap(z=values, colorscale=VIOLET_SCALE, showscale=True, zmin=0,
                               colorbar=dict(thickness=10, outlinewidth=0),
                               hovertemplate="%{z:.2f}<extra></extra>"))
    fig.update_xaxes(tickvals=list(range(m)), ticktext=x, title=x_title, showgrid=False)
    fig.update_yaxes(tickvals=list(range(n)), ticktext=y, title=y_title, autorange="reversed", showgrid=False)
    return _style(fig, height, title)


def positional(length: int = 50, dim: int = 64) -> go.Figure:
    pos, i = np.arange(length)[:, None], np.arange(dim)[None, :]
    angle = pos / np.power(10000, (2 * (i // 2)) / dim)
    pe = np.where(i % 2 == 0, np.sin(angle), np.cos(angle))
    fig = go.Figure(go.Heatmap(z=pe, colorscale=[[0, VIOLET], [0.5, PANEL], [1, ORANGE]], zmin=-1, zmax=1,
                               colorbar=dict(thickness=10, outlinewidth=0),
                               hovertemplate="position %{y}, dimension %{x}: %{z:.2f}<extra></extra>"))
    fig.update_xaxes(title="Embedding dimension", showgrid=False)
    fig.update_yaxes(title="Position in the text", autorange="reversed", showgrid=False)
    return _style(fig, 380, "Sinusoidal positional encoding")


def window_chart(used: int, windows: dict[str, int]) -> go.Figure:
    share = [min(100.0, used / w * 100) for w in windows.values()]
    labels = [f"{k} ({w:,})" for k, w in windows.items()]
    return simple_bars(labels, share, f"Share of the context window used by {used:,} tokens", "%", ".3g", VIOLET)
