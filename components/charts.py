"""Plotly chart builders (pure functions returning figures)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from components.theme import ACCENT, GREY, NAVY, NEG, POS, SERIES, SLATE


def posterior_density(draws: np.ndarray, names: list[str], xlabel: str) -> go.Figure:
    fig = go.Figure()
    lo, hi = np.quantile(draws, [0.001, 0.999])
    grid = np.linspace(lo, hi, 300)
    for k, name in enumerate(names):
        hist, edges = np.histogram(draws[:, k], bins=grid, density=True)
        centres = (edges[:-1] + edges[1:]) / 2
        fig.add_trace(go.Scatter(x=centres, y=hist, name=name, mode="lines",
                                 line=dict(width=2, color=SERIES[k % len(SERIES)]),
                                 fill="tozeroy", opacity=0.6))
    fig.update_layout(height=320, xaxis_title=xlabel, yaxis_title="Posterior density")
    return fig


def lift_distribution(lift: np.ndarray, name: str) -> go.Figure:
    lo, hi = np.quantile(lift, [0.025, 0.975])
    hist, edges = np.histogram(lift, bins=120, density=True)
    centres = (edges[:-1] + edges[1:]) / 2
    colors = [POS if c > 0 else NEG for c in centres]
    fig = go.Figure(go.Bar(x=centres * 100, y=hist, marker_color=colors, marker_line_width=0,
                           opacity=0.75, name="Relative lift"))
    for v in (lo, hi):
        fig.add_vline(x=v * 100, line=dict(color=NAVY, dash="dot", width=1))
    fig.update_layout(height=300, bargap=0, showlegend=False,
                      xaxis_title=f"Relative lift of {name} vs control (%)", yaxis_title="Density",
                      title=dict(text=f"95% credible interval: {lo:+.2%} to {hi:+.2%}", font=dict(size=12)))
    return fig


def trajectory(traj: pd.DataFrame, value: str, ylabel: str, threshold: float | None = None) -> go.Figure:
    fig = go.Figure()
    for k, (v, g) in enumerate(traj.groupby("variant", sort=False)):
        fig.add_trace(go.Scatter(x=g["date"], y=g[value], name=v, mode="lines",
                                 line=dict(width=2, color=SERIES[k % len(SERIES)])))
    if threshold is not None:
        fig.add_hline(y=threshold, line=dict(color=SLATE, dash="dash", width=1),
                      annotation_text="threshold", annotation_position="top left")
        fig.update_yaxes(type="log")
    fig.update_layout(height=300, yaxis_title=ylabel)
    return fig


def rule_bars(summary: pd.DataFrame, col: str, title: str, pct: bool = True) -> go.Figure:
    fmt = ".1%" if pct else ",.0f"
    fig = go.Figure(go.Bar(x=summary[col], y=summary["rule"], orientation="h",
                           marker_color=[GREY, NEG, "#A07D3B", ACCENT],
                           text=[format(v, fmt) for v in summary[col]], textposition="outside",
                           cliponaxis=False))
    fig.update_layout(height=230, title=dict(text=title, font=dict(size=12)), showlegend=False,
                      margin=dict(l=170, r=60, t=40, b=30))
    fig.update_xaxes(range=[0, float(summary[col].max()) * 1.18 or 1])
    if pct:
        fig.update_xaxes(tickformat=".0%")
    return fig


def regret_curves(visitors: np.ndarray, policies: dict) -> go.Figure:
    fig = go.Figure()
    colors = {"Uniform split": GREY, "Thompson sampling": ACCENT, "Explore-then-commit": NAVY}
    for name, r in policies.items():
        fig.add_trace(go.Scatter(x=visitors, y=r["cum_regret"], name=name, mode="lines",
                                 line=dict(width=2.2, color=colors.get(name))))
    fig.update_layout(height=330, xaxis_title="Visitors", yaxis_title="Expected cumulative lost conversions")
    return fig


def cost_curve(grid: pd.DataFrame, best: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=grid["threshold"], y=grid["in_test_cost"], name="In-test cost",
                             mode="lines", line=dict(color=GREY, width=2)))
    fig.add_trace(go.Scatter(x=grid["threshold"], y=grid["post_decision_cost"], name="Post-decision cost",
                             mode="lines", line=dict(color="#A07D3B", width=2)))
    fig.add_trace(go.Scatter(
        x=grid["threshold"], y=grid["total_cost"], name="Total expected cost", mode="lines+markers",
        line=dict(color=NAVY, width=2.5),
        error_y=dict(type="data", array=1.96 * grid["total_cost_se"], color=SLATE, thickness=1)))
    fig.add_vline(x=best, line=dict(color=ACCENT, dash="dot"))
    fig.update_xaxes(type="log", title="Expected-loss threshold (absolute, per visitor)")
    fig.update_layout(height=360, yaxis_title="Expected cost (currency units)")
    return fig


def tornado(df: pd.DataFrame) -> go.Figure:
    base = df["base"].iloc[0]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=df["parameter"], x=df["low"] - base, base=base, orientation="h",
                         name="-20%", marker_color="#7A93B8"))
    fig.add_trace(go.Bar(y=df["parameter"], x=df["high"] - base, base=base, orientation="h",
                         name="+20%", marker_color=NAVY))
    fig.add_vline(x=base, line=dict(color=SLATE, width=1))
    fig.update_layout(barmode="overlay", height=280, xaxis_title="Mean days to decision")
    return fig
