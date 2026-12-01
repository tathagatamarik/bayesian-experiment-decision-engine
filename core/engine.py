"""Experiment analysis engine (headless, no Streamlit imports)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from config import settings
from core.validation import validate_arm
from models.statistical_models import (
    beta_posterior,
    decision_metrics,
    nig_posterior,
)


@dataclass
class ArmData:
    name: str
    visitors: int
    conversions: int
    order_values: np.ndarray = field(default_factory=lambda: np.array([]))


@dataclass
class PriorConfig:
    alpha: float = settings.PRIOR_ALPHA
    beta: float = settings.PRIOR_BETA
    mu0: float = settings.NIG_MU0
    kappa0: float = settings.NIG_KAPPA0
    a0: float = settings.NIG_A0
    b0: float = settings.NIG_B0


@dataclass
class AnalysisResult:
    table: pd.DataFrame
    draws: np.ndarray          # (S, K) posterior draws of the chosen metric
    lift_draws: np.ndarray     # (S, K) relative lift vs control
    decision: str
    winner: str
    threshold: float
    metric: str


def posterior_draws(arms: list[ArmData], metric: str, prior: PriorConfig,
                    n_draws: int, rng: np.random.Generator) -> np.ndarray:
    cols = []
    for arm in arms:
        bp = beta_posterior(arm.conversions, arm.visitors, prior.alpha, prior.beta)
        theta = bp.sample(n_draws, rng)
        if metric == "conversion":
            cols.append(theta)
        elif metric == "rpv":
            nig = nig_posterior(arm.order_values, prior.mu0, prior.kappa0, prior.a0, prior.b0)
            cols.append(theta * nig.sample_mean_value(n_draws, rng))
        else:
            raise ValueError(f"Unknown metric: {metric}")
    return np.column_stack(cols)


def frequentist_pvalue(control: ArmData, arm: ArmData) -> float:
    """Two-sided pooled two-proportion z-test (benchmark only)."""
    n1, n2 = control.visitors, arm.visitors
    if n1 == 0 or n2 == 0:
        return float("nan")
    p1, p2 = control.conversions / n1, arm.conversions / n2
    p = (control.conversions + arm.conversions) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (p2 - p1) / se
    return float(2 * stats.norm.sf(abs(z)))


def analyse(arms: list[ArmData], metric: str = "conversion", threshold: float = 0.0005,
            prior: PriorConfig | None = None, n_draws: int = settings.POSTERIOR_DRAWS,
            seed: int = settings.DEFAULT_SEED) -> AnalysisResult:
    """Full Bayesian read-out. The first arm is treated as control.

    Decision rule (expected-loss stopping): ship arm k* = argmin_k E[loss_k]
    once E[loss_k*] < threshold; otherwise keep collecting data.
    """
    if len(arms) < 2:
        raise ValueError("Need at least two arms.")
    for a in arms:
        validate_arm(a.visitors, a.conversions, a.order_values, metric)
    if threshold <= 0:
        raise ValueError("Threshold must be positive.")
    prior = prior or PriorConfig()
    rng = np.random.default_rng(seed)

    draws = posterior_draws(arms, metric, prior, n_draws, rng)
    dm = decision_metrics(draws)
    lift = draws / draws[:, [0]] - 1.0

    rows = []
    for k, arm in enumerate(arms):
        lo, hi = np.quantile(draws[:, k], [0.025, 0.975])
        llo, lhi = np.quantile(lift[:, k], [0.025, 0.975])
        rows.append({
            "variant": arm.name,
            "visitors": arm.visitors,
            "conversions": arm.conversions,
            "observed_rate": arm.conversions / arm.visitors if arm.visitors else np.nan,
            "posterior_mean": float(draws[:, k].mean()),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "lift_mean": float(lift[:, k].mean()) if k else 0.0,
            "lift_ci_low": float(llo) if k else 0.0,
            "lift_ci_high": float(lhi) if k else 0.0,
            "p_best": float(dm["p_best"][k]),
            "expected_loss": float(dm["expected_loss"][k]),
            "freq_p_value": frequentist_pvalue(arms[0], arm) if k else np.nan,
        })
    table = pd.DataFrame(rows)
    k_star = int(np.argmin(dm["expected_loss"]))
    winner = arms[k_star].name
    if dm["expected_loss"][k_star] < threshold:
        decision = f"Ship {winner}"
    else:
        decision = "Continue collecting data"
    return AnalysisResult(table, draws, lift, decision, winner, threshold, metric)


def cumulative_trajectory(daily: pd.DataFrame, prior: PriorConfig | None = None,
                          n_draws: int = 20_000, seed: int = settings.DEFAULT_SEED) -> pd.DataFrame:
    """Day-by-day P(best) and expected loss on conversion, from a daily
    aggregate frame with columns date, variant, visitors, conversions."""
    prior = prior or PriorConfig()
    rng = np.random.default_rng(seed)
    variants = list(dict.fromkeys(daily["variant"]))
    piv = (daily.pivot_table(index="date", columns="variant",
                             values=["visitors", "conversions"], aggfunc="sum")
           .sort_index().cumsum())
    out = []
    for date, row in piv.iterrows():
        cols = []
        for v in variants:
            bp = beta_posterior(int(row[("conversions", v)]), int(row[("visitors", v)]),
                                prior.alpha, prior.beta)
            cols.append(bp.sample(n_draws, rng))
        dm = decision_metrics(np.column_stack(cols))
        for k, v in enumerate(variants):
            out.append({"date": date, "variant": v, "p_best": dm["p_best"][k],
                        "expected_loss": dm["expected_loss"][k]})
    return pd.DataFrame(out)
