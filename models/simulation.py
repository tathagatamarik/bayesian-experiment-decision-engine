"""Vectorised Monte Carlo simulators.

1. simulate_two_arm      - daily-peeking A/B test, comparing four stopping rules
2. simulate_bandit       - uniform split vs Thompson sampling vs explore-then-commit
3. sensitivity_tornado   - one-at-a-time sensitivity of time-to-decision

Two-arm posteriors use the Beta posterior's normal approximation inside the
simulation loop (closed-form expected loss) so 10^4 replications x 60 looks
run in well under a second. tests/test_models.py checks that approximation
against Monte Carlo on the exact Beta posteriors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from models.statistical_models import normal_expected_loss

RULES = ["Fixed-horizon z-test", "Peeking z-test", "Peeking P(best) > 95%", "Expected-loss rule"]


def _beta_moments(s: np.ndarray, n: np.ndarray, a0: float, b0: float):
    a = a0 + s
    b = b0 + n - s
    mean = a / (a + b)
    var = a * b / ((a + b) ** 2 * (a + b + 1))
    return mean, var


def simulate_two_arm(p_a: float, p_b, visitors_per_look: int, n_looks: int, reps: int = 4000,
                     alpha: float = 0.05, p_best_cut: float = 0.95, threshold: float = 0.0005,
                     a0: float = 1.0, b0: float = 1.0, seed: int = 0) -> dict:
    """Simulate `reps` experiments with a look after every batch of
    `visitors_per_look` visitors per arm. `p_b` may be a scalar or an array of
    length `reps` (true rates drawn from a prior).

    Returns per-rule summary and per-replication arrays for the loss rule.
    """
    if not (0 < p_a < 1):
        raise ValueError("p_a must be in (0, 1).")
    rng = np.random.default_rng(seed)
    p_b = np.broadcast_to(np.asarray(p_b, dtype=float), (reps,)).copy()
    if np.any((p_b <= 0) | (p_b >= 1)):
        raise ValueError("p_b must be in (0, 1).")

    sa = rng.binomial(visitors_per_look, p_a, size=(reps, n_looks)).cumsum(axis=1)
    sb = rng.binomial(visitors_per_look, p_b[:, None], size=(reps, n_looks)).cumsum(axis=1)
    n = visitors_per_look * np.arange(1, n_looks + 1)[None, :]

    # Frequentist pooled z-test at each look
    pa_hat, pb_hat = sa / n, sb / n
    pool = (sa + sb) / (2 * n)
    se = np.sqrt(np.maximum(pool * (1 - pool) * 2 / n, 1e-18))
    z = (pb_hat - pa_hat) / se
    sig = 2 * stats.norm.sf(np.abs(z)) < alpha

    # Bayesian quantities
    ma, va = _beta_moments(sa, n, a0, b0)
    mb, vb = _beta_moments(sb, n, a0, b0)
    m, s = mb - ma, np.sqrt(va + vb)
    p_b_better = stats.norm.cdf(m / s)
    el_b = normal_expected_loss(m, s)        # loss of choosing B
    el_a = normal_expected_loss(-m, s)       # loss of choosing A

    def first_true(mask):
        any_ = mask.any(axis=1)
        idx = np.where(any_, mask.argmax(axis=1), n_looks - 1)
        return any_, idx

    rows = np.arange(reps)
    out = {}

    # 1. Fixed horizon: test only at the final look
    stopped = np.zeros(reps, bool)
    idx = np.full(reps, n_looks - 1)
    choose_b = sig[:, -1] & (z[:, -1] > 0)
    out[RULES[0]] = (stopped, idx, choose_b)

    # 2. Peeking z-test: stop at first significant look
    stopped, idx = first_true(sig)
    choose_b = stopped & (z[rows, idx] > 0)
    out[RULES[1]] = (stopped, idx, choose_b)

    # 3. Peeking on P(B > A) or P(A > B) above cut
    stopped, idx = first_true((p_b_better > p_best_cut) | (p_b_better < 1 - p_best_cut))
    choose_b = stopped & (p_b_better[rows, idx] > 0.5)
    out[RULES[2]] = (stopped, idx, choose_b)

    # 4. Expected-loss rule: stop when min loss < threshold
    stopped, idx = first_true(np.minimum(el_a, el_b) < threshold)
    choose_b = np.where(stopped, el_b[rows, idx] < el_a[rows, idx], False)
    out[RULES[3]] = (stopped, idx, choose_b)

    best = np.maximum(p_a, p_b)
    summary = []
    for rule, (stopped, idx, choose_b) in out.items():
        chosen_rate = np.where(choose_b, p_b, p_a)
        n_used = visitors_per_look * (idx + 1)
        summary.append({
            "rule": rule,
            "early_stop_rate": float(stopped.mean()) if rule != RULES[0] else 0.0,
            "p_ship_b": float(choose_b.mean()),
            "mean_visitors_per_arm": float(n_used.mean()),
            "mean_loss_per_visitor": float((best - chosen_rate).mean()),
            "wrong_ship_rate": float((choose_b & (p_b < p_a)).mean()),
        })
    stopped, idx, choose_b = out[RULES[3]]
    return {
        "summary": pd.DataFrame(summary),
        "loss_rule": {"stopped": stopped, "look": idx, "choose_b": choose_b, "p_b": p_b},
        "expected_loss_path": {"a": el_a.mean(axis=0), "b": el_b.mean(axis=0)},
    }


def simulate_bandit(true_rates, horizon: int, batch: int = 500, reps: int = 300,
                    etc_fraction: float = 0.2, mc_draws: int = 200, seed: int = 0) -> dict:
    """Compare allocation policies for K arms over `horizon` visitors.

    Regret_t = sum over visitors of (p* - p_arm). Thompson sampling allocates
    each batch in proportion to the posterior probability that each arm is best
    (batched Thompson sampling, Beta(1,1) priors).
    """
    p = np.asarray(true_rates, dtype=float)
    if p.ndim != 1 or p.size < 2:
        raise ValueError("Need at least two arms.")
    if np.any((p <= 0) | (p >= 1)):
        raise ValueError("Rates must be in (0, 1).")
    K = p.size
    rng = np.random.default_rng(seed)
    n_batches = max(1, horizon // batch)
    p_star = p.max()
    results = {}
    for policy in ["Uniform split", "Thompson sampling", "Explore-then-commit"]:
        s = np.zeros((reps, K))
        n = np.zeros((reps, K))
        regret = np.zeros((reps, n_batches))
        committed = None
        for t in range(n_batches):
            if policy == "Uniform split":
                probs = np.full((reps, K), 1.0 / K)
            elif policy == "Thompson sampling":
                draws = rng.beta(1 + s[:, :, None], 1 + n[:, :, None] - s[:, :, None],
                                 size=(reps, K, mc_draws))
                win = draws.argmax(axis=1)                       # (reps, mc_draws)
                probs = np.stack([(win == k).mean(axis=1) for k in range(K)], axis=1)
                probs = 0.98 * probs + 0.02 / K                  # small exploration floor
            else:
                if t < max(1, int(etc_fraction * n_batches)):
                    probs = np.full((reps, K), 1.0 / K)
                else:
                    if committed is None:
                        committed = ((1 + s) / (2 + n)).argmax(axis=1)
                    probs = np.eye(K)[committed]
            alloc = rng.multinomial(batch, probs)
            conv = rng.binomial(alloc, p[None, :])
            s += conv
            n += alloc
            regret[:, t] = (alloc * (p_star - p[None, :])).sum(axis=1)
        post_mean = (1 + s) / (2 + n)
        results[policy] = {
            "cum_regret": regret.cumsum(axis=1).mean(axis=0),
            "total_regret": float(regret.sum(axis=1).mean()),
            "regret_sd": float(regret.sum(axis=1).std()),
            "p_correct": float((post_mean.argmax(axis=1) == p.argmax()).mean()),
            "share_to_best": float((n[:, p.argmax()] / n.sum(axis=1)).mean()),
        }
    visitors = batch * np.arange(1, n_batches + 1)
    return {"policies": results, "visitors": visitors}


def sensitivity_tornado(base: dict, threshold: float, n_looks: int = 60, reps: int = 2000,
                        swing: float = 0.2, seed: int = 0) -> pd.DataFrame:
    """One-at-a-time +/-swing sensitivity of mean days to decision and mean loss
    under the expected-loss rule. Common random numbers via a fixed seed."""

    def run(baseline_rate, relative_lift, daily_visitors, thr):
        per_arm = max(1, int(daily_visitors // 2))
        pb = min(max(baseline_rate * (1 + relative_lift), 1e-6), 1 - 1e-6)
        res = simulate_two_arm(baseline_rate, pb, per_arm, n_looks, reps=reps,
                               threshold=thr, seed=seed)
        lr = res["loss_rule"]
        return float((lr["look"] + 1).mean())

    params = {"baseline_rate": base["baseline_rate"], "relative_lift": base["relative_lift"],
              "daily_visitors": base["daily_visitors"], "thr": threshold}
    centre = run(**params)
    rows = []
    labels = {"baseline_rate": "Baseline conversion rate", "relative_lift": "True relative lift",
              "daily_visitors": "Daily traffic", "thr": "Loss threshold"}
    for key, label in labels.items():
        lo_p, hi_p = dict(params), dict(params)
        if key == "relative_lift" and params[key] == 0:
            lo_p[key], hi_p[key] = -0.02, 0.02
        else:
            lo_p[key] = params[key] * (1 - swing)
            hi_p[key] = params[key] * (1 + swing)
        rows.append({"parameter": label, "low": run(**lo_p), "high": run(**hi_p), "base": centre})
    df = pd.DataFrame(rows)
    df["range"] = (df["high"] - df["low"]).abs()
    return df.sort_values("range", ascending=True).reset_index(drop=True)
