"""Decision-theoretic choice of the expected-loss threshold.

Total expected cost of running a test with threshold eps:

  C(eps) = V * E[ n_per_arm * |p_B - p_A| ]                (in-test cost: traffic on the worse arm)
         + V * H * E[ max(p_A, p_B) - p_chosen ]           (post-decision cost of a wrong call)

V = value per conversion, H = visitors exposed after the decision (deployment
horizon). True lifts are drawn from a Normal(0, tau) prior on relative lift,
so the optimum reflects how large effects usually are in this product.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models.simulation import simulate_two_arm


def optimise_threshold(baseline_rate: float, lift_prior_sd: float, daily_visitors: int,
                       value_per_conversion: float, post_horizon_visitors: int,
                       max_days: int = 60, thresholds=None, reps: int = 3000,
                       seed: int = 0) -> dict:
    if lift_prior_sd <= 0:
        raise ValueError("lift_prior_sd must be positive.")
    if thresholds is None:
        thresholds = np.geomspace(baseline_rate * 1e-3, baseline_rate * 0.1, 15)
    rng = np.random.default_rng(seed)
    lifts = rng.normal(0.0, lift_prior_sd, size=reps)
    p_b = np.clip(baseline_rate * (1 + lifts), 1e-5, 1 - 1e-5)
    per_arm = max(1, daily_visitors // 2)

    rows = []
    for eps in thresholds:
        res = simulate_two_arm(baseline_rate, p_b, per_arm, max_days, reps=reps,
                               threshold=float(eps), seed=seed + 1)
        lr = res["loss_rule"]
        n_used = per_arm * (lr["look"] + 1)
        gap = np.abs(p_b - baseline_rate)
        chosen = np.where(lr["choose_b"], p_b, baseline_rate)
        post_loss = np.maximum(baseline_rate, p_b) - chosen
        in_test = value_per_conversion * n_used * gap
        post = value_per_conversion * post_horizon_visitors * post_loss
        rows.append({
            "threshold": float(eps),
            "mean_days": float((lr["look"] + 1).mean()),
            "decided_rate": float(lr["stopped"].mean()),
            "in_test_cost": float(in_test.mean()),
            "post_decision_cost": float(post.mean()),
            "total_cost": float((in_test + post).mean()),
            "total_cost_se": float((in_test + post).std(ddof=1) / np.sqrt(reps)),
        })
    df = pd.DataFrame(rows)
    best = df.loc[df["total_cost"].idxmin()]
    return {"grid": df, "best_threshold": float(best["threshold"]), "best": best.to_dict()}
