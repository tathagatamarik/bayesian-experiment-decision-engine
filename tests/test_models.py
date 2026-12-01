import numpy as np
import pytest
from scipy import stats

from models.statistical_models import (
    beta_posterior,
    decision_metrics,
    nig_posterior,
    normal_expected_loss,
)
from models.simulation import RULES, simulate_bandit, simulate_two_arm, sensitivity_tornado
from models.optimisation import optimise_threshold


def test_beta_posterior_conjugacy():
    bp = beta_posterior(30, 100, 1, 1)
    assert (bp.alpha, bp.beta) == (31, 71)
    assert bp.mean == pytest.approx(31 / 102)
    lo, hi = bp.interval(0.95)
    assert lo < bp.mean < hi


def test_beta_posterior_rejects_bad_counts():
    with pytest.raises(ValueError):
        beta_posterior(11, 10)
    with pytest.raises(ValueError):
        beta_posterior(1, 10, a0=0)


def test_nig_recovers_lognormal_mean():
    rng = np.random.default_rng(1)
    x = rng.lognormal(np.log(50), 0.5, size=20_000)
    post = nig_posterior(x, 4.0, 0.01, 1.0, 1.0)
    draws = post.sample_mean_value(20_000, rng)
    true_mean = 50 * np.exp(0.5 ** 2 / 2)
    assert draws.mean() == pytest.approx(true_mean, rel=0.01)


def test_nig_empty_returns_prior():
    post = nig_posterior(np.array([]), 4.0, 0.5, 2.0, 3.0)
    assert (post.mu, post.kappa, post.a, post.b) == (4.0, 0.5, 2.0, 3.0)


def test_decision_metrics_simple():
    draws = np.array([[0.1, 0.2], [0.3, 0.2], [0.1, 0.4], [0.2, 0.1]])
    dm = decision_metrics(draws)
    assert dm["p_best"].tolist() == [0.5, 0.5]
    # loss of A: mean(max-A) = (0.1+0+0.3+0)/4
    assert dm["expected_loss"][0] == pytest.approx(0.1)
    assert dm["expected_loss"][1] == pytest.approx((0 + 0.1 + 0 + 0.1) / 4)


def test_normal_expected_loss_matches_monte_carlo():
    rng = np.random.default_rng(2)
    for m, s in [(0.0, 1.0), (0.5, 0.3), (-0.2, 0.1)]:
        d = rng.normal(m, s, 2_000_000)
        assert normal_expected_loss(m, s) == pytest.approx(np.maximum(-d, 0).mean(), abs=2e-3)


def test_normal_approx_close_to_exact_beta_loss():
    """The simulation's closed form vs Monte Carlo on the exact Beta posteriors."""
    rng = np.random.default_rng(3)
    sa, sb, n = 400, 440, 10_000
    a = rng.beta(1 + sa, 1 + n - sa, 1_000_000)
    b = rng.beta(1 + sb, 1 + n - sb, 1_000_000)
    exact = np.maximum(a - b, 0).mean()
    ma, va = (1 + sa) / (n + 2), (1 + sa) * (1 + n - sa) / ((n + 2) ** 2 * (n + 3))
    mb, vb = (1 + sb) / (n + 2), (1 + sb) * (1 + n - sb) / ((n + 2) ** 2 * (n + 3))
    approx = normal_expected_loss(mb - ma, np.sqrt(va + vb))
    assert approx == pytest.approx(exact, rel=0.03)


def test_fixed_horizon_type_one_error_is_nominal():
    res = simulate_two_arm(0.05, 0.05, 1000, 20, reps=8000, seed=4)
    s = res["summary"].set_index("rule")
    # P(ship B) under A/A is about alpha/2 for a two-sided test
    assert s.loc[RULES[0], "p_ship_b"] == pytest.approx(0.025, abs=0.008)


def test_peeking_inflates_false_positives():
    res = simulate_two_arm(0.05, 0.05, 1000, 20, reps=8000, seed=5)
    s = res["summary"].set_index("rule")
    assert s.loc[RULES[1], "p_ship_b"] > 2 * s.loc[RULES[0], "p_ship_b"]


def test_loss_rule_controls_loss_under_null():
    """Under A/A the realised loss is zero whatever is shipped."""
    res = simulate_two_arm(0.05, 0.05, 1000, 20, reps=2000, seed=6)
    s = res["summary"].set_index("rule")
    assert s.loc[RULES[3], "mean_loss_per_visitor"] == 0.0


def test_simulation_reproducible():
    r1 = simulate_two_arm(0.04, 0.045, 500, 10, reps=500, seed=11)["summary"]
    r2 = simulate_two_arm(0.04, 0.045, 500, 10, reps=500, seed=11)["summary"]
    assert r1.equals(r2)


def test_simulation_rejects_bad_rates():
    with pytest.raises(ValueError):
        simulate_two_arm(0.0, 0.05, 100, 5)


def test_thompson_beats_uniform_on_regret():
    res = simulate_bandit([0.04, 0.05, 0.03], horizon=40_000, batch=1000, reps=150, seed=7)
    pol = res["policies"]
    assert pol["Thompson sampling"]["total_regret"] < pol["Uniform split"]["total_regret"]
    assert pol["Thompson sampling"]["share_to_best"] > 1 / 3
    assert len(res["visitors"]) == 40


def test_optimiser_returns_grid_minimum():
    out = optimise_threshold(0.04, 0.05, 4000, 60.0, 200_000, max_days=30, reps=800, seed=8)
    grid = out["grid"]
    assert out["best_threshold"] == pytest.approx(grid.loc[grid.total_cost.idxmin(), "threshold"])
    # tighter thresholds take at least as long on average
    assert grid["mean_days"].iloc[0] >= grid["mean_days"].iloc[-1]


def test_tornado_shape():
    df = sensitivity_tornado({"baseline_rate": 0.04, "relative_lift": 0.05, "daily_visitors": 4000},
                             threshold=0.0002, n_looks=30, reps=300)
    assert len(df) == 4 and (df["range"] >= 0).all()
