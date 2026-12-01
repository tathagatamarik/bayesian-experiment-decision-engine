import numpy as np
import pandas as pd
import pytest

from core.engine import ArmData, analyse, cumulative_trajectory
from core.validation import validate_daily_frame, validate_order_frame
from services.data_service import load_sample, to_arms
from services.reporting_service import decision_memo, results_csv


def test_sample_data_loads_and_validates():
    daily, orders = load_sample()
    validate_daily_frame(daily)
    validate_order_frame(orders)
    assert set(daily["variant"]) == {"Control", "Variant B", "Variant C"}


def test_analyse_conversion_on_sample():
    daily, orders = load_sample()
    res = analyse(to_arms(daily, orders, "Control"), metric="conversion", threshold=0.0005, n_draws=50_000)
    t = res.table.set_index("variant")
    assert t["p_best"].sum() == pytest.approx(1.0)
    assert (t["ci_low"] <= t["posterior_mean"]).all() and (t["posterior_mean"] <= t["ci_high"]).all()
    assert res.winner == "Variant B"   # synthetic truth: B has the highest rate


def test_analyse_rpv_runs():
    daily, orders = load_sample()
    res = analyse(to_arms(daily, orders, "Control"), metric="rpv", threshold=0.01, n_draws=30_000)
    t = res.table.set_index("variant")
    # RPV ~ 4% * ~60 = ~2.4 per visitor
    assert 1.5 < t.loc["Control", "posterior_mean"] < 3.5


def test_identical_arms_are_a_coin_flip():
    arms = [ArmData("A", 10_000, 500), ArmData("B", 10_000, 500)]
    res = analyse(arms, n_draws=200_000)
    assert res.table["p_best"].iloc[1] == pytest.approx(0.5, abs=0.01)


def test_clear_winner_ships():
    arms = [ArmData("A", 50_000, 2000), ArmData("B", 50_000, 2600)]
    res = analyse(arms, threshold=0.0005)
    assert res.decision == "Ship B"


def test_small_sample_continues():
    arms = [ArmData("A", 200, 8), ArmData("B", 200, 10)]
    res = analyse(arms, threshold=0.0005)
    assert res.decision == "Continue collecting data"


def test_validation_errors():
    with pytest.raises(ValueError):
        analyse([ArmData("A", 100, 5)])
    with pytest.raises(ValueError):
        analyse([ArmData("A", 100, 150), ArmData("B", 100, 5)])
    bad = pd.DataFrame({"date": ["d"], "variant": ["A"], "visitors": [5], "conversions": [9]})
    with pytest.raises(ValueError):
        validate_daily_frame(bad)


def test_trajectory_and_reports():
    daily, orders = load_sample()
    traj = cumulative_trajectory(daily, n_draws=5000)
    assert len(traj) == daily["date"].nunique() * 3
    res = analyse(to_arms(daily, orders, "Control"), n_draws=20_000)
    memo = decision_memo(res, synthetic=True)
    assert "SYNTHETIC" in memo and "DECISION" in memo
    assert b"SYNTHETIC" in results_csv(res, synthetic=True)
