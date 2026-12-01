"""Data loading and SYNTHETIC data generation.

The bundled sample files are synthetic. Generating assumptions:
- 3 variants, 28 days, ~4,800 visitors/day split evenly, weekly seasonality
  (weekends +15% traffic, -8% conversion).
- True conversion rates: Control 4.00%, Variant B 4.40%, Variant C 3.90%.
- Order values are log-normal: Control median 52, B median 50, C median 56,
  log-sd 0.55 for all.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from core.engine import ArmData

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

TRUE_RATES = {"Control": 0.040, "Variant B": 0.044, "Variant C": 0.039}
ORDER_MEDIANS = {"Control": 52.0, "Variant B": 50.0, "Variant C": 56.0}
ORDER_LOG_SD = 0.55


def generate_synthetic(days: int = 28, daily_visitors: int = 4800, seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-10-05", periods=days, freq="D")
    variants = list(TRUE_RATES)
    daily_rows, order_rows = [], []
    for d in dates:
        weekend = d.dayofweek >= 5
        traffic = daily_visitors * (1.15 if weekend else 1.0)
        for v in variants:
            n = int(rng.poisson(traffic / len(variants)))
            p = TRUE_RATES[v] * (0.92 if weekend else 1.0)
            c = int(rng.binomial(n, p))
            daily_rows.append({"date": d.date().isoformat(), "variant": v,
                               "visitors": n, "conversions": c})
            values = rng.lognormal(np.log(ORDER_MEDIANS[v]), ORDER_LOG_SD, size=c)
            order_rows += [{"date": d.date().isoformat(), "variant": v,
                            "order_value": round(float(x), 2)} for x in values]
    return pd.DataFrame(daily_rows), pd.DataFrame(order_rows)


def load_sample():
    daily = pd.read_csv(DATA_DIR / "sample_experiment_daily.csv")
    orders = pd.read_csv(DATA_DIR / "sample_orders.csv")
    return daily, orders


def to_arms(daily: pd.DataFrame, orders: pd.DataFrame | None, control: str | None = None) -> list[ArmData]:
    agg = daily.groupby("variant", sort=False)[["visitors", "conversions"]].sum()
    names = list(agg.index)
    if control and control in names:
        names.remove(control)
        names.insert(0, control)
    arms = []
    for v in names:
        ov = np.array([])
        if orders is not None and len(orders):
            ov = orders.loc[orders["variant"] == v, "order_value"].to_numpy(dtype=float)
        arms.append(ArmData(v, int(agg.loc[v, "visitors"]), int(agg.loc[v, "conversions"]), ov))
    return arms


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    d, o = generate_synthetic()
    d.to_csv(DATA_DIR / "sample_experiment_daily.csv", index=False)
    o.to_csv(DATA_DIR / "sample_orders.csv", index=False)
    print(d.groupby("variant")[["visitors", "conversions"]].sum())
    print(len(o), "orders")
