"""Input validation shared by the engine and the UI."""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_DAILY_COLUMNS = {"date", "variant", "visitors", "conversions"}
REQUIRED_ORDER_COLUMNS = {"variant", "order_value"}


def validate_arm(visitors: int, conversions: int, order_values, metric: str) -> None:
    if visitors <= 0:
        raise ValueError("Each arm needs at least one visitor.")
    if conversions < 0 or conversions > visitors:
        raise ValueError("Conversions must lie between 0 and visitors.")
    if metric == "rpv":
        ov = np.asarray(order_values, dtype=float)
        if ov.size and np.any(ov <= 0):
            raise ValueError("Order values must be positive for the revenue model.")


def validate_daily_frame(df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_DAILY_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df.copy()
    df["visitors"] = pd.to_numeric(df["visitors"], errors="raise").astype(int)
    df["conversions"] = pd.to_numeric(df["conversions"], errors="raise").astype(int)
    if (df["visitors"] < 0).any() or (df["conversions"] < 0).any():
        raise ValueError("Counts must be non-negative.")
    if (df["conversions"] > df["visitors"]).any():
        raise ValueError("Conversions exceed visitors on at least one row.")
    if df["variant"].nunique() < 2:
        raise ValueError("Need at least two variants.")
    return df


def validate_order_frame(df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_ORDER_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df.copy()
    df["order_value"] = pd.to_numeric(df["order_value"], errors="raise").astype(float)
    if (df["order_value"] <= 0).any():
        raise ValueError("Order values must be positive.")
    return df
