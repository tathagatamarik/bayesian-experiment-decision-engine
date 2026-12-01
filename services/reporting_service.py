"""Export helpers: CSV and a plain-text decision memo."""
from __future__ import annotations

from datetime import date

import pandas as pd

from core.engine import AnalysisResult


def results_csv(result: AnalysisResult, synthetic: bool) -> bytes:
    df = result.table.copy()
    df.insert(0, "data_source", "SYNTHETIC" if synthetic else "USER_UPLOAD")
    df.insert(1, "metric", result.metric)
    return df.to_csv(index=False).encode()


def decision_memo(result: AnalysisResult, synthetic: bool) -> str:
    t = result.table
    unit = "conversion rate" if result.metric == "conversion" else "revenue per visitor"
    lines = [
        "EXPERIMENT DECISION MEMO",
        f"Generated: {date.today().isoformat()}",
        f"Data source: {'SYNTHETIC sample data - not real-world evidence' if synthetic else 'user-uploaded data'}",
        f"Metric: {unit}",
        f"Decision rule: ship the arm with the lowest expected loss once it is below {result.threshold:.6g}",
        "",
        f"DECISION: {result.decision}",
        "",
        "CALCULATED RESULTS (posterior, 95% credible intervals)",
    ]
    for _, r in t.iterrows():
        lines.append(
            f"- {r['variant']}: mean {r['posterior_mean']:.5g} "
            f"[{r['ci_low']:.5g}, {r['ci_high']:.5g}], P(best) {r['p_best']:.1%}, "
            f"expected loss {r['expected_loss']:.3g}, lift vs control {r['lift_mean']:+.2%} "
            f"[{r['lift_ci_low']:+.2%}, {r['lift_ci_high']:+.2%}]"
        )
    lines += ["", "BENCHMARK (frequentist two-proportion z-test vs control, conversion only)"]
    for _, r in t.iloc[1:].iterrows():
        lines.append(f"- {r['variant']}: p = {r['freq_p_value']:.4f}")
    lines += ["", "ASSUMPTIONS",
              "- Visitors are independent and identically assigned; no novelty or carry-over effects.",
              "- Beta prior on conversion; Normal-Inverse-Gamma prior on log order value.",
              "- Expected loss is in the metric's own units per visitor."]
    return "\n".join(lines)


def grid_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()
