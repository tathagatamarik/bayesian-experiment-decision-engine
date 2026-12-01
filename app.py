"""Posterior - Bayesian experiment decision engine (Streamlit front end).

All mathematics lives in core/ and models/; this file only handles layout,
inputs, caching and presentation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from components import charts
from components.theme import CSS, register_template
from config import settings
from core.engine import PriorConfig, analyse, cumulative_trajectory
from core.validation import validate_daily_frame, validate_order_frame
from models.optimisation import optimise_threshold
from models.simulation import RULES, sensitivity_tornado, simulate_bandit, simulate_two_arm
from services.data_service import load_sample, to_arms
from services.reporting_service import decision_memo, grid_csv, results_csv

st.set_page_config(page_title=f"{settings.APP_NAME} | {settings.APP_TAGLINE}", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)
register_template()


def kpi(col, label: str, value: str, note: str = "") -> None:
    col.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>'
                 f'<div class="note">{note}</div></div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- caching
@st.cache_data(show_spinner=False)
def cached_sample():
    return load_sample()


@st.cache_data(show_spinner=False)
def cached_analysis(daily: pd.DataFrame, orders: pd.DataFrame, control: str, metric: str,
                    threshold: float, prior_tuple: tuple):
    prior = PriorConfig(*prior_tuple)
    return analyse(to_arms(daily, orders, control), metric=metric, threshold=threshold, prior=prior)


@st.cache_data(show_spinner=False)
def cached_trajectory(daily: pd.DataFrame, prior_tuple: tuple):
    return cumulative_trajectory(daily, PriorConfig(*prior_tuple))


@st.cache_data(show_spinner=False)
def cached_two_arm(p_a, p_b, per_look, looks, reps, alpha, cut, thr, seed):
    return simulate_two_arm(p_a, p_b, per_look, looks, reps=reps, alpha=alpha,
                            p_best_cut=cut, threshold=thr, seed=seed)


@st.cache_data(show_spinner=False)
def cached_bandit(rates: tuple, horizon, batch, reps, seed):
    return simulate_bandit(list(rates), horizon, batch=batch, reps=reps, seed=seed)


@st.cache_data(show_spinner=False)
def cached_opt(rate, sd, traffic, value, horizon, days, reps, seed):
    return optimise_threshold(rate, sd, traffic, value, horizon, max_days=days, reps=reps, seed=seed)


@st.cache_data(show_spinner=False)
def cached_tornado(base: tuple, thr, looks, reps, seed):
    b = dict(zip(["baseline_rate", "relative_lift", "daily_visitors"], base))
    return sensitivity_tornado(b, thr, n_looks=looks, reps=reps, seed=seed)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f'<div class="brand">{settings.APP_NAME.upper()}</div>'
                f'<div class="brand-sub">{settings.APP_TAGLINE}</div>', unsafe_allow_html=True)
    page = st.radio("Workspace", ["Experiment read-out", "Stopping-rule simulator",
                                  "Traffic allocation", "Threshold optimiser", "Methodology"],
                    label_visibility="collapsed")
    st.markdown("---")
    seed = int(st.number_input("Random seed", value=settings.DEFAULT_SEED, step=1))


# ================================================================ PAGE 1
if page == "Experiment read-out":
    st.markdown("# Experiment read-out")
    st.markdown('<div class="subtle">Posterior analysis of a live or finished A/B/n test, with an '
                'expected-loss decision rule and a frequentist benchmark.</div>', unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("**Data**")
        source = st.radio("Source", ["Synthetic sample", "Upload CSV"], label_visibility="collapsed")
        daily, orders, synthetic = None, None, True
        if source == "Upload CSV":
            f1 = st.file_uploader("Daily aggregates (date, variant, visitors, conversions)", type="csv")
            f2 = st.file_uploader("Orders, optional (variant, order_value)", type="csv")
            if f1 is not None:
                try:
                    daily = validate_daily_frame(pd.read_csv(f1))
                    orders = validate_order_frame(pd.read_csv(f2)) if f2 is not None else pd.DataFrame(
                        columns=["variant", "order_value"])
                    synthetic = False
                except Exception as e:  # surface validation messages cleanly
                    st.error(f"Upload rejected: {e}")
                    daily = None
        if daily is None:
            daily, orders = cached_sample()
            synthetic = True
        variants = list(dict.fromkeys(daily["variant"]))
        control = st.selectbox("Control arm", variants, index=0)
        has_orders = orders is not None and len(orders) > 0
        metric = st.selectbox("Decision metric", ["conversion", "rpv"] if has_orders else ["conversion"],
                              format_func=lambda m: {"conversion": "Conversion rate",
                                                     "rpv": "Revenue per visitor"}[m])
        default_thr = 0.0001 if metric == "conversion" else 0.01
        threshold = st.number_input("Expected-loss threshold (absolute)", value=default_thr,
                                    min_value=1e-7, format="%.6f",
                                    help="Ship when the best arm's expected loss falls below this. "
                                         "Use the Threshold optimiser to choose it.")
        with st.expander("Priors"):
            a0 = st.number_input("Beta prior alpha", value=1.0, min_value=0.01)
            b0 = st.number_input("Beta prior beta", value=1.0, min_value=0.01)
            mu0 = st.number_input("Log order value prior mean", value=settings.NIG_MU0)
            k0 = st.number_input("Prior strength (kappa0)", value=settings.NIG_KAPPA0, min_value=1e-4,
                                 format="%.4f")
    prior_tuple = (a0, b0, mu0, k0, settings.NIG_A0, settings.NIG_B0)

    tag = '<span class="tag synthetic">Synthetic data</span>' if synthetic else '<span class="tag">Uploaded data</span>'
    st.markdown(tag + '<span class="tag">Calculated results</span>', unsafe_allow_html=True)

    res = cached_analysis(daily, orders, control, metric, float(threshold), prior_tuple)
    t = res.table
    best_row = t.loc[t["expected_loss"].idxmin()]
    unit_fmt = (lambda v: f"{v:.3%}") if metric == "conversion" else (lambda v: f"{v:,.3f}")

    st.markdown(f'<div class="decision"><b>Recommendation: {res.decision}.</b> '
                f'{best_row["variant"]} has the lowest expected loss '
                f'({best_row["expected_loss"]:.3g} per visitor against a threshold of {threshold:.3g}) '
                f'and a {best_row["p_best"]:.1%} probability of being best.</div>', unsafe_allow_html=True)

    c = st.columns(4)
    kpi(c[0], "Visitors", f"{int(t['visitors'].sum()):,}", f"{len(t)} arms")
    kpi(c[1], "Leading arm", best_row["variant"], f"P(best) {best_row['p_best']:.1%}")
    kpi(c[2], "Lift vs control", f"{best_row['lift_mean']:+.2%}",
        f"95% CrI {best_row['lift_ci_low']:+.1%} to {best_row['lift_ci_high']:+.1%}")
    kpi(c[3], "Expected loss", f"{best_row['expected_loss']:.2g}", f"threshold {threshold:.2g}")

    st.markdown("## Posterior summary")
    show = t.copy()
    show["posterior_mean"] = show["posterior_mean"].map(unit_fmt)
    show["95% CrI"] = [f"{unit_fmt(a)} to {unit_fmt(b)}" for a, b in zip(t["ci_low"], t["ci_high"])]
    show["lift vs control"] = [f"{m:+.2%} ({lo:+.1%}, {hi:+.1%})" if i else "-"
                               for i, (m, lo, hi) in enumerate(zip(t["lift_mean"], t["lift_ci_low"], t["lift_ci_high"]))]
    show["P(best)"] = t["p_best"].map("{:.1%}".format)
    show["expected loss"] = t["expected_loss"].map("{:.3g}".format)
    show["z-test p (benchmark)"] = t["freq_p_value"].map(lambda p: "-" if pd.isna(p) else f"{p:.4f}")
    st.dataframe(show[["variant", "visitors", "conversions", "posterior_mean", "95% CrI", "lift vs control",
                       "P(best)", "expected loss", "z-test p (benchmark)"]],
                 hide_index=True, width="stretch")

    left, right = st.columns(2)
    with left:
        st.markdown("## Posterior distributions")
        st.plotly_chart(charts.posterior_density(res.draws, list(t["variant"]),
                                                 "Conversion rate" if metric == "conversion" else "Revenue per visitor"),
                        width="stretch")
    with right:
        st.markdown("## Lift distribution")
        challenger = st.selectbox("Challenger", list(t["variant"])[1:], index=0)
        k = list(t["variant"]).index(challenger)
        st.plotly_chart(charts.lift_distribution(res.lift_draws[:, k], challenger), width="stretch")

    st.markdown("## How the evidence accumulated")
    traj = cached_trajectory(daily, prior_tuple)
    a, b = st.columns(2)
    a.plotly_chart(charts.trajectory(traj, "p_best", "P(best), conversion"), width="stretch")
    b.plotly_chart(charts.trajectory(traj, "expected_loss", "Expected loss, conversion (log)",
                                     threshold=float(threshold) if metric == "conversion" else None),
                   width="stretch")

    st.markdown("## Export")
    d1, d2 = st.columns(2)
    d1.download_button("Download results (CSV)", results_csv(res, synthetic), "posterior_results.csv", "text/csv")
    d2.download_button("Download decision memo (TXT)", decision_memo(res, synthetic), "decision_memo.txt", "text/plain")


# ================================================================ PAGE 2
elif page == "Stopping-rule simulator":
    st.markdown("# Stopping-rule simulator")
    st.markdown('<div class="subtle">Monte Carlo comparison of four ways to call a test when the team checks '
                'results every day. Shows why peeking at p-values inflates false positives and how the '
                'expected-loss rule trades speed for bounded regret.</div>', unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("**Scenario**")
        scen = st.selectbox("Scenario", list(settings.SCENARIOS) + ["Custom"])
        base = settings.SCENARIOS.get(scen, settings.SCENARIOS["Base"])
        with st.form("sim2"):
            p_a = st.number_input("Control conversion rate", value=base["baseline_rate"], min_value=0.0005,
                                  max_value=0.9, format="%.4f", disabled=scen != "Custom")
            lift = st.number_input("True relative lift of B", value=base["relative_lift"], min_value=-0.5,
                                   max_value=1.0, format="%.3f", disabled=scen != "Custom")
            traffic = st.number_input("Daily visitors (both arms)", value=base["daily_visitors"], min_value=100,
                                      step=500, disabled=scen != "Custom")
            days = st.slider("Maximum test length (days)", 7, 90, 30)
            thr = st.number_input("Expected-loss threshold", value=0.0001, min_value=1e-7, format="%.6f")
            alpha = st.select_slider("z-test alpha", [0.01, 0.05, 0.10], value=0.05)
            reps = st.select_slider("Replications", [1000, 2000, 5000, 10000], value=5000)
            run = st.form_submit_button("Run simulation")
    if scen != "Custom":
        p_a, lift, traffic = base["baseline_rate"], base["relative_lift"], base["daily_visitors"]
    p_b = p_a * (1 + lift)
    st.markdown('<span class="tag">Assumptions</span>'
                f'Control {p_a:.2%}, challenger {p_b:.2%} (true lift {lift:+.1%}), {int(traffic):,} visitors/day, '
                f'daily looks for up to {days} days, {reps:,} replications. <span class="tag synthetic">Simulated</span>',
                unsafe_allow_html=True)
    res = cached_two_arm(p_a, p_b, int(traffic) // 2, days, reps, alpha, 0.95, float(thr), seed)
    s = res["summary"]
    null = cached_two_arm(p_a, p_a, int(traffic) // 2, days, reps, alpha, 0.95, float(thr), seed + 1)["summary"]

    c = st.columns(4)
    s_i, n_i = s.set_index("rule"), null.set_index("rule")
    kpi(c[0], "False-positive rate, fixed horizon", f"{2 * n_i.loc[RULES[0], 'p_ship_b']:.1%}", "A/A test, two-sided")
    kpi(c[1], "False-positive rate, peeking", f"{n_i.loc[RULES[1], 'early_stop_rate']:.1%}", "same test, daily looks")
    kpi(c[2], "Days to decision, loss rule",
        f"{s_i.loc[RULES[3], 'mean_visitors_per_arm'] / (int(traffic) // 2):.1f}", f"vs {days} fixed")
    kpi(c[3], "Loss per visitor, loss rule", f"{s_i.loc[RULES[3], 'mean_loss_per_visitor']:.2e}",
        f"fixed z-test {s_i.loc[RULES[0], 'mean_loss_per_visitor']:.2e}")

    st.markdown("## Under the scenario")
    a, b = st.columns(2)
    a.plotly_chart(charts.rule_bars(s, "p_ship_b", "Probability the challenger is shipped"), width="stretch")
    b.plotly_chart(charts.rule_bars(s, "mean_visitors_per_arm", "Mean visitors per arm consumed", pct=False),
                   width="stretch")
    st.markdown("## Under the null (A/A, no true difference)")
    a, b = st.columns(2)
    a.plotly_chart(charts.rule_bars(null, "early_stop_rate", "Early-stop rate (z-tests: false positive; loss rule: equivalence call)"),
                   width="stretch")
    b.dataframe(null.rename(columns=str).round(5), hide_index=True, width="stretch")
    st.markdown("## Full comparison under the scenario")
    st.dataframe(s.round(6), hide_index=True, width="stretch")

    st.markdown("## Sensitivity: what drives time to decision")
    if st.button("Run sensitivity analysis (+/-20%)"):
        st.session_state["tornado"] = cached_tornado((p_a, lift, int(traffic)), float(thr), days, 1500, seed)
    if "tornado" in st.session_state:
        st.plotly_chart(charts.tornado(st.session_state["tornado"]), width="stretch")
    else:
        st.markdown('<div class="subtle">One-at-a-time sensitivity of mean days to decision under the '
                    'expected-loss rule. Runs on demand.</div>', unsafe_allow_html=True)


# ================================================================ PAGE 3
elif page == "Traffic allocation":
    st.markdown("# Traffic allocation")
    st.markdown('<div class="subtle">Batched Thompson sampling vs an even split vs explore-then-commit. '
                'Regret is the number of conversions lost relative to always serving the best arm.</div>',
                unsafe_allow_html=True)
    with st.sidebar:
        with st.form("bandit"):
            k = st.slider("Number of arms", 2, 5, 3)
            defaults = [0.040, 0.044, 0.039, 0.042, 0.037]
            rates = tuple(st.number_input(f"True rate, arm {i + 1}", value=defaults[i], min_value=0.001,
                                          max_value=0.9, format="%.4f") for i in range(k))
            horizon = st.select_slider("Horizon (visitors)", [20_000, 50_000, 100_000, 200_000], value=100_000)
            batch = st.select_slider("Re-allocation batch", [250, 500, 1000, 2000], value=1000)
            reps = st.select_slider("Replications", [100, 200, 400], value=200)
            st.form_submit_button("Run simulation")
    res = cached_bandit(rates, horizon, batch, reps, seed)
    pol = res["policies"]
    st.markdown('<span class="tag synthetic">Simulated</span><span class="tag">Assumptions</span>'
                f'True rates {", ".join(f"{r:.2%}" for r in rates)}; stationary; Beta(1,1) priors.',
                unsafe_allow_html=True)
    c = st.columns(3)
    for col, name in zip(c, pol):
        r = pol[name]
        kpi(col, name, f"{r['total_regret']:,.0f}",
            f"lost conversions (sd {r['regret_sd']:,.0f}); best arm found {r['p_correct']:.0%}; "
            f"{r['share_to_best']:.0%} of traffic to best")
    st.plotly_chart(charts.regret_curves(res["visitors"], pol), width="stretch")
    saved = pol["Uniform split"]["total_regret"] - pol["Thompson sampling"]["total_regret"]
    st.markdown(f'<div class="decision"><b>Thompson sampling saves about {saved:,.0f} conversions</b> over this '
                f'horizon relative to an even split. The trade-off: adaptive allocation gives less precise '
                f'estimates for the losing arms, so use it when the goal is earning, and a fixed split when '
                f'the goal is a clean effect-size estimate.</div>', unsafe_allow_html=True)


# ================================================================ PAGE 4
elif page == "Threshold optimiser":
    st.markdown("# Threshold optimiser")
    st.markdown('<div class="subtle">Chooses the expected-loss threshold that minimises total expected cost: '
                'traffic spent on the worse arm during the test, plus the cost of shipping the wrong arm '
                'afterwards. True effects are drawn from a prior on lift sizes.</div>', unsafe_allow_html=True)
    with st.sidebar:
        with st.form("opt"):
            rate = st.number_input("Baseline conversion rate", value=0.04, min_value=0.001, max_value=0.9,
                                   format="%.4f")
            sd = st.number_input("Typical lift size (sd of relative lift)", value=0.05, min_value=0.005,
                                 max_value=0.5, format="%.3f")
            traffic = st.number_input("Daily visitors (both arms)", value=4000, min_value=100, step=500)
            value = st.number_input("Value per conversion", value=60.0, min_value=0.01)
            horizon = st.number_input("Visitors exposed after the decision", value=500_000, min_value=1000,
                                      step=50_000)
            days = st.slider("Maximum test length (days)", 7, 90, 60)
            reps = st.select_slider("Replications", [1000, 2000, 3000, 5000], value=2000)
            st.form_submit_button("Optimise")
    out = cached_opt(rate, sd, int(traffic), value, int(horizon), days, reps, seed)
    g, best = out["grid"], out["best"]
    c = st.columns(4)
    kpi(c[0], "Optimal threshold", f"{out['best_threshold']:.2e}", "absolute, per visitor")
    kpi(c[1], "Mean days to decision", f"{best['mean_days']:.1f}", f"{best['decided_rate']:.0%} decided in window")
    kpi(c[2], "Total expected cost", f"{best['total_cost']:,.0f}",
        f"+/- {1.96 * best['total_cost_se']:,.0f} (95% MC)")
    worst = g["total_cost"].max()
    kpi(c[3], "Saving vs worst threshold", f"{worst - best['total_cost']:,.0f}", "currency units")
    st.plotly_chart(charts.cost_curve(g, out["best_threshold"]), width="stretch")
    st.markdown('<span class="tag">Calculated results</span><span class="tag synthetic">Simulated</span>',
                unsafe_allow_html=True)
    gv = g.copy()
    gv["threshold"] = gv["threshold"].map("{:.2e}".format)
    st.dataframe(gv.round(3), hide_index=True, width="stretch")
    st.download_button("Download grid (CSV)", grid_csv(g), "threshold_grid.csv", "text/csv")


# ================================================================ PAGE 5
else:
    st.markdown("# Methodology")
    st.markdown(r"""
**Conversion model.** Each arm's conversion rate has a conjugate posterior
$\theta_k \mid s_k, n_k \sim \mathrm{Beta}(\alpha_0 + s_k,\ \beta_0 + n_k - s_k)$.

**Revenue model.** Order values are log-normal. With $y=\log x$ and a Normal-Inverse-Gamma prior
$(\mu,\sigma^2)\sim \mathrm{NIG}(\mu_0,\kappa_0,a_0,b_0)$ the posterior is
$\kappa_n=\kappa_0+n$, $\mu_n=(\kappa_0\mu_0+n\bar y)/\kappa_n$, $a_n=a_0+n/2$,
$b_n=b_0+\tfrac12\sum(y_i-\bar y)^2+\tfrac{\kappa_0 n(\bar y-\mu_0)^2}{2\kappa_n}$.
Revenue per visitor is $\mathrm{RPV}_k=\theta_k\, e^{\mu_k+\sigma_k^2/2}$, sampled jointly.

**Decision rule.** For posterior draws $m^{(s)}_k$ the expected loss of shipping arm $k$ is
$\mathcal{L}_k = \mathbb{E}\big[\max_j m_j - m_k\big]$. Ship $k^*=\arg\min_k \mathcal{L}_k$
once $\mathcal{L}_{k^*}<\varepsilon$. Inside the simulator, the two-arm loss uses the closed form
$\mathbb{E}[\max(-D,0)] = s\,\varphi(m/s) - m\,\Phi(-m/s)$ for $D\sim N(m,s^2)$, which is checked
against exact Beta Monte Carlo in the test suite.

**Threshold choice.** $C(\varepsilon)=V\,\mathbb{E}[n\,|p_B-p_A|] + V H\,\mathbb{E}[\max(p_A,p_B)-p_{\text{chosen}}]$
with lifts drawn from $N(0,\tau^2)$, minimised over a log-spaced grid.

**Allocation.** Batched Thompson sampling allocates each batch in proportion to $P(\text{arm } k \text{ is best})$
estimated from posterior draws, with a 2% exploration floor.

**What this does not claim.** Expected-loss stopping controls the cost of a wrong decision, not the
frequentist false-positive rate; the simulator shows both so the trade-off is explicit. All bundled
data and simulations are synthetic and are not real-world evidence.
""")
