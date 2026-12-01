# Posterior: Bayesian Experiment Decision Engine

A Micro-SaaS proof of concept that turns A/B/n test data into a **ship / keep testing** decision with a defensible economic rationale. It reads out a test with Bayesian posteriors, simulates how different stopping rules behave when teams check results daily, compares traffic-allocation policies, and **chooses the stopping threshold that minimises expected cost** for your traffic and conversion value.

> All bundled data and every simulation output are **synthetic**. They illustrate the method and are not real-world evidence.

---

## 1. PRD summary

| | |
|---|---|
| **Problem** | Product and growth teams peek at A/B results daily. With p-values this inflates false positives from 5% to roughly 25-30%. Teams also have no principled way to decide *when* a test has run long enough, so they either stop early on noise or burn weeks of traffic on a losing arm. |
| **Target user** | Growth/product analysts and experimentation leads at D2C, SaaS and marketplace companies running 5-50 tests a month, often on a stack (GA4 exports, a warehouse, a flagging tool) without a built-in decision layer. |
| **Gap** | Full platforms (Optimizely, Statsig, Eppo, GrowthBook) bundle stats with flagging and assignment and are priced as platforms. None expose the *economics* of the stopping decision: what a looser or tighter threshold costs in money. |
| **Value proposition** | Upload counts, get a decision memo with posteriors, lift intervals, P(best), expected loss and a frequentist benchmark, plus an optimised stopping threshold in currency terms. |
| **MVP features** | (1) Bayesian read-out for conversion and revenue per visitor; (2) stopping-rule simulator with base / optimistic / pessimistic / custom scenarios and a tornado sensitivity; (3) Thompson-sampling allocation simulator; (4) threshold optimiser; (5) CSV and memo export. |

## 2. Method choice

- **Conjugate Bayesian models** (Beta-Binomial for conversion, Normal-Inverse-Gamma on log order value for revenue). Closed-form posteriors are exact, fast and auditable; MCMC (PyMC) adds nothing for these likelihoods and would make the app slow on Streamlit Cloud.
- **Expected-loss stopping** (Stucchio-style) instead of "P(best) > 95%": it bounds the *cost* of a wrong call and does not need a pre-set horizon. The simulator shows that P(best) peeking still inflates wrong-call rates.
- **Batched Thompson sampling** for allocation. Full RL (DQN/PPO) was rejected: a stationary multi-armed bandit has a near-optimal, interpretable Bayesian solution, and deep RL would add variance and opacity with no benefit.
- **Simulation-based optimisation** of the threshold over a log grid, since the objective is a Monte Carlo expectation with no closed form; a 15-point grid with common random numbers is accurate enough and fully transparent.
- **Frequentist two-proportion z-test** kept as the benchmark.

## 3. Mathematical formulation

**Conversion.** For arm *k* with *s_k* conversions from *n_k* visitors and prior Beta(α₀, β₀):

θ_k | data ~ Beta(α₀ + s_k, β₀ + n_k − s_k)

**Order value.** y = log x ~ N(μ, σ²), (μ, σ²) ~ NIG(μ₀, κ₀, a₀, b₀). Posterior:

κ_n = κ₀ + n, μ_n = (κ₀μ₀ + n ȳ)/κ_n, a_n = a₀ + n/2, b_n = b₀ + ½Σ(y_i − ȳ)² + κ₀ n (ȳ − μ₀)² / (2κ_n)

Revenue per visitor: RPV_k = θ_k · exp(μ_k + σ_k²/2), sampled jointly from the two posteriors.

**Decision.** With posterior draws m_k, expected loss of shipping *k*: L_k = E[max_j m_j − m_k]. Ship k* = argmin L_k when L_k* < ε. In the simulator the two-arm loss uses the normal approximation D ~ N(m, s²), E[max(−D, 0)] = s·φ(m/s) − m·Φ(−m/s); the test suite checks it against exact Beta Monte Carlo (within 3%).

**Threshold optimisation.** With value per conversion V, post-decision exposure H and true relative lifts drawn from N(0, τ²):

C(ε) = V·E[n·|p_B − p_A|] + V·H·E[max(p_A, p_B) − p_chosen]

The first term is traffic spent on the worse arm during the test; the second is the cost of shipping the wrong arm.

**Allocation.** Each batch is split in proportion to P(arm k is best), estimated from 200 posterior draws per replication, with a 2% exploration floor. Regret = Σ (p* − p_arm) over visitors.

**Assumptions.** Independent visitors, stable conversion rates over the test (no novelty or day-of-week interaction in the simulator), random assignment, one primary metric per decision.

## 4. Architecture

```
bayesian-experiment-decision-engine/
|-- app.py                      Streamlit UI (layout, inputs, caching only)
|-- requirements.txt            pinned
|-- .streamlit/config.toml      theme (no secrets)
|-- config/settings.py          scenarios, priors, seeds
|-- core/engine.py              read-out: posteriors, P(best), expected loss, decision, trajectory
|-- core/validation.py          input and upload validation
|-- models/statistical_models.py  Beta and NIG posteriors, decision metrics, closed-form loss
|-- models/simulation.py        stopping-rule Monte Carlo, bandit simulator, tornado sensitivity
|-- models/optimisation.py      expected-cost threshold optimiser
|-- services/data_service.py    synthetic generator, sample loader, arm builder
|-- services/reporting_service.py  CSV and decision memo export
|-- components/theme.py         CSS and Plotly template
|-- components/charts.py        chart builders
|-- data/                       SYNTHETIC sample data
|-- tests/                      pytest suite
```

`core/` and `models/` never import Streamlit, so the engine runs headless, from a notebook, or behind an API.

## 5. Sample data (synthetic)

`data/sample_experiment_daily.csv` (date, variant, visitors, conversions) and `data/sample_orders.csv` (date, variant, order_value), generated by `python -m services.data_service` with seed 7:

- 3 variants, 28 days, about 4,800 visitors a day, weekend traffic +15% and conversion −8%.
- True conversion: Control 4.00%, Variant B 4.40%, Variant C 3.90%.
- Order values log-normal, log-sd 0.55; medians Control 52, B 50, C 56.

The sample is built to show that the decision depends on the metric: on conversion the engine ships **Variant B**; on revenue per visitor it ships **Variant C**, whose larger baskets outweigh a slightly lower conversion rate.

**Upload format.** Daily CSV with columns `date, variant, visitors, conversions`; optional orders CSV with `variant, order_value`.

## 6. Tests and verification

```bash
python -m pytest -q
```

23 tests cover conjugate updates, NIG recovery of a log-normal mean, the closed-form loss against Monte Carlo, the normal approximation against exact Beta loss, nominal type-I error at a fixed horizon, inflated false positives under peeking, reproducibility under fixed seeds, Thompson sampling beating a uniform split, the optimiser returning the grid minimum, input validation and the export memo.

Results from the build run (seeded, synthetic):

| Check | Result |
|---|---|
| pytest | 23 passed |
| A/A test, 30 daily looks, 10,000 replications | fixed-horizon false-positive rate about 5%; peeking z-test about 27-28% |
| +5% true lift, 4,000 visitors/day | expected-loss rule decides in about 10 days vs 30 fixed, with about 4x lower loss per visitor than the fixed-horizon z-test |
| 3 arms (4.0 / 4.4 / 3.9%), 60k visitors | Thompson sampling about 72 lost conversions vs 180 for an even split |
| Optimiser (4% base, τ = 5%, 4,000/day, value 60, 500k post-exposure) | optimum threshold about 5.5e-5 to 8e-5 depending on replications, with roughly 17-21 days to decision |

## 7. Run locally

```bash
git clone https://github.com/tathagatamarik/bayesian-experiment-decision-engine.git
cd bayesian-experiment-decision-engine
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```

## 8. Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io/deploy and sign in with GitHub.
2. Repository `tathagatamarik/bayesian-experiment-decision-engine`, branch `main`, main file path `app.py`.
3. Advanced settings: Python **3.12**. No secrets are needed.
4. Deploy. The first build installs the pinned requirements (about 2-3 minutes).

**Troubleshooting**

- *Build fails on a pinned version*: confirm Python 3.12 is selected; these pins need Python 3.11 or later.
- *ModuleNotFoundError for `core` or `models`*: the main file must be `app.py` at the repo root so the package folders resolve.
- *App sleeps*: Community Cloud hibernates idle apps; open the URL to wake it.
- *Slow simulations*: lower Replications in the sidebar; results are cached per parameter set.
- *Private repository*: Streamlit must be granted access to private repos in its GitHub authorisation.

## 9. Commercialisation assessment (estimate)

**Market.** Experimentation platforms are priced as platforms: GrowthBook Pro is $40 per seat per month with a free self-hosted edition; Statsig Pro starts around $150 a month; VWO Growth is around $400 a month; Eppo and Optimizely are custom-priced, often $30k-$200k a year. All of them include Bayesian engines, so "Bayesian stats" alone is not a moat.

**Differentiation.** A tool-agnostic *decision layer*: it ingests exports from any platform or warehouse, puts a currency figure on the stopping decision, audits how a team's current peeking habits inflate wrong calls, and generates a memo a non-statistician can sign off.

**Recommended model.** Tiered subscription, priced well below platforms (indicative estimate): Starter $49/month (5 analyses/month), Pro $199/month (unlimited, uploads, optimiser, memo export), Team $499/month (warehouse connectors, shared workspace, audit log). An experimentation-audit consulting package can sit on top. The technical moat comes from calibration over time: priors learned from each customer's historical lift distribution, which make the optimiser sharper the longer a team uses it.

## 10. Roadmap

1. **Hierarchical priors from test history**: fit τ (typical lift size) from a team's past experiments with empirical Bayes, feeding the optimiser automatically.
2. **Warehouse and platform connectors**: BigQuery/Snowflake SQL templates and GA4, GrowthBook and Statsig exports.
3. **CUPED / regression adjustment** for variance reduction using pre-period covariates.
4. **Guardrail metrics and multi-metric decisions**: a joint loss over primary and guardrail metrics with constraints.
5. **API and scheduled read-outs**: a FastAPI wrapper around `core/` that posts daily decision memos to Slack or email.
