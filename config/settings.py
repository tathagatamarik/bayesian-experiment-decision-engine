"""Central configuration. No secrets live here; the app needs none."""

APP_NAME = "Posterior"
APP_TAGLINE = "Bayesian experiment decision engine"

DEFAULT_SEED = 20261201
POSTERIOR_DRAWS = 100_000

# Scenario library for the simulation workspace.
# Relative lift of the challenger (B) over control (A) conversion rate.
SCENARIOS = {
    "Base": {"baseline_rate": 0.040, "relative_lift": 0.05, "daily_visitors": 4000},
    "Optimistic": {"baseline_rate": 0.040, "relative_lift": 0.12, "daily_visitors": 6000},
    "Pessimistic": {"baseline_rate": 0.040, "relative_lift": -0.03, "daily_visitors": 2500},
}

# Weakly informative defaults
PRIOR_ALPHA = 1.0
PRIOR_BETA = 1.0
# Normal-Inverse-Gamma prior on log order value
NIG_MU0 = 4.0      # log(~55) currency units
NIG_KAPPA0 = 0.01
NIG_A0 = 1.0
NIG_B0 = 1.0
