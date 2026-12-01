"""Conjugate Bayesian models for online experiments.

Conversion:  theta_k ~ Beta(a0 + s_k, b0 + n_k - s_k)
Order value: log x ~ N(mu, sigma^2), (mu, sigma^2) ~ Normal-Inverse-Gamma
Revenue per visitor (RPV) = theta_k * E[x] = theta_k * exp(mu + sigma^2 / 2)

All functions are pure NumPy/SciPy so the engine runs headless.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class BetaPosterior:
    alpha: float
    beta: float

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        lo = (1 - level) / 2
        return (float(stats.beta.ppf(lo, self.alpha, self.beta)),
                float(stats.beta.ppf(1 - lo, self.alpha, self.beta)))

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        return rng.beta(self.alpha, self.beta, size=size)


def beta_posterior(successes: int, trials: int, a0: float = 1.0, b0: float = 1.0) -> BetaPosterior:
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("Require 0 <= successes <= trials.")
    if a0 <= 0 or b0 <= 0:
        raise ValueError("Prior parameters must be positive.")
    return BetaPosterior(a0 + successes, b0 + trials - successes)


@dataclass(frozen=True)
class NIGPosterior:
    mu: float
    kappa: float
    a: float
    b: float

    def sample_mean_value(self, size: int, rng: np.random.Generator) -> np.ndarray:
        """Draws of E[x] = exp(mu + sigma^2/2) under the posterior."""
        sigma2 = 1.0 / rng.gamma(self.a, 1.0 / self.b, size=size)
        mu = rng.normal(self.mu, np.sqrt(sigma2 / self.kappa))
        return np.exp(mu + sigma2 / 2.0)


def nig_posterior(values: np.ndarray, mu0: float, kappa0: float, a0: float, b0: float) -> NIGPosterior:
    """Conjugate update of a Normal-Inverse-Gamma prior with log order values."""
    values = np.asarray(values, dtype=float)
    if np.any(values <= 0):
        raise ValueError("Order values must be strictly positive.")
    y = np.log(values)
    n = y.size
    if n == 0:
        return NIGPosterior(mu0, kappa0, a0, b0)
    ybar = y.mean()
    ss = ((y - ybar) ** 2).sum()
    kappa_n = kappa0 + n
    mu_n = (kappa0 * mu0 + n * ybar) / kappa_n
    a_n = a0 + n / 2.0
    b_n = b0 + 0.5 * ss + kappa0 * n * (ybar - mu0) ** 2 / (2.0 * kappa_n)
    return NIGPosterior(mu_n, kappa_n, a_n, b_n)


def decision_metrics(draws: np.ndarray) -> dict[str, np.ndarray]:
    """Given an (S, K) matrix of posterior draws for K arms, return
    P(best) and expected loss E[max_j m_j - m_k] for each arm."""
    draws = np.asarray(draws)
    best = draws.max(axis=1, keepdims=True)
    p_best = np.bincount(draws.argmax(axis=1), minlength=draws.shape[1]) / draws.shape[0]
    exp_loss = (best - draws).mean(axis=0)
    return {"p_best": p_best, "expected_loss": exp_loss}


def normal_expected_loss(mean_diff: np.ndarray, sd_diff: np.ndarray) -> np.ndarray:
    """Closed-form expected loss of choosing B when D = m_B - m_A ~ N(m, s^2):
    E[max(-D, 0)] = s * phi(m/s) - m * Phi(-m/s). Vectorised."""
    m = np.asarray(mean_diff, dtype=float)
    s = np.maximum(np.asarray(sd_diff, dtype=float), 1e-12)
    z = m / s
    return s * stats.norm.pdf(z) - m * stats.norm.cdf(-z)
