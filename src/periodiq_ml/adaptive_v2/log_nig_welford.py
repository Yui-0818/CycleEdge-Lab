# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Log-NIG age-stratified priors, dual-threshold Huber weighting, and discounted O(1) Welford.

Implements `03_adaptive_algo_spec.md` §1.1–1.2 and `01_blueprint_v1.md` §2.1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

from periodiq_ml.adaptive_v2.special_math import student_t_quantile

ALPHA_0: float = 2.5
GAMMA: float = 0.88
HUBER_K_MEAN: float = 1.345
HUBER_K_VAR: float = 2.0
C_VAR_FISHER: float = 1.0409
S_PRED_FLOOR: float = 0.055
MIN_CYCLE_DAYS: float = 7.0
MAX_CYCLE_DAYS: float = 90.0
SIGMA_POST_MIN: float = 1.5
SIGMA_POST_MAX: float = 18.0


@dataclass(frozen=True)
class LogNigPrior:
    """Age-stratified Log-NIG prior hyperparameters."""

    bucket_label: str
    median_days: float
    mu0: float
    sigma_w0: float
    tau_b0: float
    kappa0: float
    alpha0: float
    beta0: float


def _make_prior(bucket_label: str, m0: float, sigma_w0: float, tau_b0: float) -> LogNigPrior:
    mu0 = math.log(m0)
    kappa0 = (sigma_w0 * sigma_w0) / (tau_b0 * tau_b0)
    beta0 = (ALPHA_0 - 1.0) * (sigma_w0 * sigma_w0)
    return LogNigPrior(
        bucket_label=bucket_label,
        median_days=m0,
        mu0=mu0,
        sigma_w0=sigma_w0,
        tau_b0=tau_b0,
        kappa0=kappa0,
        alpha0=ALPHA_0,
        beta0=beta0,
    )


PRIOR_NULL: LogNigPrior = _make_prior("null", 29.0, 0.110, 0.155)

# Anchor midpoints for the 8 age strata from `03_adaptive_algo_spec.md` §1.1
AGE_PRIOR_TABLE: tuple[tuple[float, LogNigPrior], ...] = (
    (17.5, _make_prior("<20", 30.2, 0.155, 0.175)),
    (22.0, _make_prior("20-24", 30.2, 0.130, 0.165)),
    (27.0, _make_prior("25-29", 29.7, 0.115, 0.155)),
    (32.0, _make_prior("30-34", 29.0, 0.105, 0.145)),
    (37.0, _make_prior("35-39", 28.2, 0.095, 0.135)),
    (42.0, _make_prior("40-44", 27.6, 0.105, 0.145)),
    (47.0, _make_prior("45-49", 27.8, 0.145, 0.175)),
    (52.5, _make_prior(">=50", 29.5, 0.210, 0.220)),
)


def lookup_age_prior(age: Optional[float], *, interpolate: bool = True) -> LogNigPrior:
    """Returns the Log-NIG prior for the given age.

    When `interpolate=True` (default per spec §1.1), linearly interpolates
    `(m0, sigma_w0, tau_b0)` between adjacent age-bucket midpoints to eliminate
    step jumps on birthdays, then computes `mu0`, `kappa0`, `beta0` analytically.
    """
    if age is None or not math.isfinite(age):
        return PRIOR_NULL

    if not interpolate:
        if age < 20.0:
            return AGE_PRIOR_TABLE[0][1]
        if age < 25.0:
            return AGE_PRIOR_TABLE[1][1]
        if age < 30.0:
            return AGE_PRIOR_TABLE[2][1]
        if age < 35.0:
            return AGE_PRIOR_TABLE[3][1]
        if age < 40.0:
            return AGE_PRIOR_TABLE[4][1]
        if age < 45.0:
            return AGE_PRIOR_TABLE[5][1]
        if age < 50.0:
            return AGE_PRIOR_TABLE[6][1]
        return AGE_PRIOR_TABLE[7][1]

    if age <= AGE_PRIOR_TABLE[0][0]:
        return AGE_PRIOR_TABLE[0][1]
    if age >= AGE_PRIOR_TABLE[-1][0]:
        return AGE_PRIOR_TABLE[-1][1]

    for i in range(len(AGE_PRIOR_TABLE) - 1):
        a0, p0 = AGE_PRIOR_TABLE[i]
        a1, p1 = AGE_PRIOR_TABLE[i + 1]
        if a0 <= age <= a1:
            t = (age - a0) / (a1 - a0)
            m0 = p0.median_days + t * (p1.median_days - p0.median_days)
            sw0 = p0.sigma_w0 + t * (p1.sigma_w0 - p0.sigma_w0)
            tb0 = p0.tau_b0 + t * (p1.tau_b0 - p0.tau_b0)
            return _make_prior(f"interp({p0.bucket_label},{p1.bucket_label})", m0, sw0, tb0)

    return PRIOR_NULL


@dataclass(frozen=True)
class LogNigPosterior:
    """Closed-form posterior parameters & derived scales."""

    kappa_n: float
    mu_n: float
    alpha_n: float
    beta_n: float
    nu_n: float
    s_scale: float
    s_pred: float
    n_kish: float
    q50_days: float
    sigma_post: float


def compute_posterior(
    *,
    mu0: float,
    kappa0: float,
    alpha0: float,
    beta0: float,
    w1: float,
    w2: float,
    x_bar: float,
    m2: float,
) -> LogNigPosterior:
    """Computes Log-NIG posterior, strictly distinguishing `s_scale` vs `s_pred`."""
    kappa_n = kappa0 + w1
    mu_n = (kappa0 * mu0 + w1 * x_bar) / kappa_n
    alpha_n = alpha0 + 0.5 * w1
    diff = x_bar - mu0
    beta_n = beta0 + 0.5 * m2 + (kappa0 * w1) / (2.0 * kappa_n) * diff * diff
    nu_n = 2.0 * alpha_n

    s_scale = math.sqrt(beta_n * (kappa_n + 1.0) / (alpha_n * kappa_n))
    s_pred = math.sqrt(beta_n * (kappa_n + 1.0) / (max(alpha_n - 1.0, 0.5) * kappa_n))
    n_kish = (w1 * w1 / w2) if w2 > 0.0 else 0.0
    q50_days = math.exp(mu_n)

    raw_sigma = q50_days * math.sqrt(max(0.0, math.expm1(s_pred * s_pred)))
    sigma_post = min(max(raw_sigma, SIGMA_POST_MIN), SIGMA_POST_MAX)

    return LogNigPosterior(
        kappa_n=kappa_n,
        mu_n=mu_n,
        alpha_n=alpha_n,
        beta_n=beta_n,
        nu_n=nu_n,
        s_scale=s_scale,
        s_pred=s_pred,
        n_kish=n_kish,
        q50_days=q50_days,
        sigma_post=sigma_post,
    )


def student_t_quantiles(
    mu_n: float,
    s_scale: float,
    nu_n: float,
    taus: Sequence[float] = (0.10, 0.50, 0.90),
) -> tuple[float, ...]:
    """Posterior predictive quantiles exp(mu_n + t_{tau, nu_n} * s_scale)."""
    return tuple(math.exp(mu_n + student_t_quantile(tau, nu_n) * s_scale) for tau in taus)


def huber_weights(
    x: float,
    mu_n: float,
    s_pred: float,
    p1: float,
    *,
    k_mean: float = HUBER_K_MEAN,
    k_var: float = HUBER_K_VAR,
) -> tuple[float, float]:
    """Dual-threshold Huber weights scaled by SkipTrack soft attribution `p1`."""
    denom = max(s_pred, S_PRED_FLOOR)
    u = abs(x - mu_n) / denom
    r_m = p1 * (1.0 if u <= k_mean else k_mean / u)
    r_v = p1 * (1.0 if u <= k_var else k_var / u)
    return r_m, r_v


def welford_step(
    *,
    w1: float,
    w2: float,
    x_bar: float,
    m2: float,
    mu0: float,
    x: float,
    r_m: float,
    r_v: float,
    gamma: float = GAMMA,
    c_var: float = C_VAR_FISHER,
) -> tuple[float, float, float, float]:
    """Cancellation-free exponentially discounted weighted Welford O(1) update."""
    w1_prev = gamma * w1
    w2_prev = (gamma * gamma) * w2
    m2_prev = gamma * m2

    w1_new = w1_prev + r_m
    w2_new = w2_prev + r_m * r_m

    if w1_prev <= 1e-12:
        x_bar_new = x if r_m > 0.0 else mu0
        m2_new = 0.0
    else:
        delta = x - x_bar
        x_bar_new = x_bar + (r_m / w1_new) * delta
        m2_new = max(0.0, m2_prev + (r_v * c_var) * delta * (x - x_bar_new))

    return w1_new, w2_new, x_bar_new, m2_new
