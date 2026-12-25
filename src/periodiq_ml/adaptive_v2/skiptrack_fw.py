# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Fenton-Wilkinson lognormal sum SkipTrack (`c in {1, 2, 3}`) and daily conditional update.

Implements `03_adaptive_algo_spec.md` §2.1–2.2 and `01_blueprint_v1.md` §2.1(3).
Uses moment-matched lognormal sums for all `c in {1, 2, 3}` to eliminate both the
sqrt(c) variance overestimation of naive SkipTrack and low-df Student-t tail paradox.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from periodiq_ml.adaptive_v2.special_math import log_normal_sf, logsumexp

SKIP_ALPHA_INIT: float = 2.0
SKIP_BETA_INIT: float = 20.0
SKIP_RATE_MIN: float = 0.02
SKIP_RATE_MAX: float = 0.25
SKIP_DECAY: float = 0.96
MAX_SKIP_COMPONENTS: int = 3


def fw_component_params(c: int, m: float, sigma: float) -> tuple[float, float]:
    """Fenton-Wilkinson moment-matched `(m_c, sigma_c)` for sum of `c` i.i.d. LogNormal(m, sigma^2)."""
    if c < 1:
        raise ValueError(f"c must be >= 1, got {c}")
    s2 = sigma * sigma
    if c == 1:
        return m, sigma
    exp_s2_minus_1 = math.expm1(s2)
    sigma_c2 = math.log1p(exp_s2_minus_1 / c)
    sigma_c = math.sqrt(sigma_c2)
    m_c = m + math.log(c) + 0.5 * (s2 - sigma_c2)
    return m_c, sigma_c


def skip_prior_probs(
    skip_alpha: float,
    skip_beta: float,
    *,
    active_mid_cycle_log: bool = False,
    max_c: int = MAX_SKIP_COMPONENTS,
) -> tuple[float, ...]:
    """Truncated geometric prior vector over `c in {1, ..., max_c}` from Beta posterior."""
    denom = skip_alpha + skip_beta
    raw_rate = skip_alpha / denom if denom > 0.0 else SKIP_ALPHA_INIT / (SKIP_ALPHA_INIT + SKIP_BETA_INIT)
    p_skip = min(max(raw_rate, SKIP_RATE_MIN), SKIP_RATE_MAX)
    if active_mid_cycle_log:
        p_skip = max(SKIP_RATE_MIN, 0.5 * p_skip)
    weights = [(1.0 - p_skip) * (p_skip ** (c - 1)) for c in range(1, max_c + 1)]
    total = sum(weights)
    return tuple(w / total for w in weights)


def update_skip_beta(
    skip_alpha: float,
    skip_beta: float,
    p1: float,
    *,
    decay: float = SKIP_DECAY,
) -> tuple[float, float]:
    """Discounted Beta conjugate update for individual skip rate posterior."""
    return decay * skip_alpha + (1.0 - p1), decay * skip_beta + p1


def completed_cycle_p1(
    x_obs: float,
    mu_log: float,
    sigma_log: float,
    pi_vec: Sequence[float],
) -> tuple[float, tuple[float, ...]]:
    """Soft attribution `p1 = P(c=1 | y_obs)` for a completed cycle length `exp(x_obs)`."""
    log_posts: list[float] = []
    for idx, pi_c in enumerate(pi_vec):
        c = idx + 1
        if pi_c <= 0.0:
            log_posts.append(-math.inf)
            continue
        m_c, sigma_c = fw_component_params(c, mu_log, sigma_log)
        z = (x_obs - m_c) / sigma_c
        log_posts.append(math.log(pi_c) - math.log(sigma_c) - 0.5 * z * z)
    lse = logsumexp(log_posts)
    probs = tuple(math.exp(lp - lse) if math.isfinite(lp) else 0.0 for lp in log_posts)
    return probs[0], probs


@dataclass(frozen=True)
class DayConditionResult:
    """Result of day-by-day conditional survival update at elapsed cycle day `t`."""

    quantiles: tuple[float, ...]
    taus: tuple[float, ...]
    p1: float
    p_missed: float
    c_post: tuple[float, ...]


def _cond_cdf_given_gt_t(
    y: float,
    log_s_at_t: Sequence[float],
    c_post: Sequence[float],
    fw_params: Sequence[tuple[float, float]],
) -> float:
    """Computes `F(y | Y > t) = 1 - P(Y > y | Y > t)` without underflow."""
    log_y = math.log(y)
    surv = 0.0
    for k, pk in enumerate(c_post):
        if pk <= 0.0:
            continue
        m_c, sigma_c = fw_params[k]
        z_y = (log_y - m_c) / sigma_c
        log_s_y = log_normal_sf(z_y)
        log_ratio = min(0.0, log_s_y - log_s_at_t[k])
        if log_ratio > -745.0:
            surv += pk * math.exp(log_ratio)
    return min(max(1.0 - surv, 0.0), 1.0)


def day_by_day_update(
    t_day: float,
    mu_log: float,
    sigma_log: float,
    pi_vec: Sequence[float],
    *,
    taus: Sequence[float] = (0.15, 0.50, 0.85),
    bisection_steps: int = 48,
) -> DayConditionResult:
    """Conditional SkipTrack posterior and quantiles given survival `Y > t_day`.

    Zero-underflow across arbitrary overdue durations (verified through `t=120`).
    """
    log_t = math.log(max(t_day, 1.0))
    fw_params: list[tuple[float, float]] = []
    log_s_at_t: list[float] = []
    log_joints: list[float] = []

    for idx, pi_c in enumerate(pi_vec):
        c = idx + 1
        m_c, sigma_c = fw_component_params(c, mu_log, sigma_log)
        fw_params.append((m_c, sigma_c))
        log_s = log_normal_sf((log_t - m_c) / sigma_c)
        log_s_at_t.append(log_s)
        if pi_c <= 0.0:
            log_joints.append(-math.inf)
        else:
            log_joints.append(math.log(pi_c) + log_s)

    lse = logsumexp(log_joints)
    c_post = tuple(math.exp(lj - lse) if math.isfinite(lj) else 0.0 for lj in log_joints)
    p1 = c_post[0]
    p_missed = max(0.0, min(1.0, 1.0 - p1))

    # Bracket upper bound so max quantile is always contained inside [t_day, hi].
    lo_base = float(t_day)
    hi_base = max(lo_base + 90.0, 180.0)
    tau_max = max(taus)
    while _cond_cdf_given_gt_t(hi_base, log_s_at_t, c_post, fw_params) < tau_max and hi_base < 1000.0:
        hi_base = lo_base + 2.0 * (hi_base - lo_base)

    solved: list[float] = []
    for tau in taus:
        lo = lo_base
        hi = hi_base
        for _ in range(bisection_steps):
            mid = 0.5 * (lo + hi)
            if _cond_cdf_given_gt_t(mid, log_s_at_t, c_post, fw_params) < tau:
                lo = mid
            else:
                hi = mid
        solved.append(0.5 * (lo + hi))

    return DayConditionResult(
        quantiles=tuple(solved),
        taus=tuple(taus),
        p1=p1,
        p_missed=p_missed,
        c_post=c_post,
    )
