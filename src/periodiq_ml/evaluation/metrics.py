# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Unified offline evaluation metrics matching `02_eval_promotion_gate.md`.

Implements:
- Subject-equal weighting (`w_{u,k} = 1 / (K_u * M)`) & cycle-equal sensitivity
- Paired user-cluster bootstrap 95% CI (`B=2000`, fixed seed)
- Exact Wilson score 95% CI for small-sample coverage diagnostics
- Stratified point metrics (`MAE`, `MedianAE`, `RMSE`, `±1/2/3/5/7 d` hit rates)
  by regularity tier (`<3.2`, `3.2-6.0`, `>=6.0`, `>=7.0`) and depth (`0`, `1-2`, `3-6`, `7-11`, `>=12`)
- Discrete CRPS (Ranked Probability Score) over integer support `7..90`
- Weighted Interval Score (WIS, Bracher et al. 2021) decomposed into sharpness + tail penalties
- Mean & tail Pinball Loss
- Czado, Gneiting & Held (2009) 10-bin non-randomized PIT (max-dev & L1)
- Asymmetric psychological cost (`EUR`, `LFOR`, `S_early`, `S_late`, `Cost(1:1.5)`, `Cost(1:2.0)`, `Cost(1:0.67)`)
- Dual-track small-sample coverage gate (DR-5: strict `77-83%` for `M>=300`, `74-86%` + CI intersection for `M<300`)
- Quantile crossing rate & SkipTrack Brier score
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from periodiq_ml.adaptive_v2.special_math import round_half_even

DEFAULT_BOOTSTRAP_B: int = 2000
DEFAULT_BOOTSTRAP_SEED: int = 20261225
DEFAULT_CRPS_LO: int = 7
DEFAULT_CRPS_HI: int = 90


@dataclass(frozen=True)
class ClusterBootstrapCI:
    """Paired or single-sample subject-cluster bootstrap summary."""

    estimate: float
    ci95_low: float
    ci95_high: float
    n_subjects: int
    n_cycles: int
    n_boot: int
    std_err: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimate": _safe_float(self.estimate),
            "ci95_low": _safe_float(self.ci95_low),
            "ci95_high": _safe_float(self.ci95_high),
            "n_subjects": int(self.n_subjects),
            "n_cycles": int(self.n_cycles),
            "n_boot": int(self.n_boot),
            "std_err": _safe_float(self.std_err),
        }


@dataclass(frozen=True)
class PITResult:
    """Czado, Gneiting & Held (2009) 10-bin non-randomized PIT diagnostics."""

    bin_edges: tuple[float, ...]
    bin_densities: tuple[float, ...]
    max_bin_deviation: float
    total_l1: float
    n_cycles: int
    weighted: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_edges": list(self.bin_edges),
            "bin_densities": [float(round(x, 6)) for x in self.bin_densities],
            "max_bin_deviation": _safe_float(self.max_bin_deviation),
            "total_l1": _safe_float(self.total_l1),
            "n_cycles": int(self.n_cycles),
            "weighted": self.weighted,
        }


@dataclass(frozen=True)
class CoverageGateResult:
    """Dual-track sample-size-aware 80% coverage gate result (DR-5)."""

    stratum: str
    track: str  # "large_sample" | "small_sample" | "insufficient"
    n_subjects: int
    n_cycles: int
    coverage: float
    boot_ci95_low: float
    boot_ci95_high: float
    wilson_ci95_low: float
    wilson_ci95_high: float
    mean_half_width: float
    passed: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "stratum": self.stratum,
            "track": self.track,
            "n_subjects": int(self.n_subjects),
            "n_cycles": int(self.n_cycles),
            "coverage": _safe_float(self.coverage),
            "boot_ci95_low": _safe_float(self.boot_ci95_low),
            "boot_ci95_high": _safe_float(self.boot_ci95_high),
            "wilson_ci95_low": _safe_float(self.wilson_ci95_low),
            "wilson_ci95_high": _safe_float(self.wilson_ci95_high),
            "mean_half_width": _safe_float(self.mean_half_width),
            "passed": bool(self.passed),
            "reason": self.reason,
        }


def _safe_float(x: float | None) -> float | None:
    if x is None or not math.isfinite(float(x)):
        return None
    return float(x)


def subject_equal_weights(subject_ids: Sequence[Any]) -> np.ndarray:
    """Compute subject-equal weights `w_{u,k} = 1 / (K_u * M)` summing to 1.0."""
    n = len(subject_ids)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    codes, counts = np.unique(np.asarray(subject_ids, dtype=object).astype(str), return_inverse=True)[:2]
    # Fast inverse indexing
    _, inv, grp_counts = np.unique(
        np.asarray(subject_ids, dtype=object).astype(str),
        return_inverse=True,
        return_counts=True,
    )
    m = len(grp_counts)
    w = 1.0 / (grp_counts[inv].astype(np.float64) * float(m))
    return w


def weighted_mean(values: np.ndarray, weights: np.ndarray | None = None) -> float:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return float("nan")
    if weights is None:
        return float(np.mean(v))
    w = np.asarray(weights, dtype=np.float64)
    sw = float(np.sum(w))
    if sw <= 0.0:
        return float("nan")
    return float(np.sum(v * w) / sw)


def weighted_median(values: np.ndarray, weights: np.ndarray | None = None) -> float:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return float("nan")
    if weights is None:
        return float(np.median(v))
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(v)
    v_s = v[order]
    w_s = w[order]
    sw = float(np.sum(w_s))
    if sw <= 0.0:
        return float("nan")
    cdf = np.cumsum(w_s) / sw
    idx = int(np.searchsorted(cdf, 0.5))
    idx = min(max(idx, 0), v_s.size - 1)
    return float(v_s[idx])


def _group_subject_sums(
    subject_ids: Sequence[Any],
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return `(per_subject_sum, per_subject_count, n_subjects)`."""
    sids = np.asarray(subject_ids, dtype=object).astype(str)
    _, inv = np.unique(sids, return_inverse=True)
    m = int(inv.max()) + 1 if inv.size > 0 else 0
    sums = np.bincount(inv, weights=np.asarray(values, dtype=np.float64), minlength=m)
    cnts = np.bincount(inv, minlength=m).astype(np.float64)
    return sums, cnts, m


def cluster_bootstrap_ci(
    subject_ids: Sequence[Any],
    values: np.ndarray,
    *,
    subject_equal: bool = True,
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> ClusterBootstrapCI:
    """User-cluster bootstrap 95% CI for a single metric array."""
    v = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(v)
    if not np.any(mask):
        return ClusterBootstrapCI(float("nan"), float("nan"), float("nan"), 0, 0, n_boot, float("nan"))
    v = v[mask]
    sids = np.asarray(subject_ids, dtype=object).astype(str)[mask]
    sums, cnts, m = _group_subject_sums(sids, v)
    n_cycles = int(v.size)

    if subject_equal:
        per_subj_mean = sums / np.maximum(cnts, 1.0)
        est = float(np.mean(per_subj_mean))
    else:
        est = float(np.sum(sums) / np.sum(cnts))

    if m <= 1 or n_boot <= 0:
        return ClusterBootstrapCI(est, est, est, m, n_cycles, 0, 0.0)

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    # Vectorized chunked resampling to stay fast and memory-light
    chunk = 250
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        idx = rng.integers(0, m, size=(end - start, m))
        if subject_equal:
            boot_vals[start:end] = np.mean(per_subj_mean[idx], axis=1)
        else:
            boot_vals[start:end] = np.sum(sums[idx], axis=1) / np.sum(cnts[idx], axis=1)

    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    se = float(np.std(boot_vals, ddof=1))
    return ClusterBootstrapCI(est, float(lo), float(hi), m, n_cycles, n_boot, se)


def paired_cluster_bootstrap_delta(
    subject_ids: Sequence[Any],
    metric_new: np.ndarray,
    metric_ref: np.ndarray,
    *,
    subject_equal: bool = True,
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> ClusterBootstrapCI:
    """Paired user-cluster bootstrap 95% CI for `Δ = metric_new - metric_ref`."""
    a = np.asarray(metric_new, dtype=np.float64)
    b = np.asarray(metric_ref, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must match shape, got {a.shape} vs {b.shape}")
    diff = a - b
    return cluster_bootstrap_ci(
        subject_ids,
        diff,
        subject_equal=subject_equal,
        n_boot=n_boot,
        seed=seed,
    )


def paired_cluster_bootstrap_rel_reduction(
    subject_ids: Sequence[Any],
    metric_new: np.ndarray,
    metric_ref: np.ndarray,
    *,
    subject_equal: bool = True,
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> ClusterBootstrapCI:
    """Paired user-cluster bootstrap 95% CI for relative reduction `(ref - new) / ref`."""
    a = np.asarray(metric_new, dtype=np.float64)
    b = np.asarray(metric_ref, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if not np.any(mask):
        return ClusterBootstrapCI(float("nan"), float("nan"), float("nan"), 0, 0, n_boot, float("nan"))
    sids = np.asarray(subject_ids, dtype=object).astype(str)[mask]
    s_new, c_new, m = _group_subject_sums(sids, a[mask])
    s_ref, _, _ = _group_subject_sums(sids, b[mask])
    if subject_equal:
        u_new = s_new / np.maximum(c_new, 1.0)
        u_ref = s_ref / np.maximum(c_new, 1.0)
        ref_mean = float(np.mean(u_ref))
        est = float((ref_mean - np.mean(u_new)) / ref_mean) if ref_mean > 0 else float("nan")
    else:
        ref_mean = float(np.sum(s_ref) / np.sum(c_new))
        new_mean = float(np.sum(s_new) / np.sum(c_new))
        est = float((ref_mean - new_mean) / ref_mean) if ref_mean > 0 else float("nan")

    if m <= 1 or n_boot <= 0 or not math.isfinite(est):
        return ClusterBootstrapCI(est, est, est, m, int(mask.sum()), 0, 0.0)

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    chunk = 250
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        idx = rng.integers(0, m, size=(end - start, m))
        if subject_equal:
            bn = np.mean(u_new[idx], axis=1)
            br = np.mean(u_ref[idx], axis=1)
        else:
            bc = np.sum(c_new[idx], axis=1)
            bn = np.sum(s_new[idx], axis=1) / bc
            br = np.sum(s_ref[idx], axis=1) / bc
        boot_vals[start:end] = np.where(br > 0.0, (br - bn) / br, np.nan)
    lo, hi = np.nanpercentile(boot_vals, [2.5, 97.5])
    se = float(np.nanstd(boot_vals, ddof=1))
    return ClusterBootstrapCI(est, float(lo), float(hi), m, int(mask.sum()), n_boot, se)


def wilson_ci_95(successes: float, total: float, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0.0:
        return float("nan"), float("nan")
    p = min(max(successes / total, 0.0), 1.0)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return max(0.0, center - half), min(1.0, center + half)


def regularity_tier_from_sd(sd_raw_eb: float | None) -> str:
    """Strictly causal regularity tier matching Blueprint §5.1."""
    if sd_raw_eb is None or not math.isfinite(float(sd_raw_eb)):
        return "cold_unassigned"
    sd = float(sd_raw_eb)
    if sd < 3.2:
        return "regular"
    if sd < 6.0:
        return "moderate"
    return "irregular"


def depth_bucket_from_n(n_hist: int) -> str:
    """Lifecycle depth buckets matching `02_eval_promotion_gate.md` §1.2."""
    n = int(n_hist)
    if n <= 0:
        return "n=0"
    if n <= 2:
        return "n=1-2"
    if n <= 6:
        return "n=3-6"
    if n <= 11:
        return "n=7-11"
    return "n>=12"


def depth_bucket_coarse(n_hist: int) -> str:
    """Coarse 4-bucket depth stratification (`n=0 / 1-2 / 3-6 / >=7`)."""
    n = int(n_hist)
    if n <= 0:
        return "n=0"
    if n <= 2:
        return "n=1-2"
    if n <= 6:
        return "n=3-6"
    return "n>=7"


def point_metrics_array(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subject_ids: Sequence[Any],
    *,
    use_round_half_even: bool = True,
) -> dict[str, Any]:
    """Compute user-equal-weighted & cycle-equal-weighted point accuracy metrics."""
    y = np.asarray(y_true, dtype=np.float64)
    p_raw = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(p_raw)
    if not np.any(mask):
        return {
            "n_subjects": 0,
            "n_cycles": 0,
            "mae": None,
            "mae_cycle_eq": None,
            "median_ae": None,
            "rmse": None,
            "hit_pm1": None,
            "hit_pm2": None,
            "hit_pm3": None,
            "hit_pm5": None,
            "hit_pm7": None,
        }
    y = y[mask]
    p = (
        np.array([round_half_even(float(v)) for v in p_raw[mask]], dtype=np.float64)
        if use_round_half_even
        else p_raw[mask]
    )
    sids = np.asarray(subject_ids, dtype=object).astype(str)[mask]
    w = subject_equal_weights(sids)
    ae = np.abs(y - p)
    n_subj = int(len(np.unique(sids)))
    return {
        "n_subjects": n_subj,
        "n_cycles": int(y.size),
        "mae": _safe_float(weighted_mean(ae, w)),
        "mae_cycle_eq": _safe_float(float(np.mean(ae))),
        "median_ae": _safe_float(weighted_median(ae, w)),
        "rmse": _safe_float(math.sqrt(weighted_mean(ae * ae, w))),
        "hit_pm1": _safe_float(weighted_mean((ae <= 1.0).astype(np.float64), w)),
        "hit_pm2": _safe_float(weighted_mean((ae <= 2.0).astype(np.float64), w)),
        "hit_pm3": _safe_float(weighted_mean((ae <= 3.0).astype(np.float64), w)),
        "hit_pm5": _safe_float(weighted_mean((ae <= 5.0).astype(np.float64), w)),
        "hit_pm7": _safe_float(weighted_mean((ae <= 7.0).astype(np.float64), w)),
    }


def stratified_point_summary(
    df: pd.DataFrame,
    *,
    y_col: str = "y_true",
    pred_col: str = "y_pred_int",
    subject_col: str = "global_subject_id",
    sd_col: str = "sd_raw_eb",
    depth_col: str = "n_hist",
) -> dict[str, dict[str, Any]]:
    """Compute point accuracy stratified by regularity tier and history depth."""
    out: dict[str, dict[str, Any]] = {"by_regularity": {}, "by_depth": {}, "by_depth_fine": {}}
    if df.empty:
        return out

    reg_series = df[sd_col].map(regularity_tier_from_sd)
    for tier in ("regular", "moderate", "irregular", "cold_unassigned"):
        sub = df[reg_series == tier]
        if not sub.empty:
            out["by_regularity"][tier] = point_metrics_array(
                sub[y_col].to_numpy(),
                sub[pred_col].to_numpy(),
                sub[subject_col].tolist(),
            )
    pcos_sub = df[df[sd_col].notna() & (df[sd_col].astype(float) >= 7.0)]
    if not pcos_sub.empty:
        out["by_regularity"]["pcos_sd_ge_7"] = point_metrics_array(
            pcos_sub[y_col].to_numpy(),
            pcos_sub[pred_col].to_numpy(),
            pcos_sub[subject_col].tolist(),
        )

    dc = df[depth_col].map(depth_bucket_coarse)
    for bkt in ("n=0", "n=1-2", "n=3-6", "n>=7"):
        sub = df[dc == bkt]
        if not sub.empty:
            out["by_depth"][bkt] = point_metrics_array(
                sub[y_col].to_numpy(),
                sub[pred_col].to_numpy(),
                sub[subject_col].tolist(),
            )

    dfine = df[depth_col].map(depth_bucket_from_n)
    for bkt in ("n=0", "n=1-2", "n=3-6", "n=7-11", "n>=12"):
        sub = df[dfine == bkt]
        if not sub.empty:
            out["by_depth_fine"][bkt] = point_metrics_array(
                sub[y_col].to_numpy(),
                sub[pred_col].to_numpy(),
                sub[subject_col].tolist(),
            )
    return out


def discrete_crps_from_cdf(
    cdf_matrix: np.ndarray,
    y_true: np.ndarray,
    *,
    support_lo: int = DEFAULT_CRPS_LO,
    support_hi: int = DEFAULT_CRPS_HI,
) -> np.ndarray:
    """Exact discrete CRPS (Ranked Probability Score) over integer support `[lo, hi]`.

    `CRPS_disc(F, y) = sum_{k=lo}^{hi} (F(k) - 1{k >= y})^2`
    """
    F = np.asarray(cdf_matrix, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    n, m = F.shape
    expected_m = support_hi - support_lo + 1
    if m != expected_m:
        raise ValueError(f"cdf_matrix width {m} != support size {expected_m}")
    grid = np.arange(support_lo, support_hi + 1, dtype=np.float64)[None, :]
    indicator = (grid >= y[:, None]).astype(np.float64)
    F_clip = np.clip(F, 0.0, 1.0)
    return np.sum((F_clip - indicator) ** 2, axis=1)


def quantile_vector_to_discrete_cdf(
    taus: Sequence[float],
    quantiles: np.ndarray,
    *,
    support_lo: int = DEFAULT_CRPS_LO,
    support_hi: int = DEFAULT_CRPS_HI,
    tail_pad_scale: float = 1.0,
) -> np.ndarray:
    """Build a monotone discrete CDF on integers `[lo, hi]` from ordered quantiles `(tau, q_tau)`.

    Uses monotone rearrangement (Chernozhukov et al. 2010) and smooth linear tails anchored
    using the outermost quantile slope so probabilities never spuriously jump to 0/1 inside
    the support.
    """
    t = np.asarray(taus, dtype=np.float64)
    q = np.sort(np.asarray(quantiles, dtype=np.float64))
    if t.shape != q.shape or t.size < 2:
        raise ValueError("taus and quantiles must have equal length >= 2")
    order = np.argsort(t)
    t = t[order]

    # Extrapolate left/right anchor points where CDF hits 0 and 1
    span = max(float(q[-1] - q[0]), 1.0)
    t_span = max(float(t[-1] - t[0]), 0.1)
    slope_lo = max((q[1] - q[0]) / max(t[1] - t[0], 1e-6), 0.35 * span / t_span) * tail_pad_scale
    slope_hi = max((q[-1] - q[-2]) / max(t[-1] - t[-2], 1e-6), 0.35 * span / t_span) * tail_pad_scale

    q_zero = q[0] - t[0] * slope_lo
    q_one = q[-1] + (1.0 - t[-1]) * slope_hi

    # Ensure strictly increasing knots for np.interp
    knots_x = np.concatenate([[q_zero], q, [q_one]])
    knots_y = np.concatenate([[0.0], t, [1.0]])
    for i in range(1, knots_x.size):
        if knots_x[i] <= knots_x[i - 1]:
            knots_x[i] = knots_x[i - 1] + 1e-6

    grid = np.arange(support_lo, support_hi + 1, dtype=np.float64)
    return np.clip(np.interp(grid, knots_x, knots_y, left=0.0, right=1.0), 0.0, 1.0)


def discrete_crps_from_quantiles(
    taus: Sequence[float],
    quantiles_matrix: np.ndarray,
    y_true: np.ndarray,
    *,
    support_lo: int = DEFAULT_CRPS_LO,
    support_hi: int = DEFAULT_CRPS_HI,
) -> np.ndarray:
    """Compute per-sample discrete CRPS from quantile forecasts via monotone linear CDF."""
    Q = np.asarray(quantiles_matrix, dtype=np.float64)
    n = Q.shape[0]
    m = support_hi - support_lo + 1
    cdf_mat = np.empty((n, m), dtype=np.float64)
    for i in range(n):
        cdf_mat[i] = quantile_vector_to_discrete_cdf(
            taus, Q[i], support_lo=support_lo, support_hi=support_hi
        )
    return discrete_crps_from_cdf(cdf_mat, y_true, support_lo=support_lo, support_hi=support_hi)


def pinball_loss(y_true: np.ndarray, q_pred: np.ndarray, tau: float) -> np.ndarray:
    """Elementwise quantile pinball loss at nominal level `tau in (0, 1)`."""
    if not (0.0 < tau < 1.0):
        raise ValueError(f"tau must be in (0, 1), got {tau}")
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(q_pred, dtype=np.float64)
    return np.maximum(tau * diff, (tau - 1.0) * diff)


def weighted_interval_score(
    y_true: np.ndarray,
    median: np.ndarray,
    intervals: Sequence[tuple[float, np.ndarray, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Bracher et al. (2021) Weighted Interval Score with exact decomposition.

    Each element of `intervals` is `(alpha, lower, upper)` where `alpha = 1 - coverage`
    (e.g., `alpha = 0.20` for an 80% prediction interval `[q10, q90]`).
    Returns per-sample arrays: `total`, `sharpness`, `under`, `over`.
    """
    y = np.asarray(y_true, dtype=np.float64)
    med = np.asarray(median, dtype=np.float64)
    k = len(intervals)
    denom = float(k) + 0.5

    med_term = 0.5 * np.abs(y - med)
    sharp = np.zeros_like(y)
    under = np.zeros_like(y)
    over = np.zeros_like(y)
    for alpha, lo, hi in intervals:
        lo_a = np.asarray(lo, dtype=np.float64)
        hi_a = np.asarray(hi, dtype=np.float64)
        # α/2 * IS_α = (α/2)*(u - l) + (l - y)_+ + (y - u)_+
        sharp += 0.5 * float(alpha) * np.maximum(hi_a - lo_a, 0.0)
        under += np.maximum(lo_a - y, 0.0)
        over += np.maximum(y - hi_a, 0.0)

    total = (med_term + sharp + under + over) / denom
    return {
        "total": total,
        "median_term": med_term / denom,
        "sharpness": sharp / denom,
        "under": under / denom,
        "over": over / denom,
    }


def non_randomized_pit_10bin(
    f_prev: np.ndarray,
    f_curr: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    n_bins: int = 10,
) -> PITResult:
    """Czado, Gneiting & Held (2009) deterministic non-randomized PIT histogram.

    `f_prev[t] = F_t(y_t - 1)`, `f_curr[t] = F_t(y_t)`.
    """
    fp = np.clip(np.asarray(f_prev, dtype=np.float64), 0.0, 1.0)
    fc = np.clip(np.asarray(f_curr, dtype=np.float64), 0.0, 1.0)
    fc = np.maximum(fc, fp)
    mask = np.isfinite(fp) & np.isfinite(fc)
    fp = fp[mask]
    fc = fc[mask]
    n = int(fp.size)
    edges = tuple(round(j / n_bins, 4) for j in range(n_bins + 1))
    if n == 0:
        return PITResult(edges, tuple(0.0 for _ in range(n_bins)), float("nan"), float("nan"), 0, weights is not None)

    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)[mask]
        sw = float(np.sum(w))
        w = (w / sw) if sw > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)

    denom = fc - fp
    point_mass = denom <= 1e-15

    f_bar = np.empty(n_bins + 1, dtype=np.float64)
    f_bar[0] = 0.0
    f_bar[n_bins] = 1.0
    for j in range(1, n_bins):
        u = j / n_bins
        contrib = np.where(
            u <= fp,
            0.0,
            np.where(
                u >= fc,
                1.0,
                np.where(point_mass, np.where(u >= fc, 1.0, 0.0), (u - fp) / np.maximum(denom, 1e-15)),
            ),
        )
        f_bar[j] = float(np.sum(w * contrib))

    dens = np.diff(f_bar)
    target = 1.0 / n_bins
    max_dev = float(np.max(np.abs(dens - target)))
    l1 = float(np.sum(np.abs(dens - target)))
    return PITResult(
        bin_edges=edges,
        bin_densities=tuple(float(x) for x in dens),
        max_bin_deviation=max_dev,
        total_l1=l1,
        n_cycles=n,
        weighted=weights is not None,
    )


def asymmetric_cost_metrics(
    y_true: np.ndarray,
    lower_int: np.ndarray,
    upper_int: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Early-unwarned rate, late-false-overdue rate, and `Cost(lambda)`."""
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower_int, dtype=np.float64)
    hi = np.asarray(upper_int, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if not np.any(mask):
        return {
            "eur": None,
            "lfor": None,
            "s_early": None,
            "s_late": None,
            "cost_1_to_1_5": None,
            "cost_1_to_2_0": None,
            "cost_1_to_0_67": None,
            "coverage": None,
            "mean_half_width": None,
        }
    y = y[mask]
    lo = lo[mask]
    hi = hi[mask]
    w = None if weights is None else np.asarray(weights, dtype=np.float64)[mask]

    early_miss = (y < lo).astype(np.float64)
    late_miss = (y > hi).astype(np.float64)
    covered = ((y >= lo) & (y <= hi)).astype(np.float64)
    s_early_arr = np.maximum(lo - y, 0.0)
    s_late_arr = np.maximum(y - hi, 0.0)
    hw_arr = 0.5 * (hi - lo)

    s_e = weighted_mean(s_early_arr, w)
    s_l = weighted_mean(s_late_arr, w)
    return {
        "eur": _safe_float(weighted_mean(early_miss, w)),
        "lfor": _safe_float(weighted_mean(late_miss, w)),
        "s_early": _safe_float(s_e),
        "s_late": _safe_float(s_l),
        "cost_1_to_1_5": _safe_float(s_e + 1.5 * s_l),
        "cost_1_to_2_0": _safe_float(s_e + 2.0 * s_l),
        "cost_1_to_0_67": _safe_float(s_e + (1.0 / 1.5) * s_l),
        "coverage": _safe_float(weighted_mean(covered, w)),
        "mean_half_width": _safe_float(weighted_mean(hw_arr, w)),
        "cost_1_to_1_5_arr": s_early_arr + 1.5 * s_late_arr,
        "cost_1_to_2_0_arr": s_early_arr + 2.0 * s_late_arr,
    }


def quantile_crossing_rate(quantiles_matrix: np.ndarray, *, tol: float = 1e-12) -> float:
    """Fraction of rows where any adjacent quantile decreases (`q_{j+1} < q_j - tol`)."""
    Q = np.asarray(quantiles_matrix, dtype=np.float64)
    if Q.ndim != 2 or Q.shape[0] == 0 or Q.shape[1] < 2:
        return 0.0
    crossed = np.any(np.diff(Q, axis=1) < -tol, axis=1)
    return float(np.mean(crossed))


def skiptrack_brier_score(
    p_missed: np.ndarray,
    is_missed_true: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> float:
    """Brier score `E[(P(c>=2 | Y>t) - 1{c_true>=2})^2]`."""
    p = np.asarray(p_missed, dtype=np.float64)
    y = np.asarray(is_missed_true, dtype=np.float64)
    mask = np.isfinite(p) & np.isfinite(y)
    if not np.any(mask):
        return float("nan")
    sq = (p[mask] - y[mask]) ** 2
    w = None if weights is None else np.asarray(weights, dtype=np.float64)[mask]
    return weighted_mean(sq, w)


def evaluate_coverage_gate(
    stratum: str,
    subject_ids: Sequence[Any],
    y_true: np.ndarray,
    lower_int: np.ndarray,
    upper_int: np.ndarray,
    *,
    large_stratum_min_users: int = 300,
    large_range: tuple[float, float] = (0.77, 0.83),
    small_range: tuple[float, float] = (0.74, 0.86),
    ci_intersect_range: tuple[float, float] = (0.77, 0.83),
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> CoverageGateResult:
    """Evaluate dual-track DR-5 80% integer calendar coverage gate."""
    y = np.asarray(y_true, dtype=np.float64)
    lo = np.asarray(lower_int, dtype=np.float64)
    hi = np.asarray(upper_int, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if not np.any(mask):
        return CoverageGateResult(
            stratum, "insufficient", 0, 0, float("nan"),
            float("nan"), float("nan"), float("nan"), float("nan"), float("nan"),
            False, "empty stratum",
        )
    y, lo, hi = y[mask], lo[mask], hi[mask]
    sids = np.asarray(subject_ids, dtype=object).astype(str)[mask]
    covered = ((y >= lo) & (y <= hi)).astype(np.float64)
    hw = 0.5 * (hi - lo)
    w = subject_equal_weights(sids)
    mean_hw = weighted_mean(hw, w)

    ci = cluster_bootstrap_ci(sids, covered, subject_equal=True, n_boot=n_boot, seed=seed)
    # Effective independent count conservatively set to n_subjects for Wilson CI
    w_lo, w_hi = wilson_ci_95(ci.estimate * ci.n_subjects, float(ci.n_subjects))

    if ci.n_subjects >= large_stratum_min_users:
        track = "large_sample"
        passed = large_range[0] <= ci.estimate <= large_range[1]
        reason = (
            f"point={ci.estimate:.4f} in [{large_range[0]:.2f}, {large_range[1]:.2f}]"
            if passed
            else f"point={ci.estimate:.4f} outside [{large_range[0]:.2f}, {large_range[1]:.2f}]"
        )
    elif ci.n_subjects >= 10:
        track = "small_sample"
        point_ok = small_range[0] <= ci.estimate <= small_range[1]
        boot_intersects = (ci.ci95_high >= ci_intersect_range[0]) and (ci.ci95_low <= ci_intersect_range[1])
        wilson_intersects = (w_hi >= ci_intersect_range[0]) and (w_lo <= ci_intersect_range[1])
        passed = point_ok and (boot_intersects or wilson_intersects)
        reason = (
            f"DR-5 small-sample M={ci.n_subjects}<{large_stratum_min_users}: "
            f"point={ci.estimate:.4f} (band {small_range}), "
            f"boot95=[{ci.ci95_low:.4f},{ci.ci95_high:.4f}], "
            f"wilson95=[{w_lo:.4f},{w_hi:.4f}], "
            f"intersects {ci_intersect_range}={boot_intersects or wilson_intersects}"
        )
    else:
        track = "insufficient"
        passed = False
        reason = f"insufficient subjects M={ci.n_subjects} (<10)"

    return CoverageGateResult(
        stratum=stratum,
        track=track,
        n_subjects=ci.n_subjects,
        n_cycles=ci.n_cycles,
        coverage=ci.estimate,
        boot_ci95_low=ci.ci95_low,
        boot_ci95_high=ci.ci95_high,
        wilson_ci95_low=w_lo,
        wilson_ci95_high=w_hi,
        mean_half_width=mean_hw,
        passed=passed,
        reason=reason,
    )
