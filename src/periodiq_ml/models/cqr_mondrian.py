# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Hybrid Mondrian + two-sided scaled half-integer CQR-r calibrator.

Implements Blueprint §2.3 Step 5 exactly:
- 3 regularity buckets on `stat.sd_raw_eb`: `< 3.2`, `[3.2, 6.0)`, `>= 6.0`.
- Half-integer continuity-corrected conformity scores:
    s_lo_int = (q_lo_pre - (y + 0.5)) / w
    s_hi_int = ((y - 0.5) - q_hi_pre) / w
    w = max(q_hi_pre - q_lo_pre, 1.0)
- Dunn et al. (2022) user-equal-weight CDF pooling: each cycle of user u in bucket b
  gets weight 1 / (K_u * M_b).
- Small-bucket safeguard (M_b <= 35 unique subjects): repeated single-cycle subsampling
  combined with shrinkage toward the global user-equal CQR-r quantile.
- Supports asymmetric (alpha_lo=0.12, alpha_hi=0.08) and symmetric (0.10, 0.10).
- Piecewise linear interpolation over bucket median centers (clamped at outer anchors).
- Per-bucket unbiased RMSE scaling constant `c_b` for sigma_ML(x) inverse-variance fusion.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from periodiq_ml.contracts.piqb_v1 import CalibrationBucket, CalibrationCQR

BUCKET_EDGES_DEFAULT: tuple[float, float] = (3.2, 6.0)
DEFAULT_MIN_WIDTH: float = 1.0


@dataclass(frozen=True)
class CalibrationFitConfig:
    """Configuration for fitting Mondrian CQR-r on `cal_real` strictly."""

    bucket_edges: tuple[float, float] = BUCKET_EDGES_DEFAULT
    alpha_lo: float = 0.12
    alpha_hi: float = 0.08
    min_width: float = DEFAULT_MIN_WIDTH
    small_bucket_max_users: int = 35
    non_shrinking_min_users: int = 15  # Never shrink irregular/sparse buckets (e.g. M=2) below base width
    subsample_repeats: int = 200
    shrinkage_prior_users: float = 30.0  # w_b = M_b / (M_b + 30.0) per Blueprint Conflict #6
    lambda_var: float = 0.20
    sigma_floor_ratio: float = 0.55
    clamp_sigma_mult: float = 1.5
    n_low: float = 2.0
    n_high: float = 7.0
    seed: int = 42

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha_lo < 0.5 and 0.0 < self.alpha_hi < 0.5):
            raise ValueError(f"Invalid alphas: ({self.alpha_lo}, {self.alpha_hi})")
        if len(self.bucket_edges) != 2 or self.bucket_edges[0] >= self.bucket_edges[1]:
            raise ValueError(f"bucket_edges must be strictly increasing pair, got {self.bucket_edges}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_bucket_index(sd_raw_eb: float, edges: tuple[float, float] = BUCKET_EDGES_DEFAULT) -> int:
    """Map `stat.sd_raw_eb` to coarse regularity bucket 0 (<3.2), 1 ([3.2,6.0)), 2 (>=6.0)."""
    if not math.isfinite(sd_raw_eb):
        return 1
    if sd_raw_eb < edges[0]:
        return 0
    if sd_raw_eb < edges[1]:
        return 1
    return 2


def dunn_user_equal_quantile(
    scores: np.ndarray,
    subject_ids: Sequence[Any],
    alpha: float,
    *,
    finite_sample_correction: bool = True,
) -> float:
    """Compute Dunn et al. (2022) user-equal-weight CDF pooled conformal quantile.

    Each subject u with K_u calibration observations receives weight 1 / (K_u * M),
    ensuring every unique subject has exactly equal 1-vote weight regardless of history length.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0:
        return 0.0
    subj_arr = np.asarray(subject_ids)
    if subj_arr.shape[0] != s.shape[0]:
        raise ValueError("scores and subject_ids must have the same length")

    uniq, counts = np.unique(subj_arr, return_counts=True)
    m_users = uniq.size
    count_map = dict(zip(uniq.tolist(), counts.tolist()))
    weights = np.array([1.0 / (count_map[u] * m_users) for u in subj_arr.tolist()], dtype=np.float64)

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    w_sorted = weights[order]
    cdf = np.cumsum(w_sorted)

    if finite_sample_correction and m_users >= 2:
        target = min(1.0, ((m_users + 1.0) * (1.0 - alpha)) / m_users)
    else:
        target = 1.0 - alpha

    idx = int(np.searchsorted(cdf, target, side="left"))
    idx = min(max(idx, 0), s_sorted.size - 1)
    return float(s_sorted[idx])


def _repeated_single_cycle_quantile(
    scores: np.ndarray,
    subject_ids: Sequence[Any],
    alpha: float,
    *,
    repeats: int = 200,
    seed: int = 42,
) -> float:
    """Repeated single-cycle-per-subject conformal quantile (small-bucket safeguard <= 35 users)."""
    s = np.asarray(scores, dtype=np.float64)
    subj_arr = np.asarray(subject_ids)
    groups: dict[Any, np.ndarray] = {}
    for idx, u in enumerate(subj_arr.tolist()):
        groups.setdefault(u, []).append(idx)  # type: ignore[arg-type]
    group_lists = [np.asarray(v, dtype=np.int64) for v in groups.values()]
    m_users = len(group_lists)
    if m_users == 0:
        return 0.0

    level = min(1.0, math.ceil((m_users + 1) * (1.0 - alpha)) / m_users)
    q_idx = min(m_users - 1, max(0, int(math.ceil(level * m_users)) - 1))
    rng = np.random.default_rng(seed)
    draws = np.empty(repeats, dtype=np.float64)
    for r in range(repeats):
        picks = np.array([s[g[int(rng.integers(0, g.size))]] for g in group_lists], dtype=np.float64)
        picks.sort()
        draws[r] = picks[q_idx]
    return float(np.median(draws))


def _compute_rmse_scale_c(
    y: np.ndarray,
    q_lo_cal: np.ndarray,
    q_50: np.ndarray,
    q_hi_cal: np.ndarray,
) -> float:
    """Unbiased bucket RMSE scale factor c_b = RMS(y - q50) / RMS(S_asym)."""
    if y.size == 0:
        return 1.0
    h_lo = np.maximum(q_50 - q_lo_cal, 0.5)
    h_hi = np.maximum(q_hi_cal - q_50, 0.5)
    s_asym = np.sqrt(0.5 * (h_lo * h_lo + h_hi * h_hi))
    rms_err = float(np.sqrt(np.mean((y - q_50) ** 2)))
    rms_s = float(np.sqrt(np.mean(s_asym * s_asym)))
    if not math.isfinite(rms_s) or rms_s < 1e-6:
        return 1.0
    return float(np.clip(rms_err / rms_s, 0.50, 3.00))


class MondrianCqrCalibrator:
    """Fitted hybrid Mondrian + two-sided scaled half-integer CQR-r calibrator."""

    def __init__(
        self,
        calibration: CalibrationCQR,
        config: CalibrationFitConfig,
        bucket_stats: list[dict[str, Any]] | None = None,
        *,
        q_lo_cold: float = 0.0,
        q_hi_cold: float = 0.0,
        has_coldstart_cqr: bool = False,
        cold_stats: dict[str, Any] | None = None,
    ) -> None:
        self.calibration = calibration
        self.config = config
        self.bucket_stats = bucket_stats or []
        self.q_lo_cold = float(q_lo_cold)
        self.q_hi_cold = float(q_hi_cold)
        self.has_coldstart_cqr = bool(has_coldstart_cqr)
        self.cold_stats = cold_stats

    def fit_coldstart(
        self,
        y_true: np.ndarray,
        q_lo_stat: np.ndarray,
        q_hi_stat: np.ndarray,
        subject_ids: Sequence[Any],
    ) -> MondrianCqrCalibrator:
        """Fit dedicated cold-start (g==0, n<=2) CQR-r slot strictly on `cal_real` g==0 rows.

        Uses the exact same half-integer continuity-corrected scores and Dunn user-equal
        weighting. Preserves `ml_gate_g == 0.0` and zero tree execution at inference time.
        """
        y = np.asarray(y_true, dtype=np.float64)
        qlo = np.asarray(q_lo_stat, dtype=np.float64)
        qhi = np.asarray(q_hi_stat, dtype=np.float64)
        subjs = np.asarray(subject_ids)
        if y.size == 0:
            return self
        w = np.maximum(qhi - qlo, self.config.min_width)
        s_lo = (qlo - (y + 0.5)) / w
        s_hi = ((y - 0.5) - qhi) / w
        q_lo_c = dunn_user_equal_quantile(s_lo, subjs, self.config.alpha_lo)
        q_hi_c = dunn_user_equal_quantile(s_hi, subjs, self.config.alpha_hi)
        self.q_lo_cold = float(q_lo_c)
        self.q_hi_cold = float(q_hi_c)
        self.has_coldstart_cqr = True
        self.cold_stats = {
            "n_cycles": int(y.size),
            "n_users": int(np.unique(subjs).size),
            "method": "dunn_user_equal_cdf_coldstart",
            "q_lo_cold": self.q_lo_cold,
            "q_hi_cold": self.q_hi_cold,
        }
        return self

    def apply_coldstart_adjustment(
        self,
        q_lo_stat: float,
        q_hi_stat: float,
    ) -> tuple[float, float]:
        """Apply calibrated cold-start CQR-r width shift when `has_coldstart_cqr` is True."""
        if not self.has_coldstart_cqr:
            return q_lo_stat, q_hi_stat
        w = max(q_hi_stat - q_lo_stat, self.config.min_width)
        return q_lo_stat - self.q_lo_cold * w, q_hi_stat + self.q_hi_cold * w

    @classmethod
    def fit(
        cls,
        y_true: np.ndarray,
        q_lo_pre: np.ndarray,
        q_50_pre: np.ndarray,
        q_hi_pre: np.ndarray,
        sd_raw_eb: np.ndarray,
        subject_ids: Sequence[Any],
        config: CalibrationFitConfig | None = None,
    ) -> MondrianCqrCalibrator:
        """Fit Mondrian CQR-r strictly on `cal_real` (after Pre-CQR clipping & sort #1)."""
        cfg = config or CalibrationFitConfig()
        y = np.asarray(y_true, dtype=np.float64)
        qlo = np.asarray(q_lo_pre, dtype=np.float64)
        q50 = np.asarray(q_50_pre, dtype=np.float64)
        qhi = np.asarray(q_hi_pre, dtype=np.float64)
        sd = np.asarray(sd_raw_eb, dtype=np.float64)
        subjs = np.asarray(subject_ids)

        if not (y.size == qlo.size == q50.size == qhi.size == sd.size == subjs.size):
            raise ValueError("All calibration input arrays must share identical length")

        # Half-integer continuity-corrected scaled nonconformity scores (Blueprint §2.3 Step 5)
        w = np.maximum(qhi - qlo, cfg.min_width)
        s_lo = (qlo - (y + 0.5)) / w
        s_hi = ((y - 0.5) - qhi) / w

        # Global Dunn user-equal-weight pooled fallback quantiles
        g_q_lo = dunn_user_equal_quantile(s_lo, subjs, cfg.alpha_lo)
        g_q_hi = dunn_user_equal_quantile(s_hi, subjs, cfg.alpha_hi)
        g_c = _compute_rmse_scale_c(y, qlo - g_q_lo * w, q50, qhi + g_q_hi * w)

        default_centers = (
            max(0.5, cfg.bucket_edges[0] * 0.65),
            0.5 * (cfg.bucket_edges[0] + cfg.bucket_edges[1]),
            cfg.bucket_edges[1] * 1.35,
        )
        b_idx = np.array([compute_bucket_index(float(v), cfg.bucket_edges) for v in sd], dtype=np.int64)

        buckets: list[CalibrationBucket] = []
        stats: list[dict[str, Any]] = []
        prev_center = -math.inf

        for b in range(3):
            mask = b_idx == b
            n_cycles = int(np.sum(mask))
            if n_cycles == 0:
                center = max(default_centers[b], prev_center + 0.1)
                buckets.append(CalibrationBucket(center=center, c_scale=g_c, q_lo=g_q_lo, q_hi=g_q_hi))
                stats.append(
                    {
                        "bucket": b,
                        "n_cycles": 0,
                        "n_users": 0,
                        "method": "global_empty_fallback",
                        "center": center,
                        "q_lo": g_q_lo,
                        "q_hi": g_q_hi,
                        "c_scale": g_c,
                    }
                )
                prev_center = center
                continue

            b_subjs = subjs[mask]
            n_users = int(np.unique(b_subjs).size)
            finite_sd = sd[mask & np.isfinite(sd)]
            raw_center = float(np.median(finite_sd)) if finite_sd.size > 0 else default_centers[b]
            center = max(raw_center, prev_center + 0.1)

            if n_users <= cfg.small_bucket_max_users:
                # Small bucket safeguard: repeated single-cycle subsampling + shrinkage toward global CQR-r
                sub_q_lo = _repeated_single_cycle_quantile(
                    s_lo[mask], b_subjs, cfg.alpha_lo, repeats=cfg.subsample_repeats, seed=cfg.seed + b * 11
                )
                sub_q_hi = _repeated_single_cycle_quantile(
                    s_hi[mask], b_subjs, cfg.alpha_hi, repeats=cfg.subsample_repeats, seed=cfg.seed + b * 13 + 7
                )
                lam = n_users / (n_users + cfg.shrinkage_prior_users)
                q_lo_b = lam * sub_q_lo + (1.0 - lam) * g_q_lo
                q_hi_b = lam * sub_q_hi + (1.0 - lam) * g_q_hi
                method = f"small_bucket_subsample_shrink(lam={lam:.3f})"
            else:
                q_lo_b = dunn_user_equal_quantile(s_lo[mask], b_subjs, cfg.alpha_lo)
                q_hi_b = dunn_user_equal_quantile(s_hi[mask], b_subjs, cfg.alpha_hi)
                method = "dunn_user_equal_cdf"

            non_shrinking_clamped = False
            if n_users < cfg.non_shrinking_min_users:
                # Guard: never shrink sparse/irregular buckets below physiological base width
                if q_lo_b < 0.0 or q_hi_b < 0.0:
                    non_shrinking_clamped = True
                q_lo_b = max(0.0, q_lo_b)
                q_hi_b = max(0.0, q_hi_b)
                method = f"{method}+non_shrinking_floor"

            c_raw = _compute_rmse_scale_c(
                y[mask],
                qlo[mask] - q_lo_b * w[mask],
                q50[mask],
                qhi[mask] + q_hi_b * w[mask],
            )
            if n_users <= cfg.small_bucket_max_users:
                lam_c = n_users / (n_users + cfg.shrinkage_prior_users)
                c_b = lam_c * c_raw + (1.0 - lam_c) * g_c
            else:
                c_b = c_raw

            buckets.append(CalibrationBucket(center=center, c_scale=c_b, q_lo=q_lo_b, q_hi=q_hi_b))
            stats.append(
                {
                    "bucket": b,
                    "n_cycles": n_cycles,
                    "n_users": n_users,
                    "method": method,
                    "non_shrinking_clamped": non_shrinking_clamped,
                    "center": center,
                    "q_lo": q_lo_b,
                    "q_hi": q_hi_b,
                    "c_scale": c_b,
                }
            )
            prev_center = center

        # Compute z_alpha matching total miscoverage (alpha_lo + alpha_hi)
        from periodiq_ml.adaptive_v2.special_math import norm_inv

        total_alpha = cfg.alpha_lo + cfg.alpha_hi
        z_alpha = float(norm_inv(1.0 - 0.5 * total_alpha))

        cal = CalibrationCQR(
            buckets=tuple(buckets),
            lambda_var=cfg.lambda_var,
            sigma_floor_ratio=cfg.sigma_floor_ratio,
            clamp_sigma_mult=cfg.clamp_sigma_mult,
            n_low=cfg.n_low,
            n_high=cfg.n_high,
            z_alpha=z_alpha,
            gating_mode=1.0,  # cubic Hermite on n_eff (Conflict #5)
            reserved=0.0,
        )
        return cls(cal, cfg, stats)

    def interpolate(self, sd_raw_eb: float) -> tuple[float, float, float, int]:
        """Piecewise linear interpolation over bucket centers (clamped at outer edges).

        Returns `(q_lo_factor, q_hi_factor, c_scale, nearest_bucket_idx)`.
        """
        buckets = self.calibration.buckets
        if not math.isfinite(sd_raw_eb):
            mid = len(buckets) // 2
            b = buckets[mid]
            return b.q_lo, b.q_hi, b.c_scale, mid

        centers = [b.center for b in buckets]
        if sd_raw_eb <= centers[0]:
            b = buckets[0]
            return b.q_lo, b.q_hi, b.c_scale, 0
        if sd_raw_eb >= centers[-1]:
            b = buckets[-1]
            return b.q_lo, b.q_hi, b.c_scale, len(buckets) - 1

        for i in range(len(buckets) - 1):
            c0, c1 = centers[i], centers[i + 1]
            if c0 <= sd_raw_eb <= c1:
                t = (sd_raw_eb - c0) / (c1 - c0)
                b0, b1 = buckets[i], buckets[i + 1]
                q_lo = (1.0 - t) * b0.q_lo + t * b1.q_lo
                q_hi = (1.0 - t) * b0.q_hi + t * b1.q_hi
                c_sc = (1.0 - t) * b0.c_scale + t * b1.c_scale
                nearest = i if t <= 0.5 else i + 1
                return q_lo, q_hi, c_sc, nearest

        b = buckets[-1]
        return b.q_lo, b.q_hi, b.c_scale, len(buckets) - 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "buckets": [asdict(b) for b in self.calibration.buckets],
            "globals": {
                "lambda_var": self.calibration.lambda_var,
                "sigma_floor_ratio": self.calibration.sigma_floor_ratio,
                "clamp_sigma_mult": self.calibration.clamp_sigma_mult,
                "n_low": self.calibration.n_low,
                "n_high": self.calibration.n_high,
                "z_alpha": self.calibration.z_alpha,
                "gating_mode": self.calibration.gating_mode,
                "reserved": self.calibration.reserved,
            },
            "coldstart_cqr": {
                "enabled": self.has_coldstart_cqr,
                "q_lo_cold": self.q_lo_cold,
                "q_hi_cold": self.q_hi_cold,
                "stats": self.cold_stats,
            },
            "bucket_stats": self.bucket_stats,
        }

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> MondrianCqrCalibrator:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg_dict = dict(d["config"])
        cfg_dict["bucket_edges"] = tuple(cfg_dict["bucket_edges"])
        cfg = CalibrationFitConfig(**cfg_dict)
        buckets = tuple(CalibrationBucket(**b) for b in d["buckets"])
        g = d["globals"]
        cal = CalibrationCQR(
            buckets=buckets,
            lambda_var=float(g["lambda_var"]),
            sigma_floor_ratio=float(g["sigma_floor_ratio"]),
            clamp_sigma_mult=float(g["clamp_sigma_mult"]),
            n_low=float(g["n_low"]),
            n_high=float(g["n_high"]),
            z_alpha=float(g["z_alpha"]),
            gating_mode=float(g["gating_mode"]),
            reserved=float(g["reserved"]),
        )
        cs = d.get("coldstart_cqr", {})
        return cls(
            cal,
            cfg,
            d.get("bucket_stats", []),
            q_lo_cold=float(cs.get("q_lo_cold", 0.0)),
            q_hi_cold=float(cs.get("q_hi_cold", 0.0)),
            has_coldstart_cqr=bool(cs.get("enabled", False)),
            cold_stats=cs.get("stats"),
        )
