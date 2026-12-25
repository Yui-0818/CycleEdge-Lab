# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Structurally locked 6-step sequential hybrid fusion & guardrail pipeline.

Implements Blueprint §2.3 & Conflict Resolutions #4, #5, #7, #8:
  Step 1: `stage1_from_adaptive`      -> Stage1BaseOutput (adaptive_v2 + Hermite g(n_eff) + Level 0-B)
  Step 2: `stage2_forward_and_ood`    -> Stage2RawResidual (residual forward + OOD circuit breaker)
  Step 3: `stage3_pre_cqr_clip`       -> Stage3ClippedResidual (PRE-CQR residual clipping ±1.5*sigma_post)
  Step 4: `stage4_sort_pre_cqr`       -> Stage4SortedPreCqr (Chernozhukov sort #1)
  Step 5: `stage5_apply_cqr_and_sort` -> Stage5CalibratedCqr (Mondrian CQR-r + Chernozhukov sort #2)
  Step 6: `stage6_fuse_and_finalize`  -> Stage6FinalPrediction (inverse-variance fusion + round_half_even
                                         + physiological invariants + Level 2 stat-v1 fallback)

Type safety guarantees it is structurally impossible to execute CQR-r before Pre-CQR
clipping or run clipping after CQR-r: each stage only accepts the previous stage's type.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum
from typing import Any, Callable, Sequence

import numpy as np

from periodiq_ml.adaptive_v2.engine import AdaptivePredictionSnapshot
from periodiq_ml.adaptive_v2.special_math import hermite_smoothstep, round_half_even
from periodiq_ml.models.cqr_mondrian import MondrianCqrCalibrator


class DegradationLevel(str, Enum):
    """Runtime 4-state degradation identifiers (Blueprint §3.2 & Conflict #8)."""

    LEVEL_0_HYBRID = "hybrid-mq-v1.0.0"
    LEVEL_0B_COLDSTART = "adaptive-v2-coldstart"
    LEVEL_1_ADAPTIVE_FALLBACK = "adaptive-v2-fallback"
    LEVEL_2_STAT_V1_EMERGENCY = "stat-v1-emergency"


@dataclass(frozen=True, slots=True)
class FusionConfig:
    """Locked hyperparameters for the 6-step pipeline."""

    n_low: float = 2.0
    n_high: float = 7.0
    ood_sigma_mult: float = 4.0
    ood_abs_cap_days: float = 25.0
    clip_sigma_mult: float = 1.5
    min_cqr_width: float = 1.0
    lambda_var: float = 0.20
    sigma_floor_abs: float = 1.2
    sigma_floor_ratio: float = 0.55
    min_cycle_days: int = 7
    max_cycle_days: int = 90
    min_window_width: int = 2
    max_window_width: int = 30
    alpha_mode: str = "asymmetric"  # "asymmetric" (q12/q50/q92) | "symmetric" (q10/q50/q90)
    residual_mode: str = "relative_to_q50"  # "relative_to_q50" (y - q50_stat target) | "relative_to_each_quantile"
    enforce_physiological_level2: bool = True


@dataclass(frozen=True, slots=True)
class Stage1BaseOutput:
    """Output of Step 1: Adaptive statistical base + Hermite gate."""

    q_lo_stat: float
    q_50_stat: float
    q_hi_stat: float
    sigma_post: float
    n_eff: float
    g_gate: float
    sd_raw_eb: float
    is_coldstart: bool
    base_valid: bool
    period_start_date: date | None = None
    reference_date: date | None = None
    stage_order: tuple[int, ...] = (1,)


@dataclass(frozen=True, slots=True)
class Stage2RawResidual:
    """Output of Step 2: Raw residual forward + OOD circuit breaker."""

    s1: Stage1BaseOutput
    raw_delta: tuple[float, float, float]
    ood_triggered: bool
    fallback_reason: str | None
    stage_order: tuple[int, ...] = (1, 2)


@dataclass(frozen=True, slots=True)
class Stage3ClippedResidual:
    """Output of Step 3: Pre-CQR residual clipping strictly inside ±1.5*sigma_post."""

    s2: Stage2RawResidual
    scaled_delta: tuple[float, float, float]
    clipped_delta: tuple[float, float, float]
    q_pre_unsorted: tuple[float, float, float]
    clip_applied: bool
    rho_clamp_50: float
    stage_order: tuple[int, ...] = (1, 2, 3)


@dataclass(frozen=True, slots=True)
class Stage4SortedPreCqr:
    """Output of Step 4: Chernozhukov monotone rearrangement #1."""

    s3: Stage3ClippedResidual
    q_pre_sorted: tuple[float, float, float]
    crossed_raw: bool
    perm_raw: tuple[int, int, int]
    stage_order: tuple[int, ...] = (1, 2, 3, 4)


@dataclass(frozen=True, slots=True)
class Stage5CalibratedCqr:
    """Output of Step 5: Mondrian CQR-r + Chernozhukov monotone rearrangement #2."""

    s4: Stage4SortedPreCqr
    q_cal_unsorted: tuple[float, float, float]
    q_cal_sorted: tuple[float, float, float]
    cqr_bucket: int
    q_lo_factor: float
    q_hi_factor: float
    c_scale: float
    crossed_cal: bool
    stage_order: tuple[int, ...] = (1, 2, 3, 4, 5)


@dataclass(frozen=True, slots=True)
class Stage6FinalPrediction:
    """Output of Step 6: Inverse-variance fusion + integer CalendarDate + hard bounds."""

    pred_continuous: float
    lower_continuous: float
    upper_continuous: float
    pred_cycle_len_int: int
    lower_cycle_len_int: int
    upper_cycle_len_int: int
    predicted_date: date | None
    window_lower_date: date | None
    window_upper_date: date | None
    w_ml: float
    sigma_ml: float
    g_gate: float
    clip_applied: bool
    crossed_raw: bool
    crossed_cal: bool
    cqr_bucket: int
    degradation_level: DegradationLevel
    fallback_reason: str | None
    stage_order: tuple[int, ...] = (1, 2, 3, 4, 5, 6)

    def to_audit_dict(self) -> dict[str, Any]:
        """Compact zero-PII audit summary matching `model_params_json` audit_schema=2."""
        return {
            "audit_schema": 2,
            "engine_id": "hybrid_edge_ai_v1",
            "effective_model": self.degradation_level.value,
            "fallback": {
                "triggered": self.degradation_level
                in (DegradationLevel.LEVEL_1_ADAPTIVE_FALLBACK, DegradationLevel.LEVEL_2_STAT_V1_EMERGENCY),
                "reason": self.fallback_reason,
            },
            "g": round(self.g_gate, 6),
            "w_ml": round(self.w_ml, 6),
            "sigma_ml": round(self.sigma_ml, 6),
            "cqr_bucket": self.cqr_bucket,
            "clip_applied": self.clip_applied,
            "crossed_raw": self.crossed_raw,
            "crossed_cal": self.crossed_cal,
            "pred_int": self.pred_cycle_len_int,
            "lower_int": self.lower_cycle_len_int,
            "upper_int": self.upper_cycle_len_int,
            "stage_order": list(self.stage_order),
        }


def _chernozhukov_sort3(vals: tuple[float, float, float]) -> tuple[tuple[float, float, float], bool, tuple[int, int, int]]:
    """Exact 3-element ascending monotone rearrangement with crossing flag and permutation."""
    a, b, c = vals
    crossed = (a > b) or (b > c)
    order = sorted((0, 1, 2), key=lambda i: vals[i])
    sorted_vals = (vals[order[0]], vals[order[1]], vals[order[2]])
    return sorted_vals, crossed, (order[0], order[1], order[2])


def stage1_from_adaptive(
    snapshot: AdaptivePredictionSnapshot,
    sd_raw_eb: float,
    config: FusionConfig | None = None,
    *,
    period_start_date: date | None = None,
    reference_date: date | None = None,
) -> Stage1BaseOutput:
    """Step 1: Extract aligned 80% base quantiles, Hermite gate g(n_eff), and Level 0-B check."""
    cfg = config or FusionConfig()
    if cfg.alpha_mode == "asymmetric":
        q_lo = float(snapshot.q12)
        q_hi = float(snapshot.q92)
    else:
        q_lo = float(snapshot.q10)
        q_hi = float(snapshot.q90)
    q_50 = float(snapshot.q50)
    sigma_post = float(snapshot.sigma_post)
    n_eff = float(snapshot.n_eff)

    base_valid = (
        math.isfinite(q_lo)
        and math.isfinite(q_50)
        and math.isfinite(q_hi)
        and math.isfinite(sigma_post)
        and sigma_post > 0.0
        and math.isfinite(n_eff)
        and n_eff >= 0.0
    )
    g = hermite_smoothstep(n_eff, low=cfg.n_low, high=cfg.n_high) if base_valid else 0.0
    is_coldstart = g <= 0.0

    return Stage1BaseOutput(
        q_lo_stat=q_lo,
        q_50_stat=q_50,
        q_hi_stat=q_hi,
        sigma_post=sigma_post,
        n_eff=n_eff,
        g_gate=g,
        sd_raw_eb=float(sd_raw_eb),
        is_coldstart=is_coldstart,
        base_valid=base_valid,
        period_start_date=period_start_date,
        reference_date=reference_date,
    )


def stage1_from_values(
    *,
    q_lo_stat: float,
    q_50_stat: float,
    q_hi_stat: float,
    sigma_post: float,
    n_eff: float,
    sd_raw_eb: float,
    config: FusionConfig | None = None,
    period_start_date: date | None = None,
    reference_date: date | None = None,
) -> Stage1BaseOutput:
    """Step 1 helper accepting raw scalar base outputs (for vectorized batch evaluation/tests)."""
    cfg = config or FusionConfig()
    base_valid = (
        math.isfinite(q_lo_stat)
        and math.isfinite(q_50_stat)
        and math.isfinite(q_hi_stat)
        and math.isfinite(sigma_post)
        and sigma_post > 0.0
        and math.isfinite(n_eff)
        and n_eff >= 0.0
    )
    g = hermite_smoothstep(n_eff, low=cfg.n_low, high=cfg.n_high) if base_valid else 0.0
    return Stage1BaseOutput(
        q_lo_stat=float(q_lo_stat),
        q_50_stat=float(q_50_stat),
        q_hi_stat=float(q_hi_stat),
        sigma_post=float(sigma_post),
        n_eff=float(n_eff),
        g_gate=g,
        sd_raw_eb=float(sd_raw_eb),
        is_coldstart=(g <= 0.0),
        base_valid=base_valid,
        period_start_date=period_start_date,
        reference_date=reference_date,
    )


def stage2_forward_and_ood(
    s1: Stage1BaseOutput,
    raw_delta: Sequence[float] | np.ndarray | None,
    config: FusionConfig | None = None,
    *,
    bundle_error: str | None = None,
) -> Stage2RawResidual:
    """Step 2: Accept raw 3-head residual prediction and enforce OOD circuit breaker."""
    if not isinstance(s1, Stage1BaseOutput):
        raise TypeError("Step 2 strictly requires Stage1BaseOutput")
    cfg = config or FusionConfig()

    if not s1.base_valid:
        return Stage2RawResidual(s1=s1, raw_delta=(0.0, 0.0, 0.0), ood_triggered=True, fallback_reason="base_invalid")
    if s1.is_coldstart:
        return Stage2RawResidual(s1=s1, raw_delta=(0.0, 0.0, 0.0), ood_triggered=False, fallback_reason=None)
    if bundle_error is not None:
        return Stage2RawResidual(s1=s1, raw_delta=(0.0, 0.0, 0.0), ood_triggered=True, fallback_reason=bundle_error)
    if raw_delta is None or len(raw_delta) != 3:
        return Stage2RawResidual(s1=s1, raw_delta=(0.0, 0.0, 0.0), ood_triggered=True, fallback_reason="residual_shape_invalid")

    d0, d1, d2 = float(raw_delta[0]), float(raw_delta[1]), float(raw_delta[2])
    if not (math.isfinite(d0) and math.isfinite(d1) and math.isfinite(d2)):
        return Stage2RawResidual(s1=s1, raw_delta=(0.0, 0.0, 0.0), ood_triggered=True, fallback_reason="residual_non_finite")

    # Convert residual quantiles predicted relative to q50_stat into offsets relative to each base quantile
    # (fixes double-counting: at g=0 -> q_k_stat; at unclipped g=1 -> q50_stat + raw_q[k]).
    if cfg.residual_mode == "relative_to_q50":
        d0 = d0 - (s1.q_lo_stat - s1.q_50_stat)
        d2 = d2 - (s1.q_hi_stat - s1.q_50_stat)
    elif cfg.residual_mode != "relative_to_each_quantile":
        raise ValueError(f"Unsupported residual_mode={cfg.residual_mode!r}")

    ood_thresh = min(cfg.ood_sigma_mult * s1.sigma_post, cfg.ood_abs_cap_days)
    if max(abs(d0), abs(d1), abs(d2)) > ood_thresh:
        return Stage2RawResidual(
            s1=s1,
            raw_delta=(0.0, 0.0, 0.0),
            ood_triggered=True,
            fallback_reason=f"ood_residual_exceeds_{ood_thresh:.2f}d",
        )
    return Stage2RawResidual(s1=s1, raw_delta=(d0, d1, d2), ood_triggered=False, fallback_reason=None)


def stage3_pre_cqr_clip(
    s2: Stage2RawResidual,
    config: FusionConfig | None = None,
) -> Stage3ClippedResidual:
    """Step 3: PRE-CQR residual clipping strictly inside ±1.5*sigma_post."""
    if not isinstance(s2, Stage2RawResidual):
        raise TypeError("Step 3 strictly requires Stage2RawResidual")
    cfg = config or FusionConfig()
    s1 = s2.s1

    if s1.is_coldstart or s2.ood_triggered or not s1.base_valid:
        return Stage3ClippedResidual(
            s2=s2,
            scaled_delta=(0.0, 0.0, 0.0),
            clipped_delta=(0.0, 0.0, 0.0),
            q_pre_unsorted=(s1.q_lo_stat, s1.q_50_stat, s1.q_hi_stat),
            clip_applied=False,
            rho_clamp_50=1.0,
        )

    g = s1.g_gate
    limit = cfg.clip_sigma_mult * s1.sigma_post
    scaled = (g * s2.raw_delta[0], g * s2.raw_delta[1], g * s2.raw_delta[2])
    clipped = (
        min(max(scaled[0], -limit), limit),
        min(max(scaled[1], -limit), limit),
        min(max(scaled[2], -limit), limit),
    )
    clip_applied = any(abs(sc - cl) > 1e-12 for sc, cl in zip(scaled, clipped))
    rho_50 = 1.0 if abs(scaled[1]) <= 1e-12 else (clipped[1] / scaled[1])
    q_pre = (s1.q_lo_stat + clipped[0], s1.q_50_stat + clipped[1], s1.q_hi_stat + clipped[2])
    return Stage3ClippedResidual(
        s2=s2,
        scaled_delta=scaled,
        clipped_delta=clipped,
        q_pre_unsorted=q_pre,
        clip_applied=clip_applied,
        rho_clamp_50=rho_50,
    )


def stage4_sort_pre_cqr(s3: Stage3ClippedResidual) -> Stage4SortedPreCqr:
    """Step 4: Chernozhukov monotone rearrangement #1 on Pre-CQR quantiles."""
    if not isinstance(s3, Stage3ClippedResidual):
        raise TypeError("Step 4 strictly requires Stage3ClippedResidual")
    sorted_q, crossed, perm = _chernozhukov_sort3(s3.q_pre_unsorted)
    return Stage4SortedPreCqr(s3=s3, q_pre_sorted=sorted_q, crossed_raw=crossed, perm_raw=perm)


def stage5_apply_cqr_and_sort(
    s4: Stage4SortedPreCqr,
    calibrator: MondrianCqrCalibrator | None,
    config: FusionConfig | None = None,
) -> Stage5CalibratedCqr:
    """Step 5: Mondrian CQR-r two-sided half-integer adjustment + Chernozhukov sort #2."""
    if not isinstance(s4, Stage4SortedPreCqr):
        raise TypeError("Step 5 strictly requires Stage4SortedPreCqr")
    cfg = config or FusionConfig()
    s1 = s4.s3.s2.s1

    if s1.is_coldstart:
        if calibrator is not None and calibrator.has_coldstart_cqr and s1.base_valid:
            q_lo_pre, q_50_pre, q_hi_pre = s4.q_pre_sorted
            q_lo_cal, q_hi_cal = calibrator.apply_coldstart_adjustment(q_lo_pre, q_hi_pre)
            q_cal_unsorted = (q_lo_cal, q_50_pre, q_hi_cal)
            q_cal_sorted, crossed_cal, _ = _chernozhukov_sort3(q_cal_unsorted)
            return Stage5CalibratedCqr(
                s4=s4,
                q_cal_unsorted=q_cal_unsorted,
                q_cal_sorted=q_cal_sorted,
                cqr_bucket=-2,  # dedicated cold-start CQR-r slot (g==0, zero tree execution)
                q_lo_factor=calibrator.q_lo_cold,
                q_hi_factor=calibrator.q_hi_cold,
                c_scale=1.0,
                crossed_cal=crossed_cal,
            )
        return Stage5CalibratedCqr(
            s4=s4,
            q_cal_unsorted=s4.q_pre_sorted,
            q_cal_sorted=s4.q_pre_sorted,
            cqr_bucket=-1,
            q_lo_factor=0.0,
            q_hi_factor=0.0,
            c_scale=1.0,
            crossed_cal=False,
        )

    if calibrator is None or s4.s3.s2.ood_triggered or not s1.base_valid:
        return Stage5CalibratedCqr(
            s4=s4,
            q_cal_unsorted=s4.q_pre_sorted,
            q_cal_sorted=s4.q_pre_sorted,
            cqr_bucket=-1,
            q_lo_factor=0.0,
            q_hi_factor=0.0,
            c_scale=1.0,
            crossed_cal=False,
        )

    q_lo_pre, q_50_pre, q_hi_pre = s4.q_pre_sorted
    w = max(q_hi_pre - q_lo_pre, cfg.min_cqr_width)
    q_lo_f, q_hi_f, c_scale, b_idx = calibrator.interpolate(s1.sd_raw_eb)
    g = s1.g_gate

    q_lo_cal = q_lo_pre - g * q_lo_f * w
    q_hi_cal = q_hi_pre + g * q_hi_f * w
    q_cal_unsorted = (q_lo_cal, q_50_pre, q_hi_cal)
    q_cal_sorted, crossed_cal, _ = _chernozhukov_sort3(q_cal_unsorted)
    return Stage5CalibratedCqr(
        s4=s4,
        q_cal_unsorted=q_cal_unsorted,
        q_cal_sorted=q_cal_sorted,
        cqr_bucket=b_idx,
        q_lo_factor=q_lo_f,
        q_hi_factor=q_hi_f,
        c_scale=c_scale,
        crossed_cal=crossed_cal,
    )


def stage6_fuse_and_finalize(
    s5: Stage5CalibratedCqr,
    config: FusionConfig | None = None,
    *,
    stat_v1_fallback: Callable[[], tuple[float, float, float]] | None = None,
) -> Stage6FinalPrediction:
    """Step 6: Inverse-variance fusion + round_half_even + physiological hard bounds."""
    if not isinstance(s5, Stage5CalibratedCqr):
        raise TypeError("Step 6 strictly requires Stage5CalibratedCqr")
    cfg = config or FusionConfig()
    s4 = s5.s4
    s3 = s4.s3
    s2 = s3.s2
    s1 = s2.s1

    def _emergency_fallback(reason: str) -> Stage6FinalPrediction:
        if stat_v1_fallback is not None:
            fb_lo, fb_pred, fb_hi = stat_v1_fallback()
        else:
            # Safe bounded statistical fallback using prior 28 +/- 7 days
            base_p = s1.q_50_stat if math.isfinite(s1.q_50_stat) else 28.0
            fb_pred = min(max(base_p, float(cfg.min_cycle_days)), float(cfg.max_cycle_days))
            half_w = min(max(s1.sigma_post if math.isfinite(s1.sigma_post) else 4.0, 2.0), 12.0)
            fb_lo = max(float(cfg.min_cycle_days), fb_pred - half_w)
            fb_hi = min(float(cfg.max_cycle_days), fb_pred + half_w)
        fb_lo, fb_pred, fb_hi = sorted((fb_lo, fb_pred, fb_hi))
        pi = int(min(max(round_half_even(fb_pred), cfg.min_cycle_days), cfg.max_cycle_days))
        li = int(min(max(round_half_even(fb_lo), cfg.min_cycle_days), pi))
        ui = int(max(min(round_half_even(fb_hi), cfg.max_cycle_days), pi))
        if ui - li < cfg.min_window_width:
            li = max(cfg.min_cycle_days, pi - 1)
            ui = min(cfg.max_cycle_days, li + cfg.min_window_width)
        elif ui - li > cfg.max_window_width:
            half = cfg.max_window_width // 2
            li = max(cfg.min_cycle_days, pi - half)
            ui = min(cfg.max_cycle_days, li + cfg.max_window_width)
        p_date = None
        wl_date = None
        wu_date = None
        if s1.period_start_date is not None:
            p_date = s1.period_start_date + timedelta(days=pi)
            if s1.reference_date is not None and p_date <= s1.reference_date:
                p_date = s1.reference_date + timedelta(days=1)
                pi = (p_date - s1.period_start_date).days
                li = min(li, pi)
                ui = max(ui, pi)
            wl_date = s1.period_start_date + timedelta(days=li)
            wu_date = s1.period_start_date + timedelta(days=ui)
        return Stage6FinalPrediction(
            pred_continuous=float(fb_pred),
            lower_continuous=float(fb_lo),
            upper_continuous=float(fb_hi),
            pred_cycle_len_int=pi,
            lower_cycle_len_int=li,
            upper_cycle_len_int=ui,
            predicted_date=p_date,
            window_lower_date=wl_date,
            window_upper_date=wu_date,
            w_ml=0.0,
            sigma_ml=float(s1.sigma_post if math.isfinite(s1.sigma_post) else 7.0),
            g_gate=0.0,
            clip_applied=False,
            crossed_raw=s4.crossed_raw,
            crossed_cal=s5.crossed_cal,
            cqr_bucket=-1,
            degradation_level=DegradationLevel.LEVEL_2_STAT_V1_EMERGENCY,
            fallback_reason=reason,
        )

    if not s1.base_valid:
        return _emergency_fallback("base_state_invalid")

    q_lo_cal, q_50_cal, q_hi_cal = s5.q_cal_sorted
    if s1.is_coldstart:
        level = DegradationLevel.LEVEL_0B_COLDSTART
        fb_reason = None
        w_ml = 0.0
        sigma_ml = s1.sigma_post
        # Keep point prediction strictly equal to adaptive_v2 q50_stat (g==0, zero tree contribution);
        # use cold-start CQR-r interval bounds if enabled in calibrator (otherwise pure q_lo_stat/q_hi_stat).
        (lo_cont, pred_cont, hi_cont), _, _ = _chernozhukov_sort3(
            (min(q_lo_cal, s1.q_50_stat), s1.q_50_stat, max(q_hi_cal, s1.q_50_stat))
        )
    elif s2.ood_triggered:
        level = DegradationLevel.LEVEL_1_ADAPTIVE_FALLBACK
        fb_reason = s2.fallback_reason
        w_ml = 0.0
        sigma_ml = s1.sigma_post
        (lo_cont, pred_cont, hi_cont), _, _ = _chernozhukov_sort3(
            (s1.q_lo_stat, s1.q_50_stat, s1.q_hi_stat)
        )
    else:
        level = DegradationLevel.LEVEL_0_HYBRID
        fb_reason = None
        # Step 6a: Asymmetric RMS width -> RMSE-scaled -> shrunk -> floored sigma_ML(x)
        h_lo = max(q_50_cal - q_lo_cal, 0.5)
        h_hi = max(q_hi_cal - q_50_cal, 0.5)
        s_asym = math.sqrt(0.5 * (h_lo * h_lo + h_hi * h_hi))
        sigma_raw = s5.c_scale * s_asym
        lam = cfg.lambda_var
        sigma_shrunk = math.sqrt(
            max(0.0, (1.0 - lam) * sigma_raw * sigma_raw + lam * s1.sigma_post * s1.sigma_post)
        )
        sigma_floor = max(cfg.sigma_floor_abs, cfg.sigma_floor_ratio * s1.sigma_post)
        sigma_ml = max(sigma_floor, sigma_shrunk)

        # Step 6b: Inverse-variance fusion (steady-state w_ml naturally capped <= 76.8%)
        prec_stat = 1.0 / (s1.sigma_post * s1.sigma_post)
        prec_ml = s1.g_gate / (sigma_ml * sigma_ml)
        w_ml = prec_ml / (prec_stat + prec_ml)
        pred_cont = s1.q_50_stat + w_ml * (q_50_cal - s1.q_50_stat)
        lo_cont = min(q_lo_cal, pred_cont)
        hi_cont = max(q_hi_cal, pred_cont)

    # Check finiteness before integer rounding
    if not (math.isfinite(pred_cont) and math.isfinite(lo_cont) and math.isfinite(hi_cont)):
        return _emergency_fallback("non_finite_final_continuous")

    pred_int = round_half_even(pred_cont)
    lo_int = round_half_even(lo_cont)
    hi_int = round_half_even(hi_cont)

    # Physiological hard-invariant checks (Blueprint §2.3 Step 6)
    if cfg.enforce_physiological_level2:
        width_int = hi_int - lo_int
        invariants_ok = (
            cfg.min_cycle_days <= pred_int <= cfg.max_cycle_days
            and lo_int <= pred_int <= hi_int
            and cfg.min_window_width <= width_int <= cfg.max_window_width
        )
        p_date = None
        wl_date = None
        wu_date = None
        if s1.period_start_date is not None:
            p_date = s1.period_start_date + timedelta(days=pred_int)
            wl_date = s1.period_start_date + timedelta(days=lo_int)
            wu_date = s1.period_start_date + timedelta(days=hi_int)
            if s1.reference_date is not None and p_date <= s1.reference_date:
                invariants_ok = False
        if not invariants_ok:
            return _emergency_fallback(
                f"physiological_invariant_violation(lo={lo_int},pred={pred_int},hi={hi_int})"
            )
    else:
        p_date = s1.period_start_date + timedelta(days=pred_int) if s1.period_start_date else None
        wl_date = s1.period_start_date + timedelta(days=lo_int) if s1.period_start_date else None
        wu_date = s1.period_start_date + timedelta(days=hi_int) if s1.period_start_date else None

    return Stage6FinalPrediction(
        pred_continuous=pred_cont,
        lower_continuous=lo_cont,
        upper_continuous=hi_cont,
        pred_cycle_len_int=pred_int,
        lower_cycle_len_int=lo_int,
        upper_cycle_len_int=hi_int,
        predicted_date=p_date,
        window_lower_date=wl_date,
        window_upper_date=wu_date,
        w_ml=w_ml,
        sigma_ml=sigma_ml,
        g_gate=s1.g_gate,
        clip_applied=s3.clip_applied,
        crossed_raw=s4.crossed_raw,
        crossed_cal=s5.crossed_cal,
        cqr_bucket=s5.cqr_bucket,
        degradation_level=level,
        fallback_reason=fb_reason,
    )


class HybridGuardrailPipeline:
    """Convenience runner executing the locked 6-step typed pipeline in strict order."""

    def __init__(
        self,
        calibrator: MondrianCqrCalibrator | None = None,
        config: FusionConfig | None = None,
    ) -> None:
        self.calibrator = calibrator
        self.config = config or FusionConfig()

    def run_single(
        self,
        s1: Stage1BaseOutput,
        raw_delta: Sequence[float] | np.ndarray | None,
        *,
        bundle_error: str | None = None,
        stat_v1_fallback: Callable[[], tuple[float, float, float]] | None = None,
    ) -> Stage6FinalPrediction:
        s2 = stage2_forward_and_ood(s1, raw_delta, self.config, bundle_error=bundle_error)
        s3 = stage3_pre_cqr_clip(s2, self.config)
        s4 = stage4_sort_pre_cqr(s3)
        s5 = stage5_apply_cqr_and_sort(s4, self.calibrator, self.config)
        return stage6_fuse_and_finalize(s5, self.config, stat_v1_fallback=stat_v1_fallback)

    def run_pre_cqr_batch(
        self,
        *,
        q_lo_stat: np.ndarray,
        q_50_stat: np.ndarray,
        q_hi_stat: np.ndarray,
        sigma_post: np.ndarray,
        n_eff: np.ndarray,
        sd_raw_eb: np.ndarray,
        raw_deltas: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run Steps 1..4 on a batch (used to produce strictly causal inputs for CQR-r fitting).

        Returns `(q_lo_pre, q_50_pre, q_hi_pre, g_gates)`.
        """
        n = q_lo_stat.shape[0]
        q_lo_p = np.empty(n, dtype=np.float64)
        q_50_p = np.empty(n, dtype=np.float64)
        q_hi_p = np.empty(n, dtype=np.float64)
        g_out = np.empty(n, dtype=np.float64)
        for i in range(n):
            s1 = stage1_from_values(
                q_lo_stat=float(q_lo_stat[i]),
                q_50_stat=float(q_50_stat[i]),
                q_hi_stat=float(q_hi_stat[i]),
                sigma_post=float(sigma_post[i]),
                n_eff=float(n_eff[i]),
                sd_raw_eb=float(sd_raw_eb[i]),
                config=self.config,
            )
            s2 = stage2_forward_and_ood(s1, raw_deltas[i], self.config)
            s3 = stage3_pre_cqr_clip(s2, self.config)
            s4 = stage4_sort_pre_cqr(s3)
            q_lo_p[i], q_50_p[i], q_hi_p[i] = s4.q_pre_sorted
            g_out[i] = s1.g_gate
        return q_lo_p, q_50_p, q_hi_p, g_out
