# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""PeriodIQ ML v2.0.0 Dual-Regime Multi-Modal Mature Predictor (`n < 6` vs `n >= 6`).

Combines:
- **Regime A (Cold-start / Early, `n < 6`)**: Pure Layer 1 (`AdaptiveV2Enhanced`)
  + Layer 2 (`IntraCycleSignalFusion`) — strictly zero ML tree contribution.
- **Regime B (Mature, `n >= 6`)**: Layer 1 + Layer 2 + Layer 3 `F=14` residual ML
  (`CatBoost MultiQuantile` -> `PIQB v1 F=14`, `LightGBM`, `Linear`, `MLP`) routed
  through the exact locked 6-step pipeline (`relative_to_q50` offset alignment ->
  OOD circuit breaker -> Pre-CQR `±1.5*sigma` clip -> Chernozhukov sort #1 ->
  Mondrian CQR-r w/ non-shrinking sparse guard -> Chernozhukov sort #2 ->
  inverse-variance fusion -> `round_half_even` -> physiological hard bounds).

Zero modifications to any v1.0.0 file (`models/*.py`, `adaptive_v2/engine.py`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable, Sequence

import numpy as np

from periodiq_ml.adaptive_v2.multimodal_fusion import (
    FEATURE_KEYS_V2,
    dual_regime_gate,
)
from periodiq_ml.adaptive_v2.special_math import hermite_smoothstep
from periodiq_ml.contracts.piqb_v1 import (
    NAN_MODE_AS_FALSE,
    FeatureMeta,
)
from periodiq_ml.models.cqr_mondrian import MondrianCqrCalibrator
from periodiq_ml.models.fusion_guardrail import (
    DegradationLevel,
    FusionConfig,
    Stage1BaseOutput,
    Stage6FinalPrediction,
    stage2_forward_and_ood,
    stage3_pre_cqr_clip,
    stage4_sort_pre_cqr,
    stage5_apply_cqr_and_sort,
    stage6_fuse_and_finalize,
)

# Canonical 14-feature metadata matching `configs/feature_schema_v2.yaml`
# Slots 0..6 identical to v1.0.0 core7; slots 7..13 ALL optional (flags=1).
DEFAULT_FEATURE_META_V2: tuple[FeatureMeta, ...] = (
    # Slots 0..6: core7
    FeatureMeta(0, NAN_MODE_AS_FALSE, 0, 0, -15.0, 20.0, float("nan")),  # stat.lag1_dev
    FeatureMeta(1, NAN_MODE_AS_FALSE, 0, 0, 0.5, 25.0, float("nan")),  # stat.sd_raw_eb
    FeatureMeta(2, NAN_MODE_AS_FALSE, 0, 0, 0.0, 30.0, float("nan")),  # stat.cld_med
    FeatureMeta(3, NAN_MODE_AS_FALSE, 0, 0, 0.0, 20.0, float("nan")),  # stat.n_eff
    FeatureMeta(4, NAN_MODE_AS_FALSE, 0, 0, 0.0, 1.0, float("nan")),  # stat.anom_rate
    FeatureMeta(5, NAN_MODE_AS_FALSE, 0, 1, 12.0, 60.0, float("nan")),  # profile.age_years (optional)
    FeatureMeta(6, NAN_MODE_AS_FALSE, 1, 0, 0.0, 1.0, 1.0),  # profile.age_is_missing
    # Slots 7..13: v2.0 optional multi-modal extensions (ALL flags=1 optional)
    FeatureMeta(7, NAN_MODE_AS_FALSE, 2, 1, 0.0, 2.0, float("nan")),  # profile.self_regularity_code
    FeatureMeta(8, NAN_MODE_AS_FALSE, 0, 1, 0.0, 1.0, float("nan")),  # cycle.recent_disruptor_rate
    FeatureMeta(9, NAN_MODE_AS_FALSE, 0, 1, -0.30, 0.30, float("nan")),  # weight.delta_90d_pct
    FeatureMeta(10, NAN_MODE_AS_FALSE, 0, 1, 0.0, 14.0, float("nan")),  # phone.tz_shift_hours
    FeatureMeta(11, NAN_MODE_AS_FALSE, 0, 1, 7.0, 45.0, float("nan")),  # signal.mucus_peak_cd
    FeatureMeta(12, NAN_MODE_AS_FALSE, 0, 1, -5.0, 12.0, float("nan")),  # signal.ppg_rhr_luteal_delta
    FeatureMeta(13, NAN_MODE_AS_FALSE, 1, 1, 0.0, 63.0, 0.0),  # signal.active_modality_mask
)


def build_default_feature_meta_v2(nan_modes: Sequence[int] | None = None) -> tuple[FeatureMeta, ...]:
    """Return canonical 14-dim FeatureMeta matching `configs/feature_schema_v2.yaml`."""
    if nan_modes is None:
        return DEFAULT_FEATURE_META_V2
    if len(nan_modes) != len(DEFAULT_FEATURE_META_V2):
        raise ValueError(f"Expected {len(DEFAULT_FEATURE_META_V2)} nan_modes, got {len(nan_modes)}")
    return tuple(
        FeatureMeta(
            feat_slot=fm.feat_slot,
            nan_mode=int(nan_modes[i]),
            signal_kind=fm.signal_kind,
            flags=fm.flags,
            valid_min=fm.valid_min,
            valid_max=fm.valid_max,
            fallback_val=fm.fallback_val,
        )
        for i, fm in enumerate(DEFAULT_FEATURE_META_V2)
    )


def compute_v2_regime_gate(
    n_valid: int,
    n_eff: float,
    *,
    gate_mode: str = "hard_n6",
) -> float:
    """Compute Layer 3 ML residual gate for v2.0 dual-regime routing.

    - `hard_n6`: strictly `0.0` when `n_valid < 6`, `1.0` when `n_valid >= 6`.
    - `smooth_n4_6`: cubic Hermite ramp `0.0 -> 1.0` across `n_eff in [4.0, 6.0]`.
    """
    if gate_mode == "hard_n6":
        return dual_regime_gate(n_valid, n_eff, mode="hard_n6")
    if gate_mode == "smooth_n4_6":
        return hermite_smoothstep(n_eff, low=4.0, high=6.0)
    raise ValueError(f"Unsupported gate_mode={gate_mode!r} (expected 'hard_n6' or 'smooth_n4_6')")


@dataclass(frozen=True, slots=True)
class V2DualRegimeConfig:
    """Configuration for Dual-Regime Multi-Modal Predictor."""

    gate_mode: str = "hard_n6"  # "hard_n6" | "smooth_n4_6"
    alpha_mode: str = "asymmetric"  # "asymmetric" (0.12/0.08) | "symmetric" (0.10/0.10)
    signal_aware_only: bool = False  # If True, bypass Layer 3 ML when active_modality_mask == 0
    ood_sigma_mult: float = 4.0
    ood_abs_cap_days: float = 25.0
    clip_sigma_mult: float = 1.5
    lambda_var: float = 0.20
    sigma_floor_abs: float = 1.2
    sigma_floor_ratio: float = 0.55
    enforce_physiological_level2: bool = True

    def to_fusion_config(self) -> FusionConfig:
        # Gate is explicitly pre-computed by `compute_v2_regime_gate`, so pass dummy n_low/n_high
        return FusionConfig(
            n_low=0.0,
            n_high=1.0,
            ood_sigma_mult=self.ood_sigma_mult,
            ood_abs_cap_days=self.ood_abs_cap_days,
            clip_sigma_mult=self.clip_sigma_mult,
            lambda_var=self.lambda_var,
            sigma_floor_abs=self.sigma_floor_abs,
            sigma_floor_ratio=self.sigma_floor_ratio,
            alpha_mode=self.alpha_mode,
            residual_mode="relative_to_q50",
            enforce_physiological_level2=self.enforce_physiological_level2,
        )


def _make_v2_stage1(
    *,
    q_lo_l12: float,
    q_50_l12: float,
    q_hi_l12: float,
    sigma_l12: float,
    n_valid: int,
    n_eff: float,
    sd_raw_eb: float,
    active_modality_mask: int,
    config: V2DualRegimeConfig,
    period_start_date: date | None = None,
    reference_date: date | None = None,
) -> tuple[Stage1BaseOutput, bool]:
    """Construct Stage1BaseOutput carrying the exact v2.0 dual-regime gate."""
    base_valid = (
        math.isfinite(q_lo_l12)
        and math.isfinite(q_50_l12)
        and math.isfinite(q_hi_l12)
        and math.isfinite(sigma_l12)
        and sigma_l12 > 0.0
        and math.isfinite(n_eff)
        and n_eff >= 0.0
    )
    if not base_valid:
        g = 0.0
        bypassed_signal_aware = False
    elif config.signal_aware_only and active_modality_mask == 0:
        g = 0.0
        bypassed_signal_aware = True
    else:
        g = compute_v2_regime_gate(n_valid, n_eff, gate_mode=config.gate_mode)
        bypassed_signal_aware = False

    s1 = Stage1BaseOutput(
        q_lo_stat=float(q_lo_l12),
        q_50_stat=float(q_50_l12),
        q_hi_stat=float(q_hi_l12),
        sigma_post=float(sigma_l12),
        n_eff=float(n_eff),
        g_gate=float(g),
        sd_raw_eb=float(sd_raw_eb),
        is_coldstart=(g <= 0.0),
        base_valid=base_valid,
        period_start_date=period_start_date,
        reference_date=reference_date,
    )
    return s1, bypassed_signal_aware


class V2DualRegimePredictor:
    """Dual-regime predictor wrapping Layer 1+2 base outputs + optional Layer 3 F=14 ML."""

    def __init__(
        self,
        model: Any | None = None,
        calibrator: MondrianCqrCalibrator | None = None,
        config: V2DualRegimeConfig | None = None,
    ) -> None:
        self.model = model
        self.calibrator = calibrator
        self.config = config or V2DualRegimeConfig()
        self._fusion_cfg = self.config.to_fusion_config()

    def predict_single(
        self,
        *,
        q_lo_l12: float,
        q_50_l12: float,
        q_hi_l12: float,
        sigma_l12: float,
        n_valid: int,
        n_eff: float,
        sd_raw_eb: float,
        features_v2: Sequence[float] | np.ndarray,
        active_modality_mask: int | None = None,
        period_start_date: date | None = None,
        reference_date: date | None = None,
        stat_v1_fallback: Callable[[], tuple[float, float, float]] | None = None,
    ) -> Stage6FinalPrediction:
        """Predict one observation through Dual-Regime Layer 1+2 -> optional Layer 3 F=14."""
        x_arr = np.asarray(features_v2, dtype=np.float32)
        if x_arr.shape != (len(FEATURE_KEYS_V2),):
            raise ValueError(f"Expected {len(FEATURE_KEYS_V2)} features, got {x_arr.shape}")
        if active_modality_mask is None:
            raw_m = float(x_arr[13])
            active_modality_mask = int(raw_m) if math.isfinite(raw_m) else 0

        s1, _ = _make_v2_stage1(
            q_lo_l12=q_lo_l12,
            q_50_l12=q_50_l12,
            q_hi_l12=q_hi_l12,
            sigma_l12=sigma_l12,
            n_valid=n_valid,
            n_eff=n_eff,
            sd_raw_eb=sd_raw_eb,
            active_modality_mask=active_modality_mask,
            config=self.config,
            period_start_date=period_start_date,
            reference_date=reference_date,
        )

        # Strictly zero model forward call in Regime A (g == 0.0) or when model is None
        if s1.is_coldstart or self.model is None:
            raw_q: np.ndarray | None = None
            if self.model is None and not s1.is_coldstart:
                # Layer 1+2 only baseline with optional CQR-r
                s1 = Stage1BaseOutput(
                    q_lo_stat=s1.q_lo_stat,
                    q_50_stat=s1.q_50_stat,
                    q_hi_stat=s1.q_hi_stat,
                    sigma_post=s1.sigma_post,
                    n_eff=s1.n_eff,
                    g_gate=0.0,
                    sd_raw_eb=s1.sd_raw_eb,
                    is_coldstart=True,
                    base_valid=s1.base_valid,
                    period_start_date=s1.period_start_date,
                    reference_date=s1.reference_date,
                )
        else:
            raw_q = np.asarray(self.model.predict(x_arr[None, :])[0], dtype=np.float64)

        s2 = stage2_forward_and_ood(s1, raw_q, self._fusion_cfg)
        s3 = stage3_pre_cqr_clip(s2, self._fusion_cfg)
        s4 = stage4_sort_pre_cqr(s3)
        s5 = stage5_apply_cqr_and_sort(s4, self.calibrator, self._fusion_cfg)
        return stage6_fuse_and_finalize(s5, self._fusion_cfg, stat_v1_fallback=stat_v1_fallback)

    def predict_batch(
        self,
        *,
        q_lo_l12: np.ndarray,
        q_50_l12: np.ndarray,
        q_hi_l12: np.ndarray,
        sigma_l12: np.ndarray,
        n_valid: np.ndarray,
        n_eff: np.ndarray,
        sd_raw_eb: np.ndarray,
        X_v2: np.ndarray,
        active_modality_mask: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Fast vectorized-forward batch prediction across N snapshots."""
        n = int(X_v2.shape[0])
        if X_v2.shape != (n, len(FEATURE_KEYS_V2)):
            raise ValueError(f"Expected X_v2 shape ({n}, {len(FEATURE_KEYS_V2)}), got {X_v2.shape}")

        if active_modality_mask is None:
            m_col = X_v2[:, 13]
            masks = np.where(np.isfinite(m_col), m_col, 0.0).astype(np.int64)
        else:
            masks = np.asarray(active_modality_mask, dtype=np.int64)

        raw_q_all: np.ndarray | None = None
        if self.model is not None:
            # Compute gate mask first to avoid unnecessary inference on Regime A rows
            gates_pre = np.array(
                [
                    0.0
                    if (self.config.signal_aware_only and int(masks[i]) == 0)
                    else compute_v2_regime_gate(int(n_valid[i]), float(n_eff[i]), gate_mode=self.config.gate_mode)
                    for i in range(n)
                ],
                dtype=np.float64,
            )
            raw_q_all = np.zeros((n, 3), dtype=np.float64)
            active_idx = np.where(gates_pre > 0.0)[0]
            if active_idx.size > 0:
                raw_q_all[active_idx] = np.asarray(
                    self.model.predict(X_v2[active_idx].astype(np.float32)), dtype=np.float64
                )

        lo_out = np.empty(n, dtype=np.float64)
        mid_out = np.empty(n, dtype=np.float64)
        hi_out = np.empty(n, dtype=np.float64)
        g_out = np.empty(n, dtype=np.float64)
        w_ml_out = np.empty(n, dtype=np.float64)
        ood_out = np.zeros(n, dtype=bool)
        clip_out = np.zeros(n, dtype=bool)
        cross_out = np.zeros(n, dtype=bool)

        for i in range(n):
            s1, _ = _make_v2_stage1(
                q_lo_l12=float(q_lo_l12[i]),
                q_50_l12=float(q_50_l12[i]),
                q_hi_l12=float(q_hi_l12[i]),
                sigma_l12=float(sigma_l12[i]),
                n_valid=int(n_valid[i]),
                n_eff=float(n_eff[i]),
                sd_raw_eb=float(sd_raw_eb[i]),
                active_modality_mask=int(masks[i]),
                config=self.config,
            )
            raw_i = None if (raw_q_all is None or s1.is_coldstart) else raw_q_all[i]
            s2 = stage2_forward_and_ood(s1, raw_i, self._fusion_cfg)
            s3 = stage3_pre_cqr_clip(s2, self._fusion_cfg)
            s4 = stage4_sort_pre_cqr(s3)
            s5 = stage5_apply_cqr_and_sort(s4, self.calibrator, self._fusion_cfg)
            s6 = stage6_fuse_and_finalize(s5, self._fusion_cfg)

            lo_out[i] = s6.lower_continuous
            mid_out[i] = s6.pred_continuous
            hi_out[i] = s6.upper_continuous
            g_out[i] = s6.g_gate
            w_ml_out[i] = s6.w_ml
            ood_out[i] = s6.degradation_level == DegradationLevel.LEVEL_1_ADAPTIVE_FALLBACK
            clip_out[i] = s6.clip_applied
            cross_out[i] = not (
                s6.lower_continuous <= s6.pred_continuous <= s6.upper_continuous
                and s6.lower_cycle_len_int <= s6.pred_cycle_len_int <= s6.upper_cycle_len_int
            )

        return {
            "lo": lo_out,
            "mid": mid_out,
            "hi": hi_out,
            "g_gate": g_out,
            "w_ml": w_ml_out,
            "ood": ood_out,
            "clip": clip_out,
            "crossed": cross_out,
        }

    def run_pre_cqr_mature_batch(
        self,
        *,
        q_lo_l12: np.ndarray,
        q_50_l12: np.ndarray,
        q_hi_l12: np.ndarray,
        sigma_l12: np.ndarray,
        n_valid: np.ndarray,
        n_eff: np.ndarray,
        sd_raw_eb: np.ndarray,
        X_v2: np.ndarray,
        active_modality_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run Steps 1..4 for CQR-r fitting strictly on `cal` mature rows."""
        if self.model is None:
            raise RuntimeError("run_pre_cqr_mature_batch requires a fitted residual model")
        n = int(X_v2.shape[0])
        masks = (
            np.where(np.isfinite(X_v2[:, 13]), X_v2[:, 13], 0.0).astype(np.int64)
            if active_modality_mask is None
            else np.asarray(active_modality_mask, dtype=np.int64)
        )
        raw_q = np.asarray(self.model.predict(X_v2.astype(np.float32)), dtype=np.float64)
        lo_p = np.empty(n, dtype=np.float64)
        mid_p = np.empty(n, dtype=np.float64)
        hi_p = np.empty(n, dtype=np.float64)
        g_out = np.empty(n, dtype=np.float64)
        for i in range(n):
            s1, _ = _make_v2_stage1(
                q_lo_l12=float(q_lo_l12[i]),
                q_50_l12=float(q_50_l12[i]),
                q_hi_l12=float(q_hi_l12[i]),
                sigma_l12=float(sigma_l12[i]),
                n_valid=int(n_valid[i]),
                n_eff=float(n_eff[i]),
                sd_raw_eb=float(sd_raw_eb[i]),
                active_modality_mask=int(masks[i]),
                config=self.config,
            )
            s2 = stage2_forward_and_ood(s1, None if s1.is_coldstart else raw_q[i], self._fusion_cfg)
            s3 = stage3_pre_cqr_clip(s2, self._fusion_cfg)
            s4 = stage4_sort_pre_cqr(s3)
            lo_p[i], mid_p[i], hi_p[i] = s4.q_pre_sorted
            g_out[i] = s1.g_gate
        return lo_p, mid_p, hi_p, g_out
