# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Leak-free rolling-origin walk-forward evaluator supporting Day-1 and Overdue probes.

Supports any candidate predictor implementing `PredictorAdapter`:
- `StatV1Adapter` (frozen PeriodIQ v4.0.0 `StatisticalPredictionEngine`)
- `AdaptiveV2Adapter` (`statistical_adaptive_v2`: Log-NIG + FW SkipTrack + Hawkins CUSUM)
- `HybridResidualAdapter` (`adaptive_v2` + ANY ML residual predictor: CatBoost, LightGBM,
  Linear, MLP + strict PRE-CQR `±1.5 * sigma_post` clipping + Mondrian CQR-r +
  Chernozhukov monotone rearrangement + `round_half_even`)

All inputs are strictly truncated via `PointInTimeContext.as_of_reference_date()` semantics
with causal `sd_raw_eb`, `n_eff`, and `is_anomalous_causal` computed solely from `cycles[:t-1]`.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np
import pandas as pd

from periodiq_ml.adaptive_v2.engine import (
    FEATURE_KEYS_V1,
    AdaptiveEngine,
    AdaptiveModelState,
    extract_features_v1,
)
from periodiq_ml.adaptive_v2.log_nig_welford import (
    MAX_CYCLE_DAYS,
    MIN_CYCLE_DAYS,
    S_PRED_FLOOR,
)
from periodiq_ml.adaptive_v2.skiptrack_fw import day_by_day_update, fw_component_params
from periodiq_ml.adaptive_v2.stat_v1_baseline import AlgoStats, StatisticalPredictionEngine
from periodiq_ml.adaptive_v2.special_math import norm_cdf, round_half_even, student_t_cdf
from periodiq_ml.data.point_in_time import (
    CycleRecord,
    PointInTimeContext,
    compute_causal_age_years,
)
from periodiq_ml.evaluation.metrics import (
    DEFAULT_CRPS_HI,
    DEFAULT_CRPS_LO,
    quantile_vector_to_discrete_cdf,
)

DEFAULT_TAUS_80_SYM: tuple[float, float, float] = (0.10, 0.50, 0.90)
DEFAULT_TAUS_80_ASYM: tuple[float, float, float] = (0.12, 0.50, 0.92)


@dataclass(frozen=True)
class ModelStepPrediction:
    """Unified output emitted by any predictor adapter on a single evaluation probe."""

    q_lo: float
    q_med: float
    q_hi: float
    q_lo_raw: float
    q_med_raw: float
    q_hi_raw: float
    lower_int: int
    pred_int: int
    upper_int: int
    alpha_lo: float
    alpha_hi: float
    sigma_post: float
    n_eff: float
    ml_gate_g: float
    p_missed: float
    should_prompt_skip_check: bool
    clip_applied: bool
    cdf_grid: np.ndarray  # length = (support_hi - support_lo + 1)
    q15: float | None = None
    q85: float | None = None
    cp_reset_count: int = 0


class PredictorAdapter(Protocol):
    """Protocol for plug-and-play candidate prediction engines."""

    name: str

    def predict_probe(
        self,
        *,
        past_legal_cycles: Sequence[float],
        past_cycles_with_flags: Sequence[tuple[float, bool]],
        last_period_start: dt.date,
        age_years: float | None,
        current_cycle_day: int,
        adaptive_state: AdaptiveModelState,
        support_lo: int = DEFAULT_CRPS_LO,
        support_hi: int = DEFAULT_CRPS_HI,
    ) -> ModelStepPrediction:
        ...


def _to_date(val: Any) -> dt.date | None:
    if val is None or pd.isna(val):
        return None
    if isinstance(val, dt.date) and not isinstance(val, dt.datetime):
        return val
    if isinstance(val, (dt.datetime, pd.Timestamp)):
        return val.date()
    return dt.date.fromisoformat(str(val)[:10])


def _normal_discrete_cdf(mu: float, sigma: float, support_lo: int, support_hi: int) -> np.ndarray:
    s = max(float(sigma), 1e-6)
    grid = np.arange(support_lo, support_hi + 1, dtype=np.float64)
    # Continuity-corrected integer CDF P(round(Y) <= k) = Phi((k + 0.5 - mu) / s)
    return np.array([norm_cdf((k + 0.5 - mu) / s) for k in grid], dtype=np.float64)


def adaptive_v2_discrete_cdf(
    state: AdaptiveModelState,
    *,
    current_cycle_day: int = 1,
    support_lo: int = DEFAULT_CRPS_LO,
    support_hi: int = DEFAULT_CRPS_HI,
) -> np.ndarray:
    """Exact discrete CDF on integers `[support_lo, support_hi]` for `statistical_adaptive_v2`."""
    post = state.posterior
    grid = np.arange(support_lo, support_hi + 1, dtype=np.float64)

    if current_cycle_day < 15:
        out = np.empty_like(grid)
        for i, k in enumerate(grid):
            log_k = math.log(k + 0.5)
            z = (log_k - post.mu_n) / max(post.s_scale, 1e-9)
            out[i] = min(max(student_t_cdf(z, post.nu_n), 0.0), 1.0)
        return out

    # Day-by-day SkipTrack FW mixture conditional on Y > current_cycle_day
    s_pred = max(post.s_pred, S_PRED_FLOOR)
    pi_vec = state.skip_prior_probs()
    cond = day_by_day_update(float(current_cycle_day), post.mu_n, s_pred, pi_vec, taus=(0.50,))
    fw_params = [fw_component_params(idx + 1, post.mu_n, s_pred) for idx in range(len(pi_vec))]
    log_t = math.log(max(float(current_cycle_day), 1.0))

    # Precompute component survival at t_day
    from periodiq_ml.adaptive_v2.special_math import log_normal_sf

    log_s_t = [log_normal_sf((log_t - mc) / sc) for mc, sc in fw_params]
    out = np.empty_like(grid)
    for i, k in enumerate(grid):
        val = k + 0.5
        if val <= current_cycle_day:
            out[i] = 0.0
            continue
        log_v = math.log(val)
        surv = 0.0
        for pk, (mc, sc), lst in zip(cond.c_post, fw_params, log_s_t):
            if pk <= 0.0:
                continue
            ls = log_normal_sf((log_v - mc) / sc)
            lr = min(0.0, ls - lst)
            if lr > -745.0:
                surv += pk * math.exp(lr)
        out[i] = min(max(1.0 - surv, 0.0), 1.0)
    return out


class StatV1Adapter:
    """Adapter for frozen PeriodIQ v4.0.0 `stat-v1` baseline."""

    def __init__(self, name: str = "stat_v1") -> None:
        self.name = name
        self._engine = StatisticalPredictionEngine()

    def predict_probe(
        self,
        *,
        past_legal_cycles: Sequence[float],
        past_cycles_with_flags: Sequence[tuple[float, bool]],
        last_period_start: dt.date,
        age_years: float | None,
        current_cycle_day: int,
        adaptive_state: AdaptiveModelState,
        support_lo: int = DEFAULT_CRPS_LO,
        support_hi: int = DEFAULT_CRPS_HI,
    ) -> ModelStepPrediction:
        core = AlgoStats.predict_core(past_legal_cycles, prev_ema=AlgoStats.replay_ema(past_legal_cycles, exclude_last=True))
        pred_float = float(core.predicted_cycle)
        half_float = float(core.interval_days)
        q_lo = pred_float - half_float
        q_hi = pred_float + half_float
        pred_int = round_half_even(pred_float)
        half_int = round_half_even(half_float)
        lo_int = pred_int - half_int
        hi_int = pred_int + half_int

        # Infer approximate Gaussian sigma matching interval half-width (~1.5 * std_eff)
        sigma_eff = max(half_float / 1.2815515655446004, 1.0)
        cdf = _normal_discrete_cdf(pred_float, sigma_eff, support_lo, support_hi)
        return ModelStepPrediction(
            q_lo=q_lo,
            q_med=pred_float,
            q_hi=q_hi,
            q_lo_raw=q_lo,
            q_med_raw=pred_float,
            q_hi_raw=q_hi,
            lower_int=lo_int,
            pred_int=pred_int,
            upper_int=hi_int,
            alpha_lo=0.10,
            alpha_hi=0.10,
            sigma_post=float(core.std),
            n_eff=float(core.n_eff),
            ml_gate_g=0.0,
            p_missed=0.0,
            should_prompt_skip_check=False,
            clip_applied=False,
            cdf_grid=cdf,
            q15=pred_float - 1.0364333894937898 * sigma_eff,
            q85=pred_float + 1.0364333894937898 * sigma_eff,
            cp_reset_count=0,
        )


class AdaptiveV2Adapter:
    """Adapter for pure closed-form `statistical_adaptive_v2`."""

    def __init__(
        self,
        name: str = "adaptive_v2",
        *,
        asymmetric_80: bool = True,
        engine: AdaptiveEngine | None = None,
    ) -> None:
        self.name = name
        self.asymmetric_80 = asymmetric_80
        self._engine = engine or AdaptiveEngine()

    def predict_probe(
        self,
        *,
        past_legal_cycles: Sequence[float],
        past_cycles_with_flags: Sequence[tuple[float, bool]],
        last_period_start: dt.date,
        age_years: float | None,
        current_cycle_day: int,
        adaptive_state: AdaptiveModelState,
        support_lo: int = DEFAULT_CRPS_LO,
        support_hi: int = DEFAULT_CRPS_HI,
    ) -> ModelStepPrediction:
        snap = self._engine.predict_as_of_day(adaptive_state, current_cycle_day=current_cycle_day)
        if self.asymmetric_80:
            q_lo, q_med, q_hi = snap.q12, snap.q50, snap.q92
            a_lo, a_hi = 0.12, 0.08
        else:
            q_lo, q_med, q_hi = snap.q10, snap.q50, snap.q90
            a_lo, a_hi = 0.10, 0.10

        lo_i = round_half_even(q_lo)
        med_i = round_half_even(q_med)
        hi_i = round_half_even(q_hi)
        if lo_i > med_i:
            lo_i = med_i
        if hi_i < med_i:
            hi_i = med_i
        if current_cycle_day >= 15 and med_i <= current_cycle_day:
            med_i = current_cycle_day + 1
            hi_i = max(hi_i, med_i)

        cdf = adaptive_v2_discrete_cdf(
            adaptive_state,
            current_cycle_day=current_cycle_day,
            support_lo=support_lo,
            support_hi=support_hi,
        )
        return ModelStepPrediction(
            q_lo=q_lo,
            q_med=q_med,
            q_hi=q_hi,
            q_lo_raw=q_lo,
            q_med_raw=q_med,
            q_hi_raw=q_hi,
            lower_int=lo_i,
            pred_int=med_i,
            upper_int=hi_i,
            alpha_lo=a_lo,
            alpha_hi=a_hi,
            sigma_post=snap.sigma_post,
            n_eff=snap.n_eff,
            ml_gate_g=snap.ml_gate_g,
            p_missed=snap.p_missed_cycle,
            should_prompt_skip_check=snap.should_prompt_skip_check,
            clip_applied=False,
            cdf_grid=cdf,
            q15=snap.q15,
            q85=snap.q85,
            cp_reset_count=adaptive_state.cp_reset_count,
        )


@dataclass(frozen=True)
class MondrianCQRTable:
    """Piecewise-linear Mondrian CQR-r adjustment table indexed by causal `sd_raw_eb`.

    Supports optional `c_scales` (for `fusion_guardrail.py` Step 6 inverse-variance fusion)
    and optional cold-start CQR-r scalars `(cold_q_lo, cold_q_hi)` applied when `g == 0`
    while keeping `ml_gate_g == 0.0` and zero residual tree execution.
    """

    centers: tuple[float, ...] = (2.5, 4.5, 8.0)
    d_lo: tuple[float, ...] = (0.0, 0.0, 0.0)
    d_hi: tuple[float, ...] = (0.0, 0.0, 0.0)
    c_scales: tuple[float, ...] = (1.0, 1.0, 1.0)
    lambda_var: float = 0.20
    sigma_floor_abs: float = 1.2
    sigma_floor_ratio: float = 0.55
    cold_q_lo: float = 0.0
    cold_q_hi: float = 0.0

    def interpolate(self, sd_raw_eb: float) -> tuple[float, float, float]:
        if not math.isfinite(sd_raw_eb):
            mid = len(self.centers) // 2
            return self.d_lo[mid], self.d_hi[mid], self.c_scales[mid]
        c = np.asarray(self.centers, dtype=np.float64)
        lo_s = float(np.interp(sd_raw_eb, c, np.asarray(self.d_lo, dtype=np.float64)))
        hi_s = float(np.interp(sd_raw_eb, c, np.asarray(self.d_hi, dtype=np.float64)))
        cs_s = float(np.interp(sd_raw_eb, c, np.asarray(self.c_scales, dtype=np.float64)))
        return lo_s, hi_s, cs_s


def _safe_sort3(a: float, b: float, c: float) -> tuple[float, float, float]:
    xs = sorted((a, b, c))
    return xs[0], xs[1], xs[2]


class HybridResidualAdapter:
    """Hybrid engine wrapping `adaptive_v2` + ANY residual predictor with strict guardrail order.

    Matches `periodiq_ml.models.fusion_guardrail.HybridGuardrailPipeline` step-for-step:
    1. `adaptive_v2` base quantiles `(q_lo_stat, q_50_stat, q_hi_stat)` + unsquashed `sigma_post` + `ml_gate_g`
       (When `g == 0`, skip residual tree completely; optionally apply cold-start `(cold_q_lo, cold_q_hi)` CQR-r.)
    2. Residual inference & semantic offset alignment:
       - `residual_mode="from_median"` (default, matching `train_experiments.py` target `y - q_50_stat`):
         `delta_offset_k = raw_q_k - (q_k_stat - q_50_stat)` (zero double-counting!)
       - `residual_mode="direct_offset"`: `delta_offset_k = raw_delta_k`
       Run OOD circuit breaker on `max(|delta_offset|) > min(4.0 * sigma_post, 25.0)`.
    3. **Pre-CQR** residual clipping to `[-1.5 * sigma_post, +1.5 * sigma_post]` before adding to `q_k_stat`
    4. Chernozhukov monotone rearrangement #1 (sort)
    5. Mondrian CQR-r adjustment (`q_lo -= g * q_lo_f * w`, `q_hi += g * q_hi_f * w`, `w = max(q_hi - q_lo, 1.0)`)
       + Chernozhukov monotone rearrangement #2 (guarantees 0.0% crossing)
    6. Inverse-variance point fusion (`sigma_ML(x)` + `w_ML`) + `round_half_even` integer calendar alignment
    """

    def __init__(
        self,
        name: str,
        residual_fn: Callable[[np.ndarray, dict[str, float]], Sequence[float]],
        *,
        cqr_table: MondrianCQRTable | None = None,
        asymmetric_80: bool = True,
        residual_mode: str = "from_median",
        feature_keys: Sequence[str] = FEATURE_KEYS_V1,
        clip_mult: float = 1.5,
        ood_abort_mult: float = 4.0,
        ood_abort_abs_days: float = 25.0,
        engine: AdaptiveEngine | None = None,
        apply_residual_on_overdue: bool = False,
    ) -> None:
        if residual_mode not in ("from_median", "direct_offset"):
            raise ValueError(f"Unsupported residual_mode: {residual_mode!r}")
        self.name = name
        self.residual_fn = residual_fn
        self.cqr_table = cqr_table
        self.asymmetric_80 = asymmetric_80
        self.residual_mode = residual_mode
        self.feature_keys = tuple(feature_keys)
        self.clip_mult = float(clip_mult)
        self.ood_abort_mult = float(ood_abort_mult)
        self.ood_abort_abs_days = float(ood_abort_abs_days)
        self._engine = engine or AdaptiveEngine()
        self.apply_residual_on_overdue = apply_residual_on_overdue

    def predict_probe(
        self,
        *,
        past_legal_cycles: Sequence[float],
        past_cycles_with_flags: Sequence[tuple[float, bool]],
        last_period_start: dt.date,
        age_years: float | None,
        current_cycle_day: int,
        adaptive_state: AdaptiveModelState,
        support_lo: int = DEFAULT_CRPS_LO,
        support_hi: int = DEFAULT_CRPS_HI,
    ) -> ModelStepPrediction:
        snap = self._engine.predict_as_of_day(adaptive_state, current_cycle_day=current_cycle_day)
        if self.asymmetric_80:
            base_lo, base_med, base_hi = snap.q12, snap.q50, snap.q92
            a_lo, a_hi = 0.12, 0.08
        else:
            base_lo, base_med, base_hi = snap.q10, snap.q50, snap.q90
            a_lo, a_hi = 0.10, 0.10

        g = snap.ml_gate_g
        sigma_post = snap.sigma_post
        clip_applied = False
        q_lo_raw, q_med_raw, q_hi_raw = base_lo, base_med, base_hi

        # Cold-start pass-through (Level 0-B) or Overdue conditional survival (SkipTrack dominates)
        use_ml = g > 0.0 and (current_cycle_day < 15 or self.apply_residual_on_overdue)
        if not use_ml:
            q_lo, q_med, q_hi = base_lo, base_med, base_hi
            if (
                current_cycle_day < 15
                and self.cqr_table is not None
                and (self.cqr_table.cold_q_lo != 0.0 or self.cqr_table.cold_q_hi != 0.0)
            ):
                w_cold = max(base_hi - base_lo, 1.0)
                q_lo, q_med, q_hi = _safe_sort3(
                    base_lo - self.cqr_table.cold_q_lo * w_cold,
                    base_med,
                    base_hi + self.cqr_table.cold_q_hi * w_cold,
                )
                taus = (a_lo, 0.50, 1.0 - a_hi)
                cdf = quantile_vector_to_discrete_cdf(
                    taus,
                    np.array([q_lo, q_med, q_hi], dtype=np.float64),
                    support_lo=support_lo,
                    support_hi=support_hi,
                )
            else:
                cdf = adaptive_v2_discrete_cdf(
                    adaptive_state,
                    current_cycle_day=current_cycle_day,
                    support_lo=support_lo,
                    support_hi=support_hi,
                )
        else:
            feats = extract_features_v1(past_legal_cycles, adaptive_state, age_years=age_years)
            if "stat.lag2_dev" in self.feature_keys:
                mu_stat = math.exp(adaptive_state.mu_n)
                feats["stat.lag2_dev"] = (
                    min(max(float(past_legal_cycles[-2]) - mu_stat, -15.0), 20.0)
                    if len(past_legal_cycles) >= 2
                    else math.nan
                )
            x_f32 = np.array([feats[k] for k in self.feature_keys], dtype=np.float32)
            raw_pred = self.residual_fn(x_f32, feats)
            r0, r1, r2 = float(raw_pred[0]), float(raw_pred[1]), float(raw_pred[2])

            if not (math.isfinite(r0) and math.isfinite(r1) and math.isfinite(r2)):
                q_lo, q_med, q_hi = base_lo, base_med, base_hi
                cdf = adaptive_v2_discrete_cdf(
                    adaptive_state,
                    current_cycle_day=current_cycle_day,
                    support_lo=support_lo,
                    support_hi=support_hi,
                )
            else:
                # Semantic offset alignment: eliminate double-counting when target is (y - q50_stat)
                if self.residual_mode == "from_median":
                    d_lo_ml = r0 - (base_lo - base_med)
                    d_med_ml = r1
                    d_hi_ml = r2 - (base_hi - base_med)
                else:
                    d_lo_ml, d_med_ml, d_hi_ml = r0, r1, r2

                # Level 1 fallback guard: extreme OOD leaf output on true residual offset
                ood_limit = min(self.ood_abort_mult * sigma_post, self.ood_abort_abs_days)
                if max(abs(d_lo_ml), abs(d_med_ml), abs(d_hi_ml)) > ood_limit:
                    q_lo, q_med, q_hi = base_lo, base_med, base_hi
                    cdf = adaptive_v2_discrete_cdf(
                        adaptive_state,
                        current_cycle_day=current_cycle_day,
                        support_lo=support_lo,
                        support_hi=support_hi,
                    )
                else:
                    q_lo_raw = base_lo + g * d_lo_ml
                    q_med_raw = base_med + g * d_med_ml
                    q_hi_raw = base_hi + g * d_hi_ml

                    # STRICT STEP 3: PRE-CQR residual clipping using unsquashed sigma_post
                    clip_bound = self.clip_mult * sigma_post
                    dl = g * d_lo_ml
                    dm = g * d_med_ml
                    dh = g * d_hi_ml
                    dl_c = min(max(dl, -clip_bound), clip_bound)
                    dm_c = min(max(dm, -clip_bound), clip_bound)
                    dh_c = min(max(dh, -clip_bound), clip_bound)
                    clip_applied = (
                        abs(dl_c - dl) > 1e-12
                        or abs(dm_c - dm) > 1e-12
                        or abs(dh_c - dh) > 1e-12
                    )

                    # STRICT STEP 4: Pre-CQR Chernozhukov monotone rearrangement #1
                    pre_lo, pre_med, pre_hi = _safe_sort3(base_lo + dl_c, base_med + dm_c, base_hi + dh_c)

                    # STRICT STEP 5: Mondrian CQR-r adjustment (scaled by g) + sort #2
                    if self.cqr_table is not None:
                        sd_val = feats["stat.sd_raw_eb"]
                        s_lo, s_hi, c_scale = self.cqr_table.interpolate(sd_val)
                        lam_v = self.cqr_table.lambda_var
                        sf_abs = self.cqr_table.sigma_floor_abs
                        sf_rat = self.cqr_table.sigma_floor_ratio
                        w_scale = max(pre_hi - pre_lo, 1.0)
                        post_lo = pre_lo - g * s_lo * w_scale
                        post_hi = pre_hi + g * s_hi * w_scale
                        post_med = pre_med
                    else:
                        c_scale = 1.0
                        lam_v = 0.20
                        sf_abs = 1.2
                        sf_rat = 0.55
                        post_lo, post_med, post_hi = pre_lo, pre_med, pre_hi

                    q_lo_cal, q_med_cal, q_hi_cal = _safe_sort3(post_lo, post_med, post_hi)

                    # STRICT STEP 6: Inverse-variance point fusion (matches fusion_guardrail.py)
                    h_lo = max(q_med_cal - q_lo_cal, 0.5)
                    h_hi = max(q_hi_cal - q_med_cal, 0.5)
                    s_asym = math.sqrt(0.5 * (h_lo * h_lo + h_hi * h_hi))
                    sigma_raw = c_scale * s_asym
                    sigma_shrunk = math.sqrt(
                        max(0.0, (1.0 - lam_v) * sigma_raw * sigma_raw + lam_v * sigma_post * sigma_post)
                    )
                    sigma_floor = max(sf_abs, sf_rat * sigma_post)
                    sigma_ml = max(sigma_floor, sigma_shrunk)
                    prec_stat = 1.0 / (sigma_post * sigma_post)
                    prec_ml = g / (sigma_ml * sigma_ml)
                    w_ml = prec_ml / (prec_stat + prec_ml)
                    q_med = base_med + w_ml * (q_med_cal - base_med)
                    q_lo = min(q_lo_cal, q_med)
                    q_hi = max(q_hi_cal, q_med)

                    taus = (a_lo, 0.50, 1.0 - a_hi)
                    cdf = quantile_vector_to_discrete_cdf(
                        taus,
                        np.array([q_lo, q_med, q_hi], dtype=np.float64),
                        support_lo=support_lo,
                        support_hi=support_hi,
                    )

        # STRICT STEP 8: Banker's rounding (roundHalfEven) to integer calendar dates
        lo_i = round_half_even(q_lo)
        med_i = round_half_even(q_med)
        hi_i = round_half_even(q_hi)
        lo_i, med_i, hi_i = _safe_sort3(lo_i, med_i, hi_i)  # type: ignore[assignment]
        lo_i, med_i, hi_i = int(lo_i), int(med_i), int(hi_i)
        if current_cycle_day >= 15 and med_i <= current_cycle_day:
            med_i = current_cycle_day + 1
            hi_i = max(hi_i, med_i)

        return ModelStepPrediction(
            q_lo=q_lo,
            q_med=q_med,
            q_hi=q_hi,
            q_lo_raw=q_lo_raw,
            q_med_raw=q_med_raw,
            q_hi_raw=q_hi_raw,
            lower_int=lo_i,
            pred_int=med_i,
            upper_int=hi_i,
            alpha_lo=a_lo,
            alpha_hi=a_hi,
            sigma_post=sigma_post,
            n_eff=snap.n_eff,
            ml_gate_g=g,
            p_missed=snap.p_missed_cycle,
            should_prompt_skip_check=snap.should_prompt_skip_check,
            clip_applied=clip_applied,
            cdf_grid=cdf,
            q15=None,
            q85=None,
            cp_reset_count=adaptive_state.cp_reset_count,
        )


def make_piqb_residual_fn(piqb_path: Any) -> Callable[[np.ndarray, dict[str, float]], Sequence[float]]:
    """Create a residual callable directly from a frozen `PIQB v1` binary artifact."""
    from pathlib import Path

    from periodiq_ml.contracts.piqb_v1 import deserialize_piqb_v1, eval_oblivious_tree_f32

    raw = Path(piqb_path).read_bytes()
    bundle = deserialize_piqb_v1(raw)

    def _predict(x_f32: np.ndarray, _feats: dict[str, float]) -> Sequence[float]:
        out = eval_oblivious_tree_f32(bundle, x_f32)
        return float(out[0]), float(out[1]), float(out[2])

    return _predict


def evaluate_rolling_origin_paired(
    cycles_df: pd.DataFrame,
    models: Mapping[str, PredictorAdapter],
    *,
    overdue_offsets: Sequence[int] = (3, 5, 7),
    skip_true_col: str | None = None,
    support_lo: int = DEFAULT_CRPS_LO,
    support_hi: int = DEFAULT_CRPS_HI,
    check_point_in_time: bool = True,
) -> pd.DataFrame:
    """Walk-forward leak-free evaluation across multiple models on identical probes.

    For each subject-run and each valid target cycle:
    - Replays `AdaptiveEngine` state strictly from `cycles[:t-1]`
    - Runs Day-1 onset prediction (`current_cycle_day = 1`) for EVERY model
    - Computes Overdue probes `t = round_half_even(y_hat_day1_baseline) + delta` for
      `delta in overdue_offsets` using strict at-risk conditioning (`Y_obs > t`).
    """
    if not models:
        raise ValueError("models mapping must be non-empty")

    ref_name = "stat_v1" if "stat_v1" in models else next(iter(models.keys()))
    engine = AdaptiveEngine()
    sorted_df = cycles_df.sort_values(["global_subject_id", "run_id", "cycle_idx_in_run"])

    records: list[dict[str, Any]] = []

    for (sid, run_id), grp in sorted_df.groupby(["global_subject_id", "run_id"], sort=False):
        sid_s = str(sid)
        run_s = str(run_id)
        age_raw = grp["age_at_entry"].iloc[0] if "age_at_entry" in grp.columns else np.nan
        age_entry = float(age_raw) if pd.notna(age_raw) else None
        first_start = _to_date(grp["period_start"].iloc[0])
        if first_start is None:
            continue
        birthday = (
            first_start - dt.timedelta(days=round_half_even(age_entry * 365.2425))
            if age_entry is not None
            else None
        )

        # Build CycleRecord list for strict PIT verification
        cycle_recs: list[CycleRecord] = []
        raw_targets: list[float] = []
        raw_anom: list[bool] = []
        raw_skip_true: list[float] = []
        for row in grp.itertuples(index=False):
            ps = _to_date(row.period_start)
            if ps is None:
                continue
            pe = _to_date(row.period_end) if hasattr(row, "period_end") else None
            cl = float(row.cycle_length) if pd.notna(row.cycle_length) else float("nan")
            pd_v = (
                int(round(float(row.period_days)))
                if (pe is not None and hasattr(row, "period_days") and pd.notna(row.period_days))
                else None
            )
            if pe is not None and pe < ps:
                pe = None
                pd_v = None
            anom = bool(getattr(row, "is_anomalous_raw", False))
            cycle_recs.append(
                CycleRecord(
                    period_start=ps,
                    period_end=pe,
                    cycle_length=cl if math.isfinite(cl) else None,
                    period_days=pd_v,
                    is_anomalous=anom,
                )
            )
            raw_targets.append(cl)
            raw_anom.append(anom)
            if skip_true_col and hasattr(row, skip_true_col):
                sv = getattr(row, skip_true_col)
                raw_skip_true.append(float(sv) if pd.notna(sv) else float("nan"))
            else:
                raw_skip_true.append(float("nan"))

        # Walk forward maintaining causal state
        age0 = compute_causal_age_years(birthday, first_start) if birthday is not None else None
        state = AdaptiveModelState.initial(age0)
        past_legal: list[float] = []
        past_flags: list[tuple[float, bool]] = []

        for t, cur in enumerate(cycle_recs):
            y_true = raw_targets[t]
            if not math.isfinite(y_true) or y_true < MIN_CYCLE_DAYS or y_true > MAX_CYCLE_DAYS:
                # Still ingest invalid? Engine ignores out-of-range
                continue

            ref_date = cur.period_start
            if check_point_in_time:
                ctx = PointInTimeContext(
                    reference_date=ref_date,
                    cycles=tuple(cycle_recs[: t + 1]),
                ).as_of_reference_date()
                assert not ctx.has_future_leakage(), "PIT leakage in rolling_origin!"

            age_now = compute_causal_age_years(birthday, ref_date) if birthday is not None else None
            # Compute causal sd_raw_eb once from shared state
            feats_base = extract_features_v1(past_legal, state, age_years=age_now)
            sd_raw_eb = feats_base["stat.sd_raw_eb"]
            n_hist = len(past_legal)

            # Day-1 probe across all models
            day1_preds: dict[str, ModelStepPrediction] = {}
            for m_name, adapter in models.items():
                pred = adapter.predict_probe(
                    past_legal_cycles=past_legal,
                    past_cycles_with_flags=past_flags,
                    last_period_start=ref_date,
                    age_years=age_now,
                    current_cycle_day=1,
                    adaptive_state=state,
                    support_lo=support_lo,
                    support_hi=support_hi,
                )
                day1_preds[m_name] = pred
                records.append(
                    _pack_record(
                        sid_s, run_s, t, "day1", 1, m_name, pred,
                        y_true, sd_raw_eb, n_hist, raw_skip_true[t],
                        support_lo, support_hi,
                    )
                )

            # Overdue probes (strict at-risk conditioning: Y_obs > t_probe)
            base_anchor = day1_preds[ref_name].pred_int
            for delta in overdue_offsets:
                t_probe = int(base_anchor + delta)
                if t_probe < 15 or y_true <= t_probe:
                    continue
                probe_name = f"overdue_+{delta}d"
                for m_name, adapter in models.items():
                    pred = adapter.predict_probe(
                        past_legal_cycles=past_legal,
                        past_cycles_with_flags=past_flags,
                        last_period_start=ref_date,
                        age_years=age_now,
                        current_cycle_day=t_probe,
                        adaptive_state=state,
                        support_lo=support_lo,
                        support_hi=support_hi,
                    )
                    records.append(
                        _pack_record(
                            sid_s, run_s, t, probe_name, t_probe, m_name, pred,
                            y_true, sd_raw_eb, n_hist, raw_skip_true[t],
                            support_lo, support_hi,
                        )
                    )

            # Advance causal history AFTER scoring cycle t
            is_anom_t = raw_anom[t]
            state = engine.ingest_cycle(
                state,
                y_true,
                is_anomalous=is_anom_t,
                cycle_start_iso=ref_date.isoformat(),
            ).state
            past_flags.append((y_true, is_anom_t))
            if not is_anom_t:
                past_legal.append(y_true)

    return pd.DataFrame(records)


def _pack_record(
    sid: str,
    run_id: str,
    cycle_idx: int,
    probe_kind: str,
    current_day: int,
    model_name: str,
    pred: ModelStepPrediction,
    y_true: float,
    sd_raw_eb: float,
    n_hist: int,
    is_missed_true: float,
    support_lo: int,
    support_hi: int,
) -> dict[str, Any]:
    y_int = int(round(y_true))
    # Extract F(y-1) and F(y) directly from discrete CDF grid for non-randomized PIT
    idx_curr = y_int - support_lo
    idx_prev = idx_curr - 1
    if idx_curr < 0:
        f_prev, f_curr = 0.0, 0.0
    elif idx_curr >= pred.cdf_grid.size:
        f_prev, f_curr = float(pred.cdf_grid[-1]), 1.0
    else:
        f_curr = float(pred.cdf_grid[idx_curr])
        f_prev = float(pred.cdf_grid[idx_prev]) if idx_prev >= 0 else 0.0

    # Exact discrete CRPS (RPS) over [support_lo, support_hi]
    grid = np.arange(support_lo, support_hi + 1, dtype=np.float64)
    ind = (grid >= y_true).astype(np.float64)
    crps = float(np.sum((np.clip(pred.cdf_grid, 0.0, 1.0) - ind) ** 2))

    # Quantile crossing check on raw vs final output
    raw_crossed = (pred.q_med_raw < pred.q_lo_raw - 1e-12) or (pred.q_hi_raw < pred.q_med_raw - 1e-12)
    final_crossed = (pred.q_med < pred.q_lo - 1e-12) or (pred.q_hi < pred.q_med - 1e-12)

    return {
        "global_subject_id": sid,
        "run_id": run_id,
        "cycle_idx_in_run": cycle_idx,
        "probe_kind": probe_kind,
        "current_day": current_day,
        "model_name": model_name,
        "y_true": float(y_true),
        "sd_raw_eb": float(sd_raw_eb) if math.isfinite(sd_raw_eb) else np.nan,
        "n_hist": int(n_hist),
        "q_lo": float(pred.q_lo),
        "q_med": float(pred.q_med),
        "q_hi": float(pred.q_hi),
        "q_lo_raw": float(pred.q_lo_raw),
        "q_med_raw": float(pred.q_med_raw),
        "q_hi_raw": float(pred.q_hi_raw),
        "alpha_lo": float(pred.alpha_lo),
        "alpha_hi": float(pred.alpha_hi),
        "lower_int": int(pred.lower_int),
        "y_pred_int": int(pred.pred_int),
        "upper_int": int(pred.upper_int),
        "sigma_post": float(pred.sigma_post),
        "n_eff": float(pred.n_eff),
        "ml_gate_g": float(pred.ml_gate_g),
        "p_missed": float(pred.p_missed),
        "is_missed_true": is_missed_true,
        "should_prompt_skip_check": bool(pred.should_prompt_skip_check),
        "clip_applied": bool(pred.clip_applied),
        "crps_disc": crps,
        "f_prev": f_prev,
        "f_curr": f_curr,
        "raw_crossed": bool(raw_crossed),
        "final_crossed": bool(final_crossed),
        "cp_reset_count": int(pred.cp_reset_count),
    }
