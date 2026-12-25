# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Dual-Regime Multi-Signal Fusion Engine (PeriodIQ ML v2.0 / App v4.1.0).

Architecture:
- **Layer 1 (`AdaptiveV2Enhanced`)**: Exact bit-for-bit identity wrapper around
  frozen `adaptive_v2` whenever all optional signals are `None`/empty. Adds:
  - S1: Static Cold-Start Self-Report Prior (`typical_cycle_days`, `self_regularity`)
  - #1: One-Tap Cycle Disruptor Flags (`disruptor_flags != 0` -> 0.00 d contamination)
  - #3: Height-free 90-day relative weight change (`weight.delta_90d_pct`)
  - #4: Passive local timezone jump (`phone.tz_shift_hours`, zero permissions/GPS)
- **Layer 2 (`IntraCycleSignalFusion`)**: Precision-weighted Bayesian intra-cycle
  updater for opt-in ovulation/luteal signals:
  - #5: 3-tier Cervical Mucus (`dry | sticky | eggwhite`) Peak Day detector
  - #6: Rear-camera PPG morning RHR (`sqi >= 0.75` fail-closed) luteal shift detector
- **14-dim Causal Feature Extractor** matching `feature_schema_v2.yaml` slots `0..13`
  (slots `0..6` bit-for-bit identical to `v1.0.0` `core7`).
- **Dual-Regime Gate** supporting `hard_n6` and `smooth_n4_6`.
"""

from __future__ import annotations

import datetime as dt
import math
import statistics
from dataclasses import dataclass, replace
from typing import Mapping, Optional, Sequence

from periodiq_ml.adaptive_v2.engine import (
    FEATURE_KEYS_V1,
    AdaptiveEngine,
    AdaptiveIngestResult,
    AdaptiveModelState,
    AdaptivePredictionSnapshot,
    OvulationAnchor,
    OvulationConfidenceTier,
    OvulationWindowResult,
    extract_features_v1,
)
from periodiq_ml.adaptive_v2.log_nig_welford import (
    ALPHA_0,
    SIGMA_POST_MAX,
    SIGMA_POST_MIN,
    lookup_age_prior,
)
from periodiq_ml.adaptive_v2.ppg_signal_processor import (
    MAX_ACCEPTED_BPM,
    MIN_ACCEPTED_BPM,
    SQI_ACCEPT_THRESHOLD,
)
from periodiq_ml.adaptive_v2.special_math import hermite_smoothstep

FEATURE_KEYS_V2: tuple[str, ...] = FEATURE_KEYS_V1 + (
    "profile.self_regularity_code",
    "cycle.recent_disruptor_rate",
    "weight.delta_90d_pct",
    "phone.tz_shift_hours",
    "signal.mucus_peak_cd",
    "signal.ppg_rhr_luteal_delta",
    "signal.active_modality_mask",
)

# Modality bitmask flags for slot 13 (`signal.active_modality_mask`)
MODALITY_S1_ONBOARDING: int = 1 << 0
MODALITY_1_DISRUPTOR: int = 1 << 1
MODALITY_3_WEIGHT_DELTA: int = 1 << 2
MODALITY_4_TIMEZONE: int = 1 << 3
MODALITY_5_MUCUS: int = 1 << 4
MODALITY_6_PPG_RHR: int = 1 << 5

_REGULARITY_MAP: dict[str, tuple[float, float, float]] = {
    # label -> (code, prior_sigma_w0, self_report_tau_sd)
    "regular": (0.0, 0.085, 0.085),
    "moderate": (1.0, 0.115, 0.105),
    "irregular": (2.0, 0.175, 0.130),
}

# Standard normal z-scores for our unified quantile grid
_Z_10 = 1.2815515655446004
_Z_12 = 1.1749867920660904
_Z_15 = 1.0364333894937898
_Z_08 = 1.4050715603096329


def _clip(v: float, lo: float, hi: float) -> float:
    return min(max(v, lo), hi)


# ---------------------------------------------------------------------------
# Minimal standalone input specs (duck-typed compatible with contracts/schema_v2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OnboardingPriorInput:
    """S1 static cold-start self-report prior."""

    typical_cycle_days: Optional[float] = None
    self_regularity: Optional[str] = None  # "regular" | "moderate" | "irregular"


@dataclass(frozen=True)
class MucusObservation:
    """One opt-in 3-tier cervical mucus reading (`dry | sticky | eggwhite`)."""

    cycle_day: int
    grade: str


@dataclass(frozen=True)
class PpgRhrObservation:
    """One opt-in morning rear-camera PPG resting heart rate reading."""

    cycle_day: int
    bpm: float
    sqi: float


@dataclass(frozen=True)
class MucusPeakResult:
    """Output of #5 CervicalMucusDetector."""

    peak_cd: Optional[int]
    confirmed: bool
    is_ambiguous: bool
    n_obs: int
    confidence_weight: float


@dataclass(frozen=True)
class PpgRhrShiftResult:
    """Output of #6 PpgRhrDetector."""

    shift_detected: bool
    shift_start_cd: Optional[int]
    luteal_delta_bpm: float  # math.nan when unavailable
    baseline_bpm: float      # math.nan when unavailable
    n_baseline_accepted: int
    n_total_accepted: int


@dataclass(frozen=True)
class MultiModalPredictionResult:
    """Full Layer 1 + Layer 2 prediction snapshot with dual-regime metadata."""

    snapshot: AdaptivePredictionSnapshot
    regime: str                    # "layer1_only" | "layer1_plus_layer2" | "mature_ml_eligible"
    dual_regime_gate: float        # 0.0 for cold-start/early, 1.0 for mature
    layer1_q50: float
    layer1_sigma: float
    weight_delta_90d_pct: float    # math.nan if unavailable
    tz_shift_hours: float          # math.nan if unavailable
    suggest_disruptor_prompt: bool
    suppress_skip_prompt: bool
    mucus_peak: Optional[MucusPeakResult]
    ppg_shift: Optional[PpgRhrShiftResult]
    active_modality_mask: int
    fused_anchor_sources: tuple[str, ...]


# ---------------------------------------------------------------------------
# Causal helpers for #3 (weight delta) and #4 (timezone shift)
# ---------------------------------------------------------------------------


def compute_weight_delta_90d_pct(
    weight_logs: Optional[Sequence[tuple[dt.date, float]]],
    reference_date: dt.date,
    *,
    window_days: int = 90,
    min_span_days: int = 7,
) -> float:
    """Causal 90-day relative weight change `ΔW / W0` (NEVER raw static weight!).

    Returns `math.nan` if fewer than 2 valid positive readings or span < `min_span_days`.
    """
    if not weight_logs:
        return math.nan
    lo_date = reference_date - dt.timedelta(days=window_days)
    valid = [
        (d, float(w))
        for d, w in weight_logs
        if lo_date <= d <= reference_date and math.isfinite(w) and 20.0 <= float(w) <= 300.0
    ]
    if len(valid) < 2:
        return math.nan
    valid.sort(key=lambda item: item[0])
    d0, w0 = valid[0]
    d1, w1 = valid[-1]
    if (d1 - d0).days < min_span_days or w0 <= 0.0:
        return math.nan
    return _clip((w1 - w0) / w0, -0.30, 0.30)


def compute_tz_shift_hours(
    tz_observations: Optional[Sequence[tuple[dt.date, float]]],
    cycle_start: dt.date,
    reference_date: dt.date,
) -> float:
    """Causal maximum absolute timezone offset jump (hours) within current cycle."""
    if not tz_observations:
        return math.nan
    causal = [
        (d, float(off))
        for d, off in tz_observations
        if d <= reference_date and math.isfinite(off) and -14.0 <= float(off) <= 14.0
    ]
    if not causal:
        return math.nan
    causal.sort(key=lambda item: item[0])
    pre = [off for d, off in causal if d <= cycle_start]
    in_cycle = [off for d, off in causal if cycle_start <= d <= reference_date]
    if not in_cycle:
        return math.nan
    baseline = pre[-1] if pre else in_cycle[0]
    max_jump = max(abs(off - baseline) for off in in_cycle)
    return _clip(max_jump, 0.0, 14.0)


def dual_regime_gate(
    n_valid: int,
    n_eff: float,
    *,
    mode: str = "hard_n6",
) -> float:
    """Dual-regime gate separating Layer 1+2 (`n < 6`) from mature ML (`n >= 6`)."""
    if mode == "hard_n6":
        return 1.0 if n_valid >= 6 else 0.0
    if mode == "smooth_n4_6":
        return hermite_smoothstep(n_eff, low=4.0, high=6.0)
    raise ValueError(f"Unknown dual_regime gate mode: {mode}")


# ---------------------------------------------------------------------------
# Layer 1: AdaptiveV2Enhanced (exact identity to AdaptiveEngine when signals None)
# ---------------------------------------------------------------------------


def build_initial_state_with_s1(
    age: Optional[float] = None,
    onboarding: Optional[OnboardingPriorInput] = None,
    *,
    interpolate_prior: bool = True,
) -> AdaptiveModelState:
    """Creates initial `AdaptiveModelState`, blending optional S1 prior if provided.

    Returns exact bit-for-bit `AdaptiveModelState.initial(age)` when `onboarding`
    is `None` or empty.
    """
    base = AdaptiveModelState.initial(age, interpolate_prior=interpolate_prior)
    if onboarding is None:
        return base
    has_typ = onboarding.typical_cycle_days is not None and math.isfinite(onboarding.typical_cycle_days)
    reg_key = onboarding.self_regularity.strip().lower() if isinstance(onboarding.self_regularity, str) else None
    has_reg = reg_key in _REGULARITY_MAP
    if not has_typ and not has_reg:
        return base

    prior = lookup_age_prior(age, interpolate=interpolate_prior)
    sigma_w0_eff = prior.sigma_w0
    if has_reg and reg_key is not None:
        _, reg_sw0, _ = _REGULARITY_MAP[reg_key]
        sigma_w0_eff = 0.55 * prior.sigma_w0 + 0.45 * reg_sw0

    beta0_eff = (ALPHA_0 - 1.0) * (sigma_w0_eff * sigma_w0_eff)
    if has_typ and onboarding.typical_cycle_days is not None:
        typ = _clip(float(onboarding.typical_cycle_days), 18.0, 60.0)
        mu_self = math.log(typ)
        # Self-report uncertainty ~1.0 pseudo-cycle (naturally decays as W1 grows)
        k_self = 1.0
        kappa0_eff = prior.kappa0 + k_self
        mu0_eff = (prior.kappa0 * prior.mu0 + k_self * mu_self) / kappa0_eff
    else:
        kappa0_eff = prior.kappa0
        mu0_eff = prior.mu0

    return replace(
        base,
        mu0=mu0_eff,
        kappa0=kappa0_eff,
        beta0=beta0_eff,
        x_bar=mu0_eff,
        cp_xbar=mu0_eff,
    )


# ---------------------------------------------------------------------------
# Layer 2: Detectors for #5 (Cervical Mucus) and #6 (Rear-Camera PPG RHR)
# ---------------------------------------------------------------------------


def _normalize_mucus_grade(grade: str) -> Optional[str]:
    g = grade.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if g in ("dry", "none"):
        return "dry"
    if g in ("sticky", "creamy", "tacky", "lotion"):
        return "sticky"
    if g in ("eggwhite", "ew", "stretchy", "clear", "fertile", "peak"):
        return "eggwhite"
    return None


class CervicalMucusDetector:
    """Strict Peak Day detector for opt-in 3-tier cervical mucus (`#5`)."""

    @staticmethod
    def detect(
        observations: Optional[Sequence[MucusObservation]],
        current_cycle_day: int,
        *,
        min_cd: int = 7,
        max_cd: int = 45,
        max_gap_days: int = 2,
    ) -> MucusPeakResult:
        if not observations:
            return MucusPeakResult(peak_cd=None, confirmed=False, is_ambiguous=False, n_obs=0, confidence_weight=0.0)

        # Strict causal filter <= current_cycle_day and within [min_cd, max_cd]
        by_day: dict[int, str] = {}
        for obs in observations:
            if obs.cycle_day <= current_cycle_day and min_cd <= obs.cycle_day <= max_cd:
                norm = _normalize_mucus_grade(obs.grade)
                if norm is not None:
                    by_day[int(obs.cycle_day)] = norm

        if len(by_day) < 2:
            return MucusPeakResult(peak_cd=None, confirmed=False, is_ambiguous=False, n_obs=len(by_day), confidence_weight=0.0)

        days = sorted(by_day.keys())
        # Identify contiguous eggwhite clusters (allow up to 1 missing day within cluster)
        clusters: list[tuple[int, int, bool]] = []  # (start_cd, end_cd, confirmed_dry_after)
        i = 0
        while i < len(days):
            d = days[i]
            if by_day[d] != "eggwhite":
                i += 1
                continue
            start_cd = d
            end_cd = d
            j = i + 1
            while j < len(days) and by_day[days[j]] == "eggwhite" and (days[j] - end_cd) <= max_gap_days:
                end_cd = days[j]
                j += 1
            confirmed_after = False
            if j < len(days):
                next_d = days[j]
                if by_day[next_d] in ("dry", "sticky") and (next_d - end_cd) <= max_gap_days:
                    confirmed_after = True
            clusters.append((start_cd, end_cd, confirmed_after))
            i = j

        confirmed_clusters = [c for c in clusters if c[2]]
        if not confirmed_clusters:
            return MucusPeakResult(peak_cd=None, confirmed=False, is_ambiguous=False, n_obs=len(by_day), confidence_weight=0.0)

        # Multi-peak ambiguity check (e.g., PCOS / untrained noise): distinct peaks >= 4d apart
        if len(confirmed_clusters) >= 2:
            distinct = [confirmed_clusters[0]]
            for c in confirmed_clusters[1:]:
                if c[0] - distinct[-1][1] >= 4:
                    distinct.append(c)
            if len(distinct) >= 2:
                return MucusPeakResult(
                    peak_cd=None,
                    confirmed=False,
                    is_ambiguous=True,
                    n_obs=len(by_day),
                    confidence_weight=0.0,
                )

        # Single confirmed peak cluster
        peak_cd = confirmed_clusters[0][1]
        return MucusPeakResult(
            peak_cd=peak_cd,
            confirmed=True,
            is_ambiguous=False,
            n_obs=len(by_day),
            confidence_weight=1.0,
        )


class PpgRhrDetector:
    """Fail-closed follicular-baseline & sustained luteal RHR shift detector (`#6`)."""

    @staticmethod
    def detect(
        observations: Optional[Sequence[PpgRhrObservation]],
        current_cycle_day: int,
        *,
        sqi_threshold: float = SQI_ACCEPT_THRESHOLD,
        min_baseline_obs: int = 5,
        baseline_cd_max: int = 12,
        min_shift_cd: int = 10,
        min_shift_bpm: float = 1.8,
        min_consec_days: int = 3,
        max_consec_gap: int = 2,
    ) -> PpgRhrShiftResult:
        if not observations:
            return PpgRhrShiftResult(
                shift_detected=False,
                shift_start_cd=None,
                luteal_delta_bpm=math.nan,
                baseline_bpm=math.nan,
                n_baseline_accepted=0,
                n_total_accepted=0,
            )

        # Strict causal + SQI Fail-Closed gate
        accepted_by_day: dict[int, float] = {}
        for obs in observations:
            if (
                obs.cycle_day <= current_cycle_day
                and obs.cycle_day >= 1
                and math.isfinite(obs.sqi)
                and obs.sqi >= sqi_threshold
                and math.isfinite(obs.bpm)
                and MIN_ACCEPTED_BPM <= obs.bpm <= MAX_ACCEPTED_BPM
            ):
                accepted_by_day[int(obs.cycle_day)] = float(obs.bpm)

        n_total = len(accepted_by_day)
        baseline_vals = [bpm for cd, bpm in accepted_by_day.items() if cd <= baseline_cd_max]
        n_base = len(baseline_vals)
        if n_base < min_baseline_obs:
            return PpgRhrShiftResult(
                shift_detected=False,
                shift_start_cd=None,
                luteal_delta_bpm=math.nan,
                baseline_bpm=math.nan,
                n_baseline_accepted=n_base,
                n_total_accepted=n_total,
            )

        baseline_bpm = float(statistics.median(baseline_vals))

        # Scan post-CD10 for >= 3 consecutive elevated readings (>= +1.8 bpm above baseline)
        luteal_days = sorted(cd for cd in accepted_by_day if cd >= min_shift_cd)
        run: list[tuple[int, float]] = []
        for cd in luteal_days:
            bpm = accepted_by_day[cd]
            if bpm - baseline_bpm >= min_shift_bpm:
                if not run or (cd - run[-1][0]) <= max_consec_gap:
                    run.append((cd, bpm))
                else:
                    run = [(cd, bpm)]
                if len(run) >= min_consec_days:
                    shift_start_cd = run[0][0]
                    elevated_bpms = [b for d, b in accepted_by_day.items() if d >= shift_start_cd]
                    delta = float(statistics.median(elevated_bpms) - baseline_bpm)
                    return PpgRhrShiftResult(
                        shift_detected=True,
                        shift_start_cd=shift_start_cd,
                        luteal_delta_bpm=_clip(delta, -5.0, 12.0),
                        baseline_bpm=baseline_bpm,
                        n_baseline_accepted=n_base,
                        n_total_accepted=n_total,
                    )
            else:
                run = []

        # Report latest luteal delta diagnostically if we have post-CD12 readings
        post_vals = [bpm for cd, bpm in accepted_by_day.items() if cd >= 13]
        delta_diag = _clip(float(statistics.median(post_vals) - baseline_bpm), -5.0, 12.0) if post_vals else math.nan
        return PpgRhrShiftResult(
            shift_detected=False,
            shift_start_cd=None,
            luteal_delta_bpm=delta_diag,
            baseline_bpm=baseline_bpm,
            n_baseline_accepted=n_base,
            n_total_accepted=n_total,
        )


# ---------------------------------------------------------------------------
# Unified Dual-Regime Predictor (dead-simple single entry point!)
# ---------------------------------------------------------------------------


class DualRegimePredictor:
    """Zero-boilerplate single entry point for PeriodIQ v4.1.0 multi-signal prediction.

    - All optional signals omitted -> exact bit-for-bit parity with `AdaptiveEngine`.
    - `n_valid < 6`: Layer 1 + Layer 2 closed-form Bayesian fusion.
    - `n_valid >= 6`: eligible for Mature Multi-Modal Residual ML (`dual_regime_gate == 1.0`).
    """

    engine_id: str = "dual_regime_v2"

    def __init__(self, base_engine: Optional[AdaptiveEngine] = None) -> None:
        self._engine = base_engine if base_engine is not None else AdaptiveEngine()

    def initial_state(
        self,
        age: Optional[float] = None,
        onboarding: Optional[OnboardingPriorInput] = None,
        *,
        interpolate_prior: bool = True,
    ) -> AdaptiveModelState:
        return build_initial_state_with_s1(age, onboarding, interpolate_prior=interpolate_prior)

    def ingest_cycle(
        self,
        state: AdaptiveModelState,
        y_days: float,
        *,
        is_anomalous: bool = False,
        disruptor_flags: int = 0,
        cycle_start_iso: Optional[str] = None,
        observed_luteal_days: Optional[float] = None,
        anchor_weight: float = 0.0,
    ) -> AdaptiveIngestResult:
        """Ingests one completed cycle; `#1 disruptor_flags != 0` gives exact 0.00 d drift."""
        return self._engine.ingest_cycle(
            state,
            y_days,
            is_anomalous=(is_anomalous or disruptor_flags != 0),
            cycle_start_iso=cycle_start_iso,
            observed_luteal_days=observed_luteal_days,
            anchor_weight=anchor_weight,
        )

    def replay_cycles(
        self,
        cycles: Sequence[float | tuple[float, bool, int]],
        *,
        age: Optional[float] = None,
        onboarding: Optional[OnboardingPriorInput] = None,
        interpolate_prior: bool = True,
    ) -> AdaptiveModelState:
        state = self.initial_state(age, onboarding, interpolate_prior=interpolate_prior)
        for item in cycles:
            if isinstance(item, tuple):
                y_days, is_anom, d_flags = item
            else:
                y_days, is_anom, d_flags = float(item), False, 0
            state = self.ingest_cycle(
                state,
                y_days,
                is_anomalous=is_anom,
                disruptor_flags=d_flags,
            ).state
        return state

    def predict(
        self,
        state: AdaptiveModelState,
        *,
        current_cycle_day: int = 1,
        expected_bleed_days: int = 5,
        current_disruptor_flags: int = 0,
        weight_delta_90d_pct: Optional[float] = None,
        tz_shift_hours: Optional[float] = None,
        mucus_observations: Optional[Sequence[MucusObservation]] = None,
        ppg_observations: Optional[Sequence[PpgRhrObservation]] = None,
        has_onboarding: bool = False,
        user_pinned_single_cycle: bool = False,
        has_active_mid_cycle_log: bool = False,
        regime_gate_mode: str = "hard_n6",
        mucus_sigma_days: float = 1.6,
        ppg_sigma_days: float = 2.8,
        extra_anchor: Optional[OvulationAnchor] = None,
    ) -> MultiModalPredictionResult:
        """Runs Layer 1 + optional Layer 2 prediction with exact identity fallback."""
        base_snap = self._engine.predict_as_of_day(
            state,
            current_cycle_day=current_cycle_day,
            expected_bleed_days=expected_bleed_days,
            user_pinned_single_cycle=user_pinned_single_cycle,
            has_active_mid_cycle_log=has_active_mid_cycle_log,
            anchor=extra_anchor,
        )

        # Normalize optional scalar signals
        w_delta = (
            float(weight_delta_90d_pct)
            if (weight_delta_90d_pct is not None and math.isfinite(weight_delta_90d_pct))
            else math.nan
        )
        tz_jump = (
            float(tz_shift_hours)
            if (tz_shift_hours is not None and math.isfinite(tz_shift_hours))
            else math.nan
        )

        # Detect optional Layer 2 signals (strictly causal <= current_cycle_day)
        mucus_res = (
            CervicalMucusDetector.detect(mucus_observations, current_cycle_day)
            if mucus_observations
            else None
        )
        ppg_res = (
            PpgRhrDetector.detect(ppg_observations, current_cycle_day)
            if ppg_observations
            else None
        )

        # Build active modality bitmask
        mask = 0
        if has_onboarding:
            mask |= MODALITY_S1_ONBOARDING
        if current_disruptor_flags != 0:
            mask |= MODALITY_1_DISRUPTOR
        if math.isfinite(w_delta):
            mask |= MODALITY_3_WEIGHT_DELTA
        if math.isfinite(tz_jump) and tz_jump > 0.0:
            mask |= MODALITY_4_TIMEZONE
        if mucus_res is not None and mucus_res.confirmed:
            mask |= MODALITY_5_MUCUS
        if ppg_res is not None and ppg_res.n_total_accepted > 0:
            mask |= MODALITY_6_PPG_RHR

        gate = dual_regime_gate(state.valid_count, state.n_eff, mode=regime_gate_mode)
        suggest_disruptor = math.isfinite(tz_jump) and tz_jump >= 4.0
        suppress_skip = current_disruptor_flags != 0

        # Check exact identity fast-path (ZERO modification to AdaptiveEngine output!)
        layer1_shift_active = (math.isfinite(w_delta) and abs(w_delta) >= 0.05) or (
            math.isfinite(tz_jump) and tz_jump >= 4.0
        )
        layer2_active = (
            (mucus_res is not None and mucus_res.confirmed)
            or (ppg_res is not None and ppg_res.shift_detected)
        )
        if not layer1_shift_active and not layer2_active and not suppress_skip:
            return MultiModalPredictionResult(
                snapshot=base_snap,
                regime="mature_ml_eligible" if gate >= 1.0 else "layer1_only",
                dual_regime_gate=gate,
                layer1_q50=base_snap.q50,
                layer1_sigma=base_snap.sigma_post,
                weight_delta_90d_pct=w_delta,
                tz_shift_hours=tz_jump,
                suggest_disruptor_prompt=suggest_disruptor,
                suppress_skip_prompt=suppress_skip,
                mucus_peak=mucus_res,
                ppg_shift=ppg_res,
                active_modality_mask=mask,
                fused_anchor_sources=(),
            )

        # Layer 1 metabolic (#3) & timezone (#4) gentle uncertainty adjustments
        mu_l1 = base_snap.q50
        sigma_l1 = base_snap.sigma_post
        scale_mult = 1.0
        if math.isfinite(w_delta) and abs(w_delta) >= 0.05:
            scale_mult *= 1.0 + min(0.25, 1.5 * (abs(w_delta) - 0.05))
        if math.isfinite(tz_jump) and tz_jump >= 4.0:
            mu_l1 += min(2.5, 0.25 * (tz_jump - 3.0))
            scale_mult *= 1.0 + min(0.20, 0.025 * (tz_jump - 3.0))
        sigma_l1_eff = _clip(sigma_l1 * scale_mult, SIGMA_POST_MIN, SIGMA_POST_MAX)

        # Rebuild Layer 1 adjusted quantiles symmetrically around shifted median/scale
        d_q50 = mu_l1 - base_snap.q50
        q10 = mu_l1 - scale_mult * (base_snap.q50 - base_snap.q10)
        q12 = mu_l1 - scale_mult * (base_snap.q50 - base_snap.q12)
        q15 = mu_l1 - scale_mult * (base_snap.q50 - base_snap.q15)
        q50 = mu_l1
        q85 = mu_l1 + scale_mult * (base_snap.q85 - base_snap.q50)
        q90 = mu_l1 + scale_mult * (base_snap.q90 - base_snap.q50)
        q92 = mu_l1 + scale_mult * (base_snap.q92 - base_snap.q50)

        # Layer 2 precision-weighted Bayesian fusion (#5 mucus, #6 PPG RHR)
        anchor_sources: list[str] = []
        ov_result = base_snap.ovulation_window
        is_anchored = base_snap.is_anchored
        anchor_tag = base_snap.anchor_source
        final_sigma = sigma_l1_eff

        if layer2_active:
            prec_total = 1.0 / max(sigma_l1_eff * sigma_l1_eff, 1.0)
            num_total = prec_total * mu_l1
            luteal_mu = state.luteal_mu
            luteal_sd = state.luteal_expected_sd
            # Conservative safety reliability factor: higher for irregular/PCOS, gentler for super-regular
            rel_t = _clip((sigma_l1_eff - 2.5) / 2.5, 0.0, 1.0)

            if mucus_res is not None and mucus_res.confirmed and mucus_res.peak_cd is not None:
                mu_m = float(mucus_res.peak_cd) + luteal_mu
                sd_m = math.sqrt(luteal_sd * luteal_sd + mucus_sigma_days * mucus_sigma_days)
                w_rel_m = 0.45 + 0.35 * rel_t  # [0.45 regular .. 0.80 irregular]
                prec_m = w_rel_m / max(sd_m * sd_m, 1.0)
                prec_total += prec_m
                num_total += prec_m * mu_m
                anchor_sources.append("cervical_mucus")

            if ppg_res is not None and ppg_res.shift_detected and ppg_res.shift_start_cd is not None:
                mu_p = (float(ppg_res.shift_start_cd) - 1.5) + luteal_mu
                sd_p = math.sqrt(luteal_sd * luteal_sd + ppg_sigma_days * ppg_sigma_days)
                w_rel_p = 0.25 + 0.30 * rel_t  # lower precision than mucus due to phone-PPG noise
                prec_p = w_rel_p / max(sd_p * sd_p, 1.0)
                prec_total += prec_p
                num_total += prec_p * mu_p
                anchor_sources.append("ppg_rhr")

            mu_fused = num_total / prec_total
            sd_fused = _clip(math.sqrt(1.0 / prec_total), 1.2, SIGMA_POST_MAX)
            # Enforce forward causality relative to current_cycle_day when overdue
            min_day = float(current_cycle_day) + 0.5 if current_cycle_day >= 15 else 7.0
            q50 = max(min_day, mu_fused)
            q10 = max(min_day if current_cycle_day >= 15 else 7.0, q50 - _Z_10 * sd_fused)
            q12 = max(min_day if current_cycle_day >= 15 else 7.0, q50 - _Z_12 * sd_fused)
            q15 = max(min_day if current_cycle_day >= 15 else 7.0, q50 - _Z_15 * sd_fused)
            q85 = q50 + _Z_15 * sd_fused
            q90 = q50 + _Z_10 * sd_fused
            q92 = q50 + _Z_08 * sd_fused
            final_sigma = sd_fused
            is_anchored = True
            anchor_tag = "+".join(anchor_sources)

            # Update ovulation window from fused anchor
            if mucus_res is not None and mucus_res.confirmed and mucus_res.peak_cd is not None:
                ov_cd = float(mucus_res.peak_cd)
                ov_sd = mucus_sigma_days
            else:
                assert ppg_res is not None and ppg_res.shift_start_cd is not None
                ov_cd = float(ppg_res.shift_start_cd) - 1.5
                ov_sd = ppg_sigma_days
            ov_result = OvulationWindowResult(
                tier=OvulationConfidenceTier.ANCHORED,
                ovulation_day_offset=ov_cd,
                window_start_offset=max(1.0, ov_cd - 2.0),
                window_end_offset=ov_cd + 1.0,
                sigma_o=ov_sd,
                confidence=0.80 if "cervical_mucus" in anchor_sources else 0.65,
                wide_80_lo=q50 - _Z_10 * sd_fused,
                wide_80_hi=q50 + _Z_10 * sd_fused,
            )

        _ = d_q50
        snap = replace(
            base_snap,
            q10=q10,
            q12=q12,
            q15=q15,
            q50=q50,
            q85=q85,
            q90=q90,
            q92=q92,
            sigma_post=final_sigma,
            should_prompt_skip_check=(False if suppress_skip else base_snap.should_prompt_skip_check),
            ovulation_window=ov_result,
            is_anchored=is_anchored,
            anchor_source=anchor_tag,
        )
        regime = (
            "mature_ml_eligible"
            if gate >= 1.0
            else ("layer1_plus_layer2" if layer2_active else "layer1_only")
        )
        return MultiModalPredictionResult(
            snapshot=snap,
            regime=regime,
            dual_regime_gate=gate,
            layer1_q50=mu_l1,
            layer1_sigma=sigma_l1_eff,
            weight_delta_90d_pct=w_delta,
            tz_shift_hours=tz_jump,
            suggest_disruptor_prompt=suggest_disruptor,
            suppress_skip_prompt=suppress_skip,
            mucus_peak=mucus_res,
            ppg_shift=ppg_res,
            active_modality_mask=mask,
            fused_anchor_sources=tuple(anchor_sources),
        )


# ---------------------------------------------------------------------------
# 14-dim Causal Feature Extractor (`feature_schema_v2.yaml` slots 0..13)
# ---------------------------------------------------------------------------


def extract_features_v2(
    past_legal_cycles: Sequence[float],
    state: AdaptiveModelState,
    age_years: Optional[float] = None,
    *,
    onboarding: Optional[OnboardingPriorInput] = None,
    past_disruptor_flags: Optional[Sequence[int]] = None,
    weight_delta_90d_pct: Optional[float] = None,
    tz_shift_hours: Optional[float] = None,
    mucus_peak_cd: Optional[float] = None,
    ppg_rhr_luteal_delta: Optional[float] = None,
) -> dict[str, float]:
    """14-dim causal feature contract matching `feature_schema_v2.yaml`.

    Slots `0..6` are guaranteed bit-for-bit identical to `extract_features_v1`.
    Slots `7..13` are strictly causal and use `math.nan` for missing numeric signals.
    """
    feats = extract_features_v1(past_legal_cycles, state, age_years=age_years)

    # Slot 7: profile.self_regularity_code
    reg_code = math.nan
    has_onboarding = False
    if onboarding is not None:
        if onboarding.typical_cycle_days is not None and math.isfinite(onboarding.typical_cycle_days):
            has_onboarding = True
        if isinstance(onboarding.self_regularity, str):
            key = onboarding.self_regularity.strip().lower()
            if key in _REGULARITY_MAP:
                reg_code = _REGULARITY_MAP[key][0]
                has_onboarding = True

    # Slot 8: cycle.recent_disruptor_rate (fraction of last 6 completed cycles with flag != 0)
    if past_disruptor_flags is not None and len(past_disruptor_flags) > 0:
        recent = past_disruptor_flags[-6:]
        disruptor_rate = _clip(sum(1 for f in recent if f != 0) / len(recent), 0.0, 1.0)
        has_disruptor = any(f != 0 for f in recent)
    elif len(past_legal_cycles) > 0:
        disruptor_rate = 0.0
        has_disruptor = False
    else:
        disruptor_rate = math.nan
        has_disruptor = False

    # Slot 9: weight.delta_90d_pct
    if weight_delta_90d_pct is not None and math.isfinite(weight_delta_90d_pct):
        w_pct = _clip(float(weight_delta_90d_pct), -0.30, 0.30)
    else:
        w_pct = math.nan

    # Slot 10: phone.tz_shift_hours
    if tz_shift_hours is not None and math.isfinite(tz_shift_hours):
        tz_val = _clip(float(tz_shift_hours), 0.0, 14.0)
    else:
        tz_val = math.nan

    # Slot 11: signal.mucus_peak_cd
    if mucus_peak_cd is not None and math.isfinite(mucus_peak_cd):
        muc_val = _clip(float(mucus_peak_cd), 7.0, 45.0)
    else:
        muc_val = math.nan

    # Slot 12: signal.ppg_rhr_luteal_delta
    if ppg_rhr_luteal_delta is not None and math.isfinite(ppg_rhr_luteal_delta):
        ppg_val = _clip(float(ppg_rhr_luteal_delta), -5.0, 12.0)
    else:
        ppg_val = math.nan

    # Slot 13: signal.active_modality_mask
    mask = 0
    if has_onboarding:
        mask |= MODALITY_S1_ONBOARDING
    if has_disruptor:
        mask |= MODALITY_1_DISRUPTOR
    if math.isfinite(w_pct):
        mask |= MODALITY_3_WEIGHT_DELTA
    if math.isfinite(tz_val) and tz_val > 0.0:
        mask |= MODALITY_4_TIMEZONE
    if math.isfinite(muc_val):
        mask |= MODALITY_5_MUCUS
    if math.isfinite(ppg_val):
        mask |= MODALITY_6_PPG_RHR

    feats["profile.self_regularity_code"] = reg_code
    feats["cycle.recent_disruptor_rate"] = disruptor_rate
    feats["weight.delta_90d_pct"] = w_pct
    feats["phone.tz_shift_hours"] = tz_val
    feats["signal.mucus_peak_cd"] = muc_val
    feats["signal.ppg_rhr_luteal_delta"] = ppg_val
    feats["signal.active_modality_mask"] = float(mask)
    return feats
