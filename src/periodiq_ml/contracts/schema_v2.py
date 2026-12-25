# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Strongly typed v2.0.0 / App v4.1.0 multi-signal contracts with strict point-in-time causality.

All 6 approved zero-hardware / phone-only signals are optional with zero-boilerplate defaults:
  - S1: OnboardingPrior (`typical_cycle_days`, `self_regularity`)
  - #1: CycleV2 `disruptor_flags` bitmask
  - #3: WeightLog (timestamped relative `ΔW / W_0`, zero height/BMI)
  - #4: TimezoneObservation (passive local `utc_offset_minutes`, zero GPS/network/perms)
  - #5: CervicalMucusLog (opt-in 3-tier `dry | sticky | eggwhite`)
  - #6: PpgRhrReading (opt-in rear camera + flash morning PPG RHR with SQI >= 0.75 gate)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Mapping

import numpy as np

from .schema import (
    AdaptiveModelState,
    Cycle,
    DailyRecord,
    Profile,
    TimedSignal,
    round_half_even,
)

# --- #1 Disruptor Flags Bitmask ---
DISRUPTOR_NONE: int = 0
DISRUPTOR_ILLNESS: int = 1 << 0
DISRUPTOR_EMERGENCY_CONTRACEPTION: int = 1 << 1
DISRUPTOR_TRAVEL_JETLAG: int = 1 << 2
DISRUPTOR_HIGH_STRESS: int = 1 << 3
DISRUPTOR_MEDICATION: int = 1 << 4
DISRUPTOR_ALL_VALID_MASK: int = (1 << 5) - 1

# --- S1 Self-Reported Regularity ---
REGULARITY_CODES: dict[str, float] = {
    "regular": 0.0,
    "moderate": 1.0,
    "irregular": 2.0,
}

# --- #5 Cervical Mucus 3-Tier Vocabulary ---
MUCUS_TIERS: tuple[str, ...] = ("dry", "sticky", "eggwhite")

# --- #6 PPG SQI & Physiological Bounds ---
PPG_SQI_MIN_ACCEPTED: float = 0.75
PPG_BPM_MIN_ACCEPTED: float = 40.0
PPG_BPM_MAX_ACCEPTED: float = 110.0

# --- Slot 13 Active Modality Bitmask ---
MODALITY_BIT_S1_ONBOARDING: int = 1 << 0
MODALITY_BIT_DISRUPTOR: int = 1 << 1
MODALITY_BIT_WEIGHT_DELTA: int = 1 << 2
MODALITY_BIT_TIMEZONE: int = 1 << 3
MODALITY_BIT_MUCUS: int = 1 << 4
MODALITY_BIT_PPG_RHR: int = 1 << 5

# --- Canonical 14-Dim Feature Slot Order (matches feature_schema_v2.yaml) ---
FEATURE_KEYS_V2: tuple[str, ...] = (
    # Slots 0..6: Exact v1.0.0 core7
    "stat.lag1_dev",
    "stat.sd_raw_eb",
    "stat.cld_med",
    "stat.n_eff",
    "stat.anom_rate",
    "profile.age_years",
    "profile.age_is_missing",
    # Slots 7..13: Optional v2.0 / App v4.1.0 multi-signal extensions
    "profile.self_regularity_code",
    "cycle.recent_disruptor_rate",
    "weight.delta_90d_pct",
    "phone.tz_shift_hours",
    "signal.mucus_peak_cd",
    "signal.ppg_rhr_luteal_delta",
    "signal.active_modality_mask",
)


@dataclass(frozen=True, slots=True)
class OnboardingPrior:
    """S1: Optional 2-second skippable self-report cold-start prior."""

    typical_cycle_days: float | None = None
    self_regularity: str | None = None  # "regular" | "moderate" | "irregular" | None

    def __post_init__(self) -> None:
        if self.typical_cycle_days is not None:
            if not math.isfinite(self.typical_cycle_days) or not (18.0 <= self.typical_cycle_days <= 60.0):
                raise ValueError(
                    f"typical_cycle_days must be in [18, 60] or None, got {self.typical_cycle_days!r}"
                )
        if self.self_regularity is not None and self.self_regularity not in REGULARITY_CODES:
            raise ValueError(
                f"self_regularity must be one of {tuple(REGULARITY_CODES)} or None, got {self.self_regularity!r}"
            )

    @property
    def is_present(self) -> bool:
        return self.typical_cycle_days is not None or self.self_regularity is not None

    @property
    def regularity_code(self) -> float:
        if self.self_regularity is None:
            return math.nan
        return REGULARITY_CODES[self.self_regularity]


@dataclass(frozen=True, slots=True)
class CycleV2:
    """Cycle entity extended with #1 `disruptor_flags` bitmask (default 0 = none)."""

    period_start: date
    period_end: date | None = None
    cycle_length: float | None = None
    period_days: int | None = None
    is_anomalous: bool = False
    disruptor_flags: int = DISRUPTOR_NONE

    def __post_init__(self) -> None:
        if self.disruptor_flags < 0:
            raise ValueError(f"disruptor_flags must be non-negative bitmask, got {self.disruptor_flags}")

    @classmethod
    def from_v1(cls, cycle: Cycle, disruptor_flags: int = DISRUPTOR_NONE) -> CycleV2:
        return cls(
            period_start=cycle.period_start,
            period_end=cycle.period_end,
            cycle_length=cycle.cycle_length,
            period_days=cycle.period_days,
            is_anomalous=cycle.is_anomalous,
            disruptor_flags=disruptor_flags,
        )

    def to_v1(self) -> Cycle:
        return Cycle(
            period_start=self.period_start,
            period_end=self.period_end,
            cycle_length=self.cycle_length,
            period_days=self.period_days,
            is_anomalous=self.is_anomalous,
        )


@dataclass(frozen=True, slots=True)
class WeightLog:
    """#3: Timestamped weight measurement (relative ΔW/W_0 only; NEVER requires height or BMI)."""

    recorded_date: date
    weight_kg: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.weight_kg) or not (25.0 <= self.weight_kg <= 250.0):
            raise ValueError(f"weight_kg must be finite in [25, 250], got {self.weight_kg!r}")


@dataclass(frozen=True, slots=True)
class TimezoneObservation:
    """#4: Passive local timezone UTC offset observation (zero permissions, zero GPS, zero network)."""

    observed_date: date
    utc_offset_minutes: int

    def __post_init__(self) -> None:
        if not (-720 <= self.utc_offset_minutes <= 840):
            raise ValueError(
                f"utc_offset_minutes must be in [-720, 840], got {self.utc_offset_minutes!r}"
            )


@dataclass(frozen=True, slots=True)
class CervicalMucusLog:
    """#5: Default-OFF opt-in 3-tier cervical mucus observation (`dry | sticky | eggwhite`)."""

    recorded_date: date
    tier: str

    def __post_init__(self) -> None:
        if self.tier not in MUCUS_TIERS:
            raise ValueError(f"tier must be one of {MUCUS_TIERS}, got {self.tier!r}")


@dataclass(frozen=True, slots=True)
class PpgRhrReading:
    """#6: Default-OFF opt-in rear camera + flash morning PPG resting heart rate reading."""

    recorded_date: date
    bpm: float
    sqi: float
    accepted: bool | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.sqi) or not (0.0 <= self.sqi <= 1.0):
            raise ValueError(f"sqi must be in [0.0, 1.0], got {self.sqi!r}")
        if not math.isfinite(self.bpm):
            raise ValueError(f"bpm must be finite, got {self.bpm!r}")
        expected_ok = (
            self.sqi >= PPG_SQI_MIN_ACCEPTED
            and PPG_BPM_MIN_ACCEPTED <= self.bpm <= PPG_BPM_MAX_ACCEPTED
        )
        if self.accepted is None:
            object.__setattr__(self, "accepted", expected_ok)
        elif self.accepted and not expected_ok:
            raise ValueError(
                f"Fail-Closed violation: accepted=True with sqi={self.sqi}, bpm={self.bpm}"
            )


@dataclass(frozen=True, slots=True)
class MultiModalPredictionContext:
    """Point-in-time multi-signal prediction context with zero-boilerplate optional defaults.

    Callers may pass only `reference_date` and `cycles`; every optional signal defaults to
    empty/None and cleanly falls back to exact `statistical_adaptive_v2` identity behavior.
    """

    reference_date: date
    cycles: tuple[CycleV2, ...] = ()
    daily_records: tuple[DailyRecord, ...] = ()
    profile: Profile | None = None
    onboarding_prior: OnboardingPrior | None = None
    weight_logs: tuple[WeightLog, ...] = ()
    timezone_observations: tuple[TimezoneObservation, ...] = ()
    mucus_logs: tuple[CervicalMucusLog, ...] = ()
    ppg_readings: tuple[PpgRhrReading, ...] = ()
    adaptive_state: AdaptiveModelState | None = None
    extra_signals: Mapping[str, tuple[TimedSignal, ...]] | None = None

    def _cycle_length_crosses_reference_date(self, cycle: CycleV2) -> bool:
        if cycle.cycle_length is None:
            return False
        end_date = cycle.period_start + timedelta(days=round_half_even(cycle.cycle_length))
        return end_date > self.reference_date

    @property
    def has_future_leakage(self) -> bool:
        """Return True if ANY cycle or optional signal contains data strictly after reference_date."""
        for c in self.cycles:
            if c.period_start > self.reference_date:
                return True
            if c.period_end is not None and c.period_end > self.reference_date:
                return True
            if self._cycle_length_crosses_reference_date(c):
                return True
        if any(r.record_date > self.reference_date for r in self.daily_records):
            return True
        if any(w.recorded_date > self.reference_date for w in self.weight_logs):
            return True
        if any(tz.observed_date > self.reference_date for tz in self.timezone_observations):
            return True
        if any(m.recorded_date > self.reference_date for m in self.mucus_logs):
            return True
        if any(p.recorded_date > self.reference_date for p in self.ppg_readings):
            return True
        if self.extra_signals is not None:
            for sigs in self.extra_signals.values():
                if any(s.signal_date > self.reference_date for s in sigs):
                    return True
        return False

    def as_of_reference_date(self) -> MultiModalPredictionContext:
        """Return a strictly causal copy truncating EVERY cycle & signal to `<= reference_date`."""
        kept_cycles: list[CycleV2] = []
        for c in self.cycles:
            if c.period_start > self.reference_date:
                continue
            clear_end = c.period_end is not None and c.period_end > self.reference_date
            clear_len = self._cycle_length_crosses_reference_date(c)
            if not clear_end and not clear_len:
                kept_cycles.append(c)
            else:
                kept_cycles.append(
                    replace(
                        c,
                        period_end=None if clear_end else c.period_end,
                        period_days=None if clear_end else c.period_days,
                        cycle_length=None if clear_len else c.cycle_length,
                        is_anomalous=False if clear_len else c.is_anomalous,
                    )
                )

        safe_signals: dict[str, tuple[TimedSignal, ...]] | None = None
        if self.extra_signals is not None:
            filtered: dict[str, tuple[TimedSignal, ...]] = {}
            for key, sigs in self.extra_signals.items():
                kept_sigs = tuple(s for s in sigs if s.signal_date <= self.reference_date)
                if kept_sigs:
                    filtered[key] = kept_sigs
            safe_signals = filtered

        return MultiModalPredictionContext(
            reference_date=self.reference_date,
            cycles=tuple(kept_cycles),
            daily_records=tuple(r for r in self.daily_records if r.record_date <= self.reference_date),
            profile=self.profile,
            onboarding_prior=self.onboarding_prior,
            weight_logs=tuple(w for w in self.weight_logs if w.recorded_date <= self.reference_date),
            timezone_observations=tuple(
                tz for tz in self.timezone_observations if tz.observed_date <= self.reference_date
            ),
            mucus_logs=tuple(m for m in self.mucus_logs if m.recorded_date <= self.reference_date),
            ppg_readings=tuple(p for p in self.ppg_readings if p.recorded_date <= self.reference_date),
            adaptive_state=self.adaptive_state,
            extra_signals=safe_signals,
        )


@dataclass(frozen=True, slots=True)
class FeatureVectorV2:
    """Causal 14-dimensional feature vector matching `configs/feature_schema_v2.yaml`."""

    # Slots 0..6 (exact core7)
    lag1_dev: float
    sd_raw_eb: float
    cld_med: float
    n_eff: float
    anom_rate: float
    age_years: float
    age_is_missing: float
    # Slots 7..13 (optional v2.0 signals, zero-boilerplate defaults)
    self_regularity_code: float = math.nan
    recent_disruptor_rate: float = math.nan
    weight_delta_90d_pct: float = math.nan
    tz_shift_hours: float = math.nan
    mucus_peak_cd: float = math.nan
    ppg_rhr_luteal_delta: float = math.nan
    active_modality_mask: float = 0.0

    def to_float32_array(self) -> np.ndarray:
        """Narrow to IEEE-754 binary32 array in exact canonical slot order (0..13)."""
        return np.array(
            [
                self.lag1_dev,
                self.sd_raw_eb,
                self.cld_med,
                self.n_eff,
                self.anom_rate,
                self.age_years,
                self.age_is_missing,
                self.self_regularity_code,
                self.recent_disruptor_rate,
                self.weight_delta_90d_pct,
                self.tz_shift_hours,
                self.mucus_peak_cd,
                self.ppg_rhr_luteal_delta,
                self.active_modality_mask,
            ],
            dtype=np.float32,
        )

    def to_core7_float32_array(self) -> np.ndarray:
        """Slice slots 0..6 for backward-compatible core7 evaluators."""
        return self.to_float32_array()[:7]
