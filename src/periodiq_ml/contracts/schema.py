# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Domain data contracts matching PeriodIQ v4.0.0 + AdaptiveModelState (schema_version=2)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import Any, Mapping

import numpy as np


def round_half_even(value: float) -> int:
    """IEEE-754 round-to-nearest-even (banker's rounding), matching Dart PyMath.roundHalfEven."""
    if not math.isfinite(value):
        raise ValueError(f"round_half_even requires finite float, got {value!r}")
    return int(round(value))


@dataclass(frozen=True, slots=True)
class Cycle:
    """Single menstrual cycle record matching PeriodIQ v4.0.0 Cycle entity."""

    period_start: date
    period_end: date | None = None
    cycle_length: float | None = None
    period_days: int | None = None
    is_anomalous: bool = False


@dataclass(frozen=True, slots=True)
class DailyRecord:
    """Daily log entry matching PeriodIQ v4.0.0 DailyRecord (DailyPutGate constrained)."""

    record_date: date
    pain_present: bool | None = None
    pain_level: int | None = None
    flow_level: int | None = None
    mood_level: int | None = None
    mood_tags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Profile:
    """User vault profile matching PeriodIQ v4.0.0 VaultProfile (+ v4.1 optional lifecycle)."""

    birthday: date | None = None
    weight_kg: float | None = None  # Never used as a tree feature (no height/BMI)
    lifecycle_state: str | None = None
    lifecycle_updated_at: date | None = None

    def age_years_as_of(self, reference_date: date) -> float | None:
        """Compute point-in-time age in years strictly from (reference_date - birthday)."""
        if self.birthday is None:
            return None
        delta_days = (reference_date - self.birthday).days
        if delta_days < 0:
            return None
        return delta_days / 365.2425


@dataclass(frozen=True, slots=True)
class TimedSignal:
    """Extensible dated signal matching PeriodIQ TimedSignal."""

    signal_date: date
    value: float | str | bool


@dataclass(frozen=True, slots=True)
class AdaptiveModelState:
    """Persisted state for `statistical_adaptive_v2` (schema_version=2).

    Named `AdaptiveModelState` per Blueprint Conflict Resolution #2 to avoid
    colliding with PeriodIQ v4.0.0's frozen `StatisticalModelState` (v1).
    Contains 28 scalar fields + a ring buffer of at most 12 recent log-cycles (< 1 KB JSON).
    """

    schema_version: int = 2
    # Log-NIG prior & discounted Welford sufficient statistics (11 scalars)
    mu_0: float = 3.36729583
    kappa_0: float = 0.503642
    alpha_0: float = 2.5
    beta_0: float = 0.018150
    w1: float = 0.0
    w2: float = 0.0
    x_bar: float = 3.36729583
    m2: float = 0.0
    mu_n: float = 3.36729583
    kappa_n: float = 0.503642
    alpha_n: float = 2.5
    beta_n: float = 0.018150
    # SkipTrack Beta conjugate posterior (2 scalars)
    skip_alpha: float = 2.0
    skip_beta: float = 20.0
    # Hawkins self-starting dual-channel CUSUM state (9 scalars)
    cp_state: str = "calm"  # "calm" | "watch" | "softReset" | "cooldown"
    cp_cooldown: int = 0
    cp_n: int = 0
    cp_mean: float = 3.36729583
    cp_m2: float = 0.0
    cp_s_pos: float = 0.0
    cp_s_neg: float = 0.0
    cp_s_var: float = 0.0
    last_p1: float = 1.0
    # Causal history counters & luteal hook (5 scalars)
    n_valid_cycles: int = 0
    n_anomalous_cycles: int = 0
    last_cycle_length: float | None = None
    luteal_mean: float = 14.0
    luteal_n: int = 0
    # Ring buffer of at most 12 recent valid log-cycle lengths
    recent_log_cycles: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.schema_version != 2:
            raise ValueError(f"AdaptiveModelState requires schema_version=2, got {self.schema_version}")
        if len(self.recent_log_cycles) > 12:
            raise ValueError(f"recent_log_cycles length {len(self.recent_log_cycles)} exceeds max 12")
        if self.cp_state not in ("calm", "watch", "softReset", "cooldown"):
            raise ValueError(f"Invalid cp_state: {self.cp_state!r}")

    @property
    def n_eff(self) -> float:
        """Kish effective sample size W1^2 / W2."""
        if self.w2 <= 0.0 or self.w1 <= 0.0:
            return 0.0
        return (self.w1 * self.w1) / self.w2

    def to_json(self) -> str:
        """Compact JSON serialization (< 1 KB target)."""
        payload: dict[str, Any] = {
            "v": self.schema_version,
            "mu0": self.mu_0,
            "k0": self.kappa_0,
            "a0": self.alpha_0,
            "b0": self.beta_0,
            "w1": self.w1,
            "w2": self.w2,
            "xb": self.x_bar,
            "m2": self.m2,
            "mun": self.mu_n,
            "kn": self.kappa_n,
            "an": self.alpha_n,
            "bn": self.beta_n,
            "sa": self.skip_alpha,
            "sb": self.skip_beta,
            "cps": self.cp_state,
            "cpc": self.cp_cooldown,
            "cpn": self.cp_n,
            "cpm": self.cp_mean,
            "cpm2": self.cp_m2,
            "spp": self.cp_s_pos,
            "spn": self.cp_s_neg,
            "spv": self.cp_s_var,
            "lp1": self.last_p1,
            "nv": self.n_valid_cycles,
            "na": self.n_anomalous_cycles,
            "lcl": self.last_cycle_length,
            "lm": self.luteal_mean,
            "ln": self.luteal_n,
            "rlc": list(self.recent_log_cycles),
        }
        return json.dumps(payload, separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> AdaptiveModelState:
        d = json.loads(raw)
        return cls(
            schema_version=int(d["v"]),
            mu_0=float(d["mu0"]),
            kappa_0=float(d["k0"]),
            alpha_0=float(d["a0"]),
            beta_0=float(d["b0"]),
            w1=float(d["w1"]),
            w2=float(d["w2"]),
            x_bar=float(d["xb"]),
            m2=float(d["m2"]),
            mu_n=float(d["mun"]),
            kappa_n=float(d["kn"]),
            alpha_n=float(d["an"]),
            beta_n=float(d["bn"]),
            skip_alpha=float(d["sa"]),
            skip_beta=float(d["sb"]),
            cp_state=str(d["cps"]),
            cp_cooldown=int(d["cpc"]),
            cp_n=int(d["cpn"]),
            cp_mean=float(d["cpm"]),
            cp_m2=float(d["cpm2"]),
            cp_s_pos=float(d["spp"]),
            cp_s_neg=float(d["spn"]),
            cp_s_var=float(d["spv"]),
            last_p1=float(d["lp1"]),
            n_valid_cycles=int(d["nv"]),
            n_anomalous_cycles=int(d["na"]),
            last_cycle_length=None if d["lcl"] is None else float(d["lcl"]),
            luteal_mean=float(d["lm"]),
            luteal_n=int(d["ln"]),
            recent_log_cycles=tuple(float(x) for x in d["rlc"]),
        )


@dataclass(frozen=True, slots=True)
class PredictionContext:
    """Point-in-time prediction input snapshot mirroring PeriodIQ v4.0.0 PredictionContext."""

    reference_date: date
    cycles: tuple[Cycle, ...] | None = None
    daily_records: tuple[DailyRecord, ...] | None = None
    profile: Profile | None = None
    adaptive_state: AdaptiveModelState | None = None
    extra_signals: Mapping[str, tuple[TimedSignal, ...]] | None = None

    def _cycle_length_crosses_reference_date(self, cycle: Cycle) -> bool:
        if cycle.cycle_length is None:
            return False
        end_date = cycle.period_start + timedelta(days=round_half_even(cycle.cycle_length))
        return end_date > self.reference_date

    @property
    def has_future_leakage(self) -> bool:
        """Return True if any cycle, daily record, or signal is dated strictly after reference_date."""
        if self.cycles is not None:
            for c in self.cycles:
                if c.period_start > self.reference_date:
                    return True
                if c.period_end is not None and c.period_end > self.reference_date:
                    return True
                if self._cycle_length_crosses_reference_date(c):
                    return True
        if self.daily_records is not None:
            for r in self.daily_records:
                if r.record_date > self.reference_date:
                    return True
        if self.extra_signals is not None:
            for sigs in self.extra_signals.values():
                for s in sigs:
                    if s.signal_date > self.reference_date:
                        return True
        return False

    def as_of_reference_date(self) -> PredictionContext:
        """Return a strictly point-in-time truncated copy matching Dart PredictionContext.asOfReferenceDate()."""
        safe_cycles: tuple[Cycle, ...] | None = None
        if self.cycles is not None:
            kept: list[Cycle] = []
            for c in self.cycles:
                if c.period_start > self.reference_date:
                    continue
                clear_end = c.period_end is not None and c.period_end > self.reference_date
                clear_len = self._cycle_length_crosses_reference_date(c)
                if not clear_end and not clear_len:
                    kept.append(c)
                else:
                    kept.append(
                        replace(
                            c,
                            period_end=None if clear_end else c.period_end,
                            period_days=None if clear_end else c.period_days,
                            cycle_length=None if clear_len else c.cycle_length,
                            is_anomalous=False if clear_len else c.is_anomalous,
                        )
                    )
            safe_cycles = tuple(kept)

        safe_daily: tuple[DailyRecord, ...] | None = None
        if self.daily_records is not None:
            safe_daily = tuple(r for r in self.daily_records if r.record_date <= self.reference_date)

        safe_signals: dict[str, tuple[TimedSignal, ...]] | None = None
        if self.extra_signals is not None:
            filtered: dict[str, tuple[TimedSignal, ...]] = {}
            for key, sigs in self.extra_signals.items():
                kept_sigs = tuple(s for s in sigs if s.signal_date <= self.reference_date)
                if kept_sigs:
                    filtered[key] = kept_sigs
            safe_signals = filtered

        return PredictionContext(
            reference_date=self.reference_date,
            cycles=safe_cycles,
            daily_records=safe_daily,
            profile=self.profile,
            adaptive_state=self.adaptive_state,
            extra_signals=safe_signals,
        )


@dataclass(frozen=True, slots=True)
class FeatureVector:
    """Causal 7-dimensional feature vector matching `configs/feature_schema_v1.yaml`."""

    lag1_dev: float  # slot 0: stat.lag1_dev
    sd_raw_eb: float  # slot 1: stat.sd_raw_eb
    cld_med: float  # slot 2: stat.cld_med = median(|y_k - y_{k-1}|)
    n_eff: float  # slot 3: stat.n_eff
    anom_rate: float  # slot 4: stat.anom_rate
    age_years: float  # slot 5: profile.age_years (NaN if missing)
    age_is_missing: float  # slot 6: profile.age_is_missing (0.0 or 1.0)

    SLOT_KEYS: tuple[str, ...] = field(
        default=(
            "stat.lag1_dev",
            "stat.sd_raw_eb",
            "stat.cld_med",
            "stat.n_eff",
            "stat.anom_rate",
            "profile.age_years",
            "profile.age_is_missing",
        ),
        init=False,
        repr=False,
        compare=False,
    )

    def to_float32_array(self) -> np.ndarray:
        """Narrow to IEEE-754 binary32 array in exact canonical slot order (0..6)."""
        return np.array(
            [
                self.lag1_dev,
                self.sd_raw_eb,
                self.cld_med,
                self.n_eff,
                self.anom_rate,
                self.age_years,
                self.age_is_missing,
            ],
            dtype=np.float32,
        )
