# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Exact 1:1 Python port of PeriodIQ `PredictionContext.asOfReferenceDate()`.

Mirrors:
- `PeriodIQ/lib/domain/algo/prediction_context.dart`
- `PeriodIQ/lib/core/py_math.dart` (`roundHalfEven`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import Mapping, Sequence


def round_half_even(value: float) -> int:
    """Exact IEEE-754 binary64 HALF_EVEN rounding matching `PyMath.roundHalfEven`."""
    if not math.isfinite(value):
        raise ValueError(f"value must be finite, got {value!r}")
    if value == 0.0:
        return 0
    return int(round(value))


def compute_causal_age_years(
    birthday: date | None,
    reference_date: date,
) -> float | None:
    """Derive age in years strictly from `reference_date - birthday`."""
    if birthday is None:
        return None
    delta_days = (reference_date - birthday).days
    if delta_days < 0:
        return None
    return delta_days / 365.2425


def is_anomalous_causal(
    cycle_length: float,
    past_completed_lengths: Sequence[float],
    threshold_days: float = 14.0,
) -> bool:
    """Causal anomaly flag (G3) computed strictly from `cycles[:t-1]`.

    Never looks at current or future cycles. Returns False when fewer than 1
    completed historical cycle is available.
    """
    valid_past = [
        float(v)
        for v in past_completed_lengths
        if v is not None and math.isfinite(float(v)) and 7.0 <= float(v) <= 90.0
    ]
    if not valid_past:
        return False
    valid_past.sort()
    mid = len(valid_past) // 2
    if len(valid_past) % 2 == 1:
        med = valid_past[mid]
    else:
        med = 0.5 * (valid_past[mid - 1] + valid_past[mid])
    return abs(float(cycle_length) - med) > threshold_days


@dataclass(frozen=True)
class CycleRecord:
    """Immutable menstrual cycle record matching PeriodIQ `Cycle` invariants."""

    period_start: date
    period_end: date | None = None
    cycle_length: float | None = None
    period_days: int | None = None
    is_anomalous: bool = False
    cycle_id: int | None = None
    note: str | None = None
    created_at_utc: str | None = None

    def __post_init__(self) -> None:
        if self.period_end is None and self.period_days is not None:
            raise ValueError("period_days must be None when period_end is None")
        if self.period_end is not None and self.period_end < self.period_start:
            raise ValueError(
                f"period_end ({self.period_end}) cannot precede "
                f"period_start ({self.period_start})"
            )


@dataclass(frozen=True)
class DailyObservation:
    """Immutable daily observation matching PeriodIQ `DailyRecord` invariants."""

    record_date: date
    pain_present: bool
    flow_level: int
    mood_level: int
    pain_level: int | None = None
    mood_tags: tuple[str, ...] = field(default_factory=tuple)
    created_at_utc: str | None = None
    updated_at_utc: str | None = None

    def __post_init__(self) -> None:
        if not self.pain_present and self.pain_level is not None:
            raise ValueError("pain_level must be None when pain_present is False")
        if self.pain_present and (
            self.pain_level is None or not (1 <= self.pain_level <= 10)
        ):
            raise ValueError(
                f"pain_level must be in 1..10 when pain_present is True, got {self.pain_level!r}"
            )
        if not (1 <= self.flow_level <= 10):
            raise ValueError(f"flow_level must be in 1..10, got {self.flow_level!r}")
        if not (1 <= self.mood_level <= 10):
            raise ValueError(f"mood_level must be in 1..10, got {self.mood_level!r}")


@dataclass(frozen=True)
class TimedSignalRecord:
    """Optional dated extra signal entry matching PeriodIQ `TimedSignal`."""

    signal_date: date
    value: float
    kind: str = "numeric"


@dataclass(frozen=True)
class ProfileRecord:
    """Immutable user profile matching PeriodIQ `VaultProfile` (no height/BMI)."""

    birthday: date | None = None
    weight_kg: float | None = None
    nickname: str = ""
    created_at_utc: str | None = None


@dataclass(frozen=True)
class PointInTimeContext:
    """Exact Python mirror of PeriodIQ `PredictionContext`."""

    reference_date: date
    cycles: tuple[CycleRecord, ...] | None = None
    daily_records: tuple[DailyObservation, ...] | None = None
    profile: ProfileRecord | None = None
    extra_signals: Mapping[str, tuple[TimedSignalRecord, ...]] | None = None

    def _cycle_length_crosses_reference_date(self, cycle: CycleRecord) -> bool:
        if cycle.cycle_length is None:
            return False
        end_date = cycle.period_start + timedelta(days=round_half_even(cycle.cycle_length))
        return end_date > self.reference_date

    def has_future_leakage(self) -> bool:
        """Return True if any cycle, daily record, or extra signal is after `reference_date`."""
        if self.cycles is not None:
            for cycle in self.cycles:
                if cycle.period_start > self.reference_date:
                    return True
                if cycle.period_end is not None and cycle.period_end > self.reference_date:
                    return True
                if self._cycle_length_crosses_reference_date(cycle):
                    return True

        if self.daily_records is not None:
            for rec in self.daily_records:
                if rec.record_date > self.reference_date:
                    return True

        if self.extra_signals is not None:
            for signals in self.extra_signals.values():
                for sig in signals:
                    if sig.signal_date > self.reference_date:
                        return True

        return False

    def as_of_reference_date(self) -> "PointInTimeContext":
        """Return an immutable point-in-time truncated copy with zero future data.

        Exact line-for-line semantics of Dart `PredictionContext.asOfReferenceDate()`:
        - Drop cycles with `period_start > reference_date`.
        - Remaining cycles with `period_end > reference_date` have both `period_end`
          and `period_days` cleared to None.
        - Remaining cycles whose `period_start + round_half_even(cycle_length)` exceeds
          `reference_date` have `cycle_length` cleared to None and `is_anomalous`
          reset to False.
        - Daily records and extra signals dated strictly after `reference_date` are
          excluded; signal keys that become empty after filtering are omitted.
        """
        safe_cycles: tuple[CycleRecord, ...] | None = None
        if self.cycles is not None:
            filtered: list[CycleRecord] = []
            for cycle in self.cycles:
                if cycle.period_start > self.reference_date:
                    continue
                clear_end = (
                    cycle.period_end is not None and cycle.period_end > self.reference_date
                )
                clear_length = self._cycle_length_crosses_reference_date(cycle)
                if not clear_end and not clear_length:
                    filtered.append(cycle)
                else:
                    filtered.append(
                        replace(
                            cycle,
                            period_end=None if clear_end else cycle.period_end,
                            period_days=None if clear_end else cycle.period_days,
                            cycle_length=None if clear_length else cycle.cycle_length,
                            is_anomalous=False if clear_length else cycle.is_anomalous,
                        )
                    )
            safe_cycles = tuple(filtered)

        safe_daily: tuple[DailyObservation, ...] | None = None
        if self.daily_records is not None:
            safe_daily = tuple(
                rec for rec in self.daily_records if rec.record_date <= self.reference_date
            )

        safe_signals: dict[str, tuple[TimedSignalRecord, ...]] | None = None
        if self.extra_signals is not None:
            filtered_map: dict[str, tuple[TimedSignalRecord, ...]] = {}
            for key, signals in self.extra_signals.items():
                kept = tuple(sig for sig in signals if sig.signal_date <= self.reference_date)
                if kept:
                    filtered_map[key] = kept
            safe_signals = filtered_map

        return PointInTimeContext(
            reference_date=self.reference_date,
            cycles=safe_cycles,
            daily_records=safe_daily,
            profile=self.profile,
            extra_signals=safe_signals,
        )
