# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Exact 1:1 Python port of PeriodIQ v4.0.0 frozen `stat-v1` baseline.

Ports:
- `PeriodIQ/lib/domain/algo/algo_config.dart`
- `PeriodIQ/lib/domain/algo/algo_stats.dart`
- `PeriodIQ/lib/domain/algo/algo_bayesian.dart`
- `PeriodIQ/lib/domain/algo/algo_ovulation.dart`
- `PeriodIQ/lib/domain/algo/statistical_prediction_engine.dart`
"""

from __future__ import annotations

import datetime as dt
import json
import math
import statistics
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from periodiq_ml.adaptive_v2.special_math import round_half_even, round_to


def _parse_iso(raw: str) -> dt.date:
    return dt.date.fromisoformat(raw[:10])


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class AlgoConfig:
    PRIOR_MEAN: float = 28.0
    PRIOR_STD: float = 7.0
    STATS_WINDOW_N: int = 12
    WEIGHT_DECAY: float = 0.85
    EMA_ALPHA: float = 0.3
    EMA_FUSION_WEIGHT: float = 0.4
    INTERVAL_STD_MULT: float = 1.5
    PRIOR_DECAY_K: float = 5.0
    MIN_CYCLE_DAYS: int = 7
    MAX_CYCLE_DAYS: int = 90
    ANOMALY_DEVIATION_THRESHOLD: int = 14
    ANOMALY_CONSECUTIVE_THRESHOLD: int = 3
    MIN_STD: float = 2.0
    COLD_START_THRESHOLD: int = 3
    NOTIFY_DAYS_DEFAULT: int = 3
    CONFIDENCE_MIN: float = 0.3
    CONFIDENCE_MAX: float = 0.95
    CONFIDENCE_COLD_0: float = 0.3
    CONFIDENCE_COLD_1: float = 0.4
    CONFIDENCE_COLD_2: float = 0.5
    CONFIDENCE_STD_SCALE: float = 14.0
    MODEL_VERSION_NONE: str = "none"
    MODEL_VERSION_COLD_1: str = "cold_start_1"
    MODEL_VERSION_COLD_2: str = "cold_start_2"
    MODEL_VERSION_BAYESIAN: str = "bayesian_v1"
    STATS_WINDOW_N_V080: int = 6
    ROBUST_MAD_SCALE: float = 1.4826
    ROBUST_MIN_SCALE: float = 2.0
    ROBUST_SOFT_Z: float = 1.5
    ROBUST_MIN_WEIGHT: float = 0.15
    PREDICTION_STALE_GRACE_DAYS: int = 0
    LUTEAL_PHASE_DAYS: int = 14
    OVULATION_PRE_DAYS: int = 5
    OVULATION_POST_DAYS: int = 1
    ADAPTIVE_SHRINK_REGULAR_STD: float = 3.0
    ADAPTIVE_SHRINK_IRREGULAR_STD: float = 7.0
    CLINICAL_CYCLE_MIN_DAYS: int = 21
    CLINICAL_CYCLE_MAX_DAYS: int = 35
    CLINICAL_PERIOD_MAX_DAYS: int = 8
    OVERDUE_NOTICE_DAYS: int = 7
    CLINICAL_WINDOW: int = 6
    INTERVAL_IRREGULAR_EXTRA: float = 0.5
    MODEL_PARAMS_DRIFT_EPS: float = 0.01
    MODEL_PARAMS_DRIFT_EPS_PRIOR_WEIGHT: float = 0.001
    PRODUCT_NAME: str = "PeriodIQ"
    DATA_ANOMALY_CODE: str = "DATA_ANOMALY"


@dataclass(frozen=True)
class PredictCoreResult:
    legal_cycles: list[float]
    robust_weights: list[float]
    n: int
    n_eff: float
    window: int
    latest_cycle: Optional[float]
    dropped_illegal: int
    ema_prev: float
    new_ema: float
    w_mean: float
    fused: float
    mu_post: float
    sigma_post: float
    prior_weight: float
    posterior_n_eff: float
    shrink_irregularity: float
    bayes_applied: bool
    predicted_cycle: float
    std: float
    interval_days: float
    interval_n_eff_applied: bool
    interval_mult_applied: float
    confidence: float
    stage: str
    model_version: str

    def to_json_map(self) -> dict[str, Any]:
        return {
            "legal_cycles": list(self.legal_cycles),
            "robust_weights": list(self.robust_weights),
            "n": self.n,
            "n_eff": self.n_eff,
            "window": self.window,
            "latest_cycle": self.latest_cycle,
            "dropped_illegal": self.dropped_illegal,
            "ema_prev": self.ema_prev,
            "new_ema": self.new_ema,
            "w_mean": self.w_mean,
            "fused": self.fused,
            "mu_post": self.mu_post,
            "sigma_post": self.sigma_post,
            "prior_weight": self.prior_weight,
            "posterior_n_eff": self.posterior_n_eff,
            "shrink_irregularity": self.shrink_irregularity,
            "bayes_applied": self.bayes_applied,
            "predicted_cycle": self.predicted_cycle,
            "std": self.std,
            "interval_days": self.interval_days,
            "interval_n_eff_applied": self.interval_n_eff_applied,
            "interval_mult_applied": self.interval_mult_applied,
            "confidence": self.confidence,
            "stage": self.stage,
            "model_version": self.model_version,
        }


@dataclass(frozen=True)
class StatisticalParamsSnapshot:
    mean_cycle: float
    std_cycle: float
    n_records: int
    ema_cycle: float
    prior_weight: float
    shrink_irregularity: Optional[float] = None
    n_eff: Optional[float] = None
    dropped_illegal: Optional[int] = None
    bayes_applied: Optional[bool] = None

    def to_json_map(self) -> dict[str, Any]:
        m: dict[str, Any] = {
            "mean_cycle": self.mean_cycle,
            "std_cycle": self.std_cycle,
            "n_records": self.n_records,
            "ema_cycle": self.ema_cycle,
            "prior_weight": self.prior_weight,
        }
        if self.shrink_irregularity is not None:
            m["shrink_irregularity"] = self.shrink_irregularity
        if self.n_eff is not None:
            m["n_eff"] = self.n_eff
        if self.dropped_illegal is not None:
            m["dropped_illegal"] = self.dropped_illegal
        if self.bayes_applied is not None:
            m["bayes_applied"] = self.bayes_applied
        return m


@dataclass(frozen=True)
class PredictNextPeriodResult:
    predicted_date: Optional[dt.date]
    predicted_start_lower: Optional[dt.date]
    predicted_start_upper: Optional[dt.date]
    confidence: float
    model_version: str
    model_params: StatisticalParamsSnapshot

    def to_json_map(self) -> dict[str, Any]:
        return {
            "predicted_date": self.predicted_date.isoformat() if self.predicted_date else None,
            "predicted_start_lower": self.predicted_start_lower.isoformat() if self.predicted_start_lower else None,
            "predicted_start_upper": self.predicted_start_upper.isoformat() if self.predicted_start_upper else None,
            "confidence": self.confidence,
            "model_version": self.model_version,
            "model_params": self.model_params.to_json_map(),
        }


class AlgoStats:
    @staticmethod
    def legal_cycles(cycle_lengths: Sequence[float]) -> list[float]:
        lo = float(AlgoConfig.MIN_CYCLE_DAYS)
        hi = float(AlgoConfig.MAX_CYCLE_DAYS)
        return [float(c) for c in cycle_lengths if lo <= c <= hi]

    @staticmethod
    def robust_weights(cycle_lengths: Sequence[float]) -> list[float]:
        n = len(cycle_lengths)
        if n <= 1:
            return [1.0] * n
        med = float(statistics.median(cycle_lengths))
        mad = float(statistics.median(abs(c - med) for c in cycle_lengths))
        scale = max(AlgoConfig.ROBUST_MAD_SCALE * mad, AlgoConfig.ROBUST_MIN_SCALE)
        out: list[float] = []
        for c in cycle_lengths:
            z = abs(c - med) / scale
            excess = max(0.0, z - AlgoConfig.ROBUST_SOFT_Z)
            w = 1.0 / (1.0 + excess * excess)
            out.append(max(w, AlgoConfig.ROBUST_MIN_WEIGHT))
        return out

    @staticmethod
    def effective_sample_size(weights: Sequence[float]) -> float:
        sw = sum(weights)
        sw2 = sum(w * w for w in weights)
        return (sw * sw / sw2) if sw2 > 0.0 else 0.0

    @staticmethod
    def weighted_mean(
        cycle_lengths: Sequence[float],
        window_n: int,
        *,
        decay: float = AlgoConfig.WEIGHT_DECAY,
        extra_weights: Optional[Sequence[float]] = None,
    ) -> float:
        recent = [] if window_n <= 0 else list(cycle_lengths[-window_n:])
        if not recent:
            return AlgoConfig.PRIOR_MEAN
        length = len(recent)
        tail = None if extra_weights is None else list(extra_weights[-length:])
        total_w = 0.0
        w_sum = 0.0
        for idx, val in enumerate(recent):
            w = math.pow(decay, length - 1 - idx)
            if tail is not None:
                w *= tail[idx]
            total_w += w
            w_sum += val * w
        return (w_sum / total_w) if total_w > 0.0 else AlgoConfig.PRIOR_MEAN

    @staticmethod
    def ema_update(prev_ema: Optional[float], new_cycle: float, *, alpha: float = AlgoConfig.EMA_ALPHA) -> float:
        if prev_ema is None:
            return new_cycle
        return alpha * new_cycle + (1.0 - alpha) * prev_ema

    @staticmethod
    def sample_stdev(values: Sequence[float]) -> float:
        n = len(values)
        if n < 2:
            raise ValueError("sample_stdev requires at least 2 values")
        mean = sum(values) / n
        sum_sq = sum((v - mean) ** 2 for v in values)
        return math.sqrt(sum_sq / (n - 1))

    @staticmethod
    def cycle_std(
        cycle_lengths: Sequence[float],
        window_n: int,
        *,
        extra_weights: Optional[Sequence[float]] = None,
    ) -> float:
        recent = [] if window_n <= 0 else list(cycle_lengths[-window_n:])
        if len(recent) < 2:
            return AlgoConfig.PRIOR_STD
        if extra_weights is None:
            return max(AlgoStats.sample_stdev(recent), AlgoConfig.MIN_STD)
        tail = list(extra_weights[-len(recent):])
        sw = sum(tail)
        if sw <= 0.0:
            return AlgoConfig.PRIOR_STD
        mean = sum(recent[i] * tail[i] for i in range(len(recent))) / sw
        var_sum = sum(tail[i] * (recent[i] - mean) ** 2 for i in range(len(recent)))
        variance = var_sum / sw
        n_eff = AlgoStats.effective_sample_size(tail)
        if n_eff > 1.0:
            variance *= n_eff / (n_eff - 1.0)
        return max(math.sqrt(variance), AlgoConfig.MIN_STD)

    @staticmethod
    def replay_ema(cycle_lengths: Sequence[float], *, exclude_last: bool = True) -> float:
        count = max(0, len(cycle_lengths) - 1) if exclude_last else len(cycle_lengths)
        ema = AlgoConfig.PRIOR_MEAN
        for i in range(count):
            ema = AlgoStats.ema_update(ema, cycle_lengths[i], alpha=AlgoConfig.EMA_ALPHA)
        return ema

    @staticmethod
    def decay_weights(weights: Sequence[float], decay: float) -> list[float]:
        n = len(weights)
        return [weights[i] * math.pow(decay, n - 1 - i) for i in range(n)]

    @staticmethod
    def normal_conjugate_posterior(
        prior_mean: float,
        prior_std: float,
        observations: Sequence[float],
        *,
        min_sigma: float = AlgoConfig.MIN_STD,
        weights: Optional[Sequence[float]] = None,
    ) -> tuple[float, float]:
        n = len(observations)
        if n == 0:
            return prior_mean, prior_std
        x_bar = sum(observations) / n
        sigma = min_sigma if n < 2 else max(AlgoStats.sample_stdev(observations), min_sigma)
        n_eff = float(n)
        if weights is not None and len(weights) == n:
            sw = sum(weights)
            if sw > 0.0:
                x_bar = sum(weights[i] * observations[i] for i in range(n)) / sw
                n_eff = AlgoStats.effective_sample_size(weights)
                if n >= 2 and n_eff > 1.0:
                    var_sum = sum(weights[i] * (observations[i] - x_bar) ** 2 for i in range(n))
                    variance = (var_sum / sw) * (n_eff / (n_eff - 1.0))
                    sigma = max(math.sqrt(variance), min_sigma)
                else:
                    sigma = min_sigma
        prior_var = prior_std * prior_std
        obs_var = sigma * sigma
        num = prior_mean / prior_var + n_eff * x_bar / obs_var
        den = 1.0 / prior_var + n_eff / obs_var
        return num / den, math.sqrt(1.0 / den)

    @staticmethod
    def predict_core(cycle_lengths: Sequence[float], prev_ema: Optional[float]) -> PredictCoreResult:
        legal = AlgoStats.legal_cycles(cycle_lengths)
        n = len(legal)
        rw = AlgoStats.robust_weights(legal)
        n_eff = AlgoStats.effective_sample_size(rw) if n > 0 else 0.0
        window = AlgoConfig.STATS_WINDOW_N_V080
        latest_cycle = legal[-1] if legal else None
        base_ema = AlgoConfig.PRIOR_MEAN if prev_ema is None else prev_ema

        w_mean = AlgoStats.weighted_mean(
            legal,
            window,
            decay=AlgoConfig.WEIGHT_DECAY,
            extra_weights=rw,
        )

        if n == 0:
            ema_prev = base_ema
            new_ema = base_ema
        elif n == 1:
            ema_prev = AlgoConfig.PRIOR_MEAN
            new_ema = AlgoStats.ema_update(ema_prev, latest_cycle, alpha=AlgoConfig.EMA_ALPHA)  # type: ignore[arg-type]
        else:
            ema_prev = base_ema
            new_ema = AlgoStats.ema_update(ema_prev, latest_cycle, alpha=AlgoConfig.EMA_ALPHA)  # type: ignore[arg-type]

        if n == 0:
            fused = AlgoConfig.PRIOR_MEAN
        elif n == 1:
            fused = latest_cycle  # type: ignore[assignment]
        else:
            fused = (1.0 - AlgoConfig.EMA_FUSION_WEIGHT) * w_mean + AlgoConfig.EMA_FUSION_WEIGHT * new_ema

        std = AlgoConfig.PRIOR_STD if n <= 1 else AlgoStats.cycle_std(legal, window, extra_weights=rw)

        pw = (1.0 / (1.0 + n_eff / AlgoConfig.PRIOR_DECAY_K)) if n_eff > 0.0 else 1.0
        posterior_weights = AlgoStats.decay_weights(rw, AlgoConfig.WEIGHT_DECAY)
        mu_post, sigma_post = AlgoStats.normal_conjugate_posterior(
            AlgoConfig.PRIOR_MEAN,
            AlgoConfig.PRIOR_STD,
            legal,
            min_sigma=AlgoConfig.MIN_STD,
            weights=posterior_weights,
        )
        bayes_applied = n >= AlgoConfig.COLD_START_THRESHOLD
        shrink_span = AlgoConfig.ADAPTIVE_SHRINK_IRREGULAR_STD - AlgoConfig.ADAPTIVE_SHRINK_REGULAR_STD
        shrink_irreg = _clamp((std - AlgoConfig.ADAPTIVE_SHRINK_REGULAR_STD) / shrink_span, 0.0, 1.0) if shrink_span > 0.0 else 0.0
        predicted_cycle = (
            mu_post + shrink_irreg * pw * (AlgoConfig.PRIOR_MEAN - mu_post)
            if bayes_applied
            else fused
        )

        interval_mult_eff = AlgoConfig.INTERVAL_STD_MULT + AlgoConfig.INTERVAL_IRREGULAR_EXTRA * shrink_irreg
        interval_n_eff_applied = n > 1 and n_eff >= 1.0
        if interval_n_eff_applied:
            interval_days = std * interval_mult_eff * math.sqrt(1.0 + 1.0 / n_eff)
            interval_mult_applied = interval_mult_eff
        else:
            interval_days = std * AlgoConfig.INTERVAL_STD_MULT
            interval_mult_applied = AlgoConfig.INTERVAL_STD_MULT

        if n == 0:
            confidence = AlgoConfig.CONFIDENCE_COLD_1
            stage = "empty"
            model_version = AlgoConfig.MODEL_VERSION_COLD_1
        elif n == 1:
            confidence = AlgoConfig.CONFIDENCE_COLD_2
            stage = "cold_1"
            model_version = AlgoConfig.MODEL_VERSION_COLD_2
        elif n == 2:
            confidence = _clamp(1.0 - std / AlgoConfig.CONFIDENCE_STD_SCALE, AlgoConfig.CONFIDENCE_MIN, AlgoConfig.CONFIDENCE_MAX)
            stage = "cold_2"
            model_version = AlgoConfig.MODEL_VERSION_BAYESIAN
        else:
            confidence = _clamp(1.0 - std / AlgoConfig.CONFIDENCE_STD_SCALE, AlgoConfig.CONFIDENCE_MIN, AlgoConfig.CONFIDENCE_MAX)
            stage = "bayesian"
            model_version = AlgoConfig.MODEL_VERSION_BAYESIAN

        return PredictCoreResult(
            legal_cycles=legal,
            robust_weights=rw,
            n=n,
            n_eff=n_eff,
            window=window,
            latest_cycle=latest_cycle,
            dropped_illegal=len(cycle_lengths) - n,
            ema_prev=ema_prev,
            new_ema=new_ema,
            w_mean=w_mean,
            fused=fused,
            mu_post=mu_post,
            sigma_post=sigma_post,
            prior_weight=pw,
            posterior_n_eff=AlgoStats.effective_sample_size(posterior_weights),
            shrink_irregularity=shrink_irreg,
            bayes_applied=bayes_applied,
            predicted_cycle=predicted_cycle,
            std=std,
            interval_days=interval_days,
            interval_n_eff_applied=interval_n_eff_applied,
            interval_mult_applied=interval_mult_applied,
            confidence=confidence,
            stage=stage,
            model_version=model_version,
        )

    @staticmethod
    def predict_next_period(
        last_period_start: Optional[dt.date],
        cycle_lengths: Sequence[float],
        prev_ema: Optional[float] = None,
    ) -> PredictNextPeriodResult:
        if last_period_start is None:
            return PredictNextPeriodResult(
                predicted_date=None,
                predicted_start_lower=None,
                predicted_start_upper=None,
                confidence=0.0,
                model_version=AlgoConfig.MODEL_VERSION_NONE,
                model_params=StatisticalParamsSnapshot(
                    mean_cycle=AlgoConfig.PRIOR_MEAN,
                    std_cycle=AlgoConfig.PRIOR_STD,
                    n_records=0,
                    ema_cycle=AlgoConfig.PRIOR_MEAN,
                    prior_weight=1.0,
                ),
            )
        core = AlgoStats.predict_core(cycle_lengths, prev_ema)
        half_days = round_half_even(core.interval_days)
        pred_date = last_period_start + dt.timedelta(days=round_half_even(core.predicted_cycle))
        lower = pred_date - dt.timedelta(days=half_days)
        upper = pred_date + dt.timedelta(days=half_days)
        return PredictNextPeriodResult(
            predicted_date=pred_date,
            predicted_start_lower=lower,
            predicted_start_upper=upper,
            confidence=round_to(core.confidence, 4),
            model_version=core.model_version,
            model_params=StatisticalParamsSnapshot(
                mean_cycle=round_to(core.predicted_cycle, 4),
                std_cycle=round_to(core.std, 4),
                n_records=core.n,
                ema_cycle=round_to(core.new_ema, 4),
                prior_weight=round_to(core.prior_weight, 4),
                shrink_irregularity=round_to(core.shrink_irregularity, 4),
                n_eff=round_to(core.n_eff, 4),
                dropped_illegal=core.dropped_illegal,
                bayes_applied=core.bayes_applied,
            ),
        )


class AlgoBayesian:
    @staticmethod
    def bayesian_update(
        prior_mean: float,
        prior_std: float,
        observations: Sequence[float],
        *,
        min_sigma: float = AlgoConfig.MIN_STD,
        weights: Optional[Sequence[float]] = None,
    ) -> tuple[float, float]:
        return AlgoStats.normal_conjugate_posterior(
            prior_mean,
            prior_std,
            observations,
            min_sigma=min_sigma,
            weights=weights,
        )

    @staticmethod
    def prior_weight(n: float, *, k: float = AlgoConfig.PRIOR_DECAY_K) -> float:
        return 1.0 / (1.0 + n / k)

    @staticmethod
    def on_new_cycle_added(
        new_start: dt.date,
        prev_start: Optional[dt.date],
        current_params: dict[str, Any],
    ) -> dict[str, Any]:
        cycle_length: Optional[int] = None if prev_start is None else (new_start - prev_start).days
        hist = [float(x) for x in current_params["cycle_lengths"]]
        is_anomalous = False
        is_hard_invalid = False
        if cycle_length is not None:
            if cycle_length < AlgoConfig.MIN_CYCLE_DAYS or cycle_length > AlgoConfig.MAX_CYCLE_DAYS:
                is_anomalous = True
                is_hard_invalid = True
            elif len(hist) >= 2 and abs(float(cycle_length) - float(statistics.median(hist))) > AlgoConfig.ANOMALY_DEVIATION_THRESHOLD:
                is_anomalous = True

        all_cycles = hist + [float(cycle_length)] if (cycle_length is not None and not is_hard_invalid) else list(hist)
        if cycle_length is None or is_hard_invalid:
            new_mp: dict[str, Any] = {
                "mean_cycle": float(current_params["mean_cycle"]),
                "std_cycle": float(current_params["std_cycle"]),
                "n_records": int(current_params["n_records"]),
                "ema_cycle": float(current_params["ema_cycle"]),
                "prior_mean": float(current_params["prior_mean"]),
                "prior_std": float(current_params["prior_std"]),
                "prior_weight": float(current_params["prior_weight"]),
            }
        else:
            prev_ema = AlgoStats.replay_ema(all_cycles, exclude_last=True)
            core = AlgoStats.predict_core(all_cycles, prev_ema)
            new_mp = {
                "mean_cycle": core.predicted_cycle,
                "std_cycle": core.std,
                "n_records": core.n,
                "ema_cycle": core.new_ema,
                "prior_mean": core.mu_post,
                "prior_std": core.sigma_post,
                "prior_weight": core.prior_weight,
                "n_eff": core.n_eff,
                "dropped_illegal": core.dropped_illegal,
                "bayes_applied": core.bayes_applied,
                "shrink_irregularity": core.shrink_irregularity,
            }
        pred = AlgoStats.predict_next_period(
            last_period_start=new_start,
            cycle_lengths=all_cycles,
            prev_ema=AlgoStats.replay_ema(all_cycles, exclude_last=True),
        )
        return {
            "model_params": new_mp,
            "prediction": pred.to_json_map(),
            "is_anomalous": is_anomalous,
            "is_hard_invalid": is_hard_invalid,
            "cycle_length": cycle_length,
        }


class AlgoOvulation:
    @staticmethod
    def compute(
        predicted_period_date: Optional[dt.date],
        current_period_start: Optional[dt.date],
        cycle_std: float,
        *,
        current_period_end: Optional[dt.date] = None,
        predicted_period_days: Optional[int] = None,
        confidence: Optional[float] = None,
    ) -> dict[str, Any]:
        if predicted_period_date is None or current_period_start is None:
            return {
                "available": False,
                "ovulation_date": None,
                "ovulation_sigma_days": 0.0,
                "fertile_window": None,
                "less_certain_windows": [],
                "predicted_period_days": predicted_period_days,
                "current_period_predicted_end": None,
                "next_period_predicted_end": None,
                "predicted_period_windows": [],
                "basis": "calendar_rule",
            }
        ovulation = predicted_period_date - dt.timedelta(days=AlgoConfig.LUTEAL_PHASE_DAYS)
        window_start = ovulation - dt.timedelta(days=AlgoConfig.OVULATION_PRE_DAYS)
        window_end = ovulation + dt.timedelta(days=AlgoConfig.OVULATION_POST_DAYS)
        phase_spans: list[dict[str, Any]] = []
        pred_windows: list[dict[str, str]] = []
        cur_pred_end: Optional[dt.date] = None
        nxt_pred_end: Optional[dt.date] = None

        if predicted_period_days is not None and predicted_period_days >= 1:
            if current_period_end is not None:
                cur_pred_end = current_period_end
            else:
                cur_pred_end = current_period_start + dt.timedelta(days=predicted_period_days - 1)
                pred_windows.append({"start": current_period_start.isoformat(), "end": cur_pred_end.isoformat()})
            nxt_pred_end = predicted_period_date + dt.timedelta(days=predicted_period_days - 1)
            pred_windows.append({"start": predicted_period_date.isoformat(), "end": nxt_pred_end.isoformat()})

        sigma_rounded = round_to(max(cycle_std, 0.0), 2)
        if not (ovulation > current_period_start):
            return {
                "available": True,
                "ovulation_date": None,
                "ovulation_sigma_days": sigma_rounded,
                "fertile_window": None,
                "less_certain_windows": [],
                "predicted_period_days": predicted_period_days,
                "current_period_predicted_end": cur_pred_end.isoformat() if cur_pred_end else None,
                "next_period_predicted_end": nxt_pred_end.isoformat() if nxt_pred_end else None,
                "predicted_period_windows": pred_windows,
                "basis": "calendar_rule",
            }
        if window_start < current_period_start:
            window_start = current_period_start

        f_end_basis: Optional[dt.date] = None
        f_basis: Optional[str] = None
        if current_period_end is not None:
            f_end_basis = current_period_end
            f_basis = "actual"
        elif cur_pred_end is not None:
            f_end_basis = cur_pred_end
            f_basis = "predicted"
        if f_end_basis is not None:
            fs = f_end_basis + dt.timedelta(days=1)
            fe = window_start - dt.timedelta(days=1)
            if not (fs > fe):
                phase_spans.append({"phase": "follicular", "basis": f_basis, "start": fs.isoformat(), "end": fe.isoformat()})

        ls = window_end + dt.timedelta(days=1)
        le = predicted_period_date - dt.timedelta(days=1)
        if not (ls > le):
            phase_spans.append({"phase": "luteal", "basis": None, "start": ls.isoformat(), "end": le.isoformat()})

        return {
            "available": True,
            "ovulation_date": ovulation.isoformat(),
            "ovulation_sigma_days": sigma_rounded,
            "fertile_window": {"start": window_start.isoformat(), "end": window_end.isoformat()},
            "less_certain_windows": phase_spans,
            "predicted_period_days": predicted_period_days,
            "current_period_predicted_end": cur_pred_end.isoformat() if cur_pred_end else None,
            "next_period_predicted_end": nxt_pred_end.isoformat() if nxt_pred_end else None,
            "predicted_period_windows": pred_windows,
            "basis": "calendar_rule",
        }


class CycleDerivedCalculator:
    @staticmethod
    def derive_all(cycles: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        if not cycles:
            return []
        sorted_c = sorted(cycles, key=lambda c: (_parse_iso(str(c["period_start"])), int(c.get("id") or 0)))
        prev_start: Optional[dt.date] = None
        prev_legal: list[float] = []
        out: list[dict[str, Any]] = []
        for c in sorted_c:
            ps = _parse_iso(str(c["period_start"]))
            pe_raw = c.get("period_end")
            pe = _parse_iso(str(pe_raw)) if pe_raw is not None else None
            period_days = None if pe is None else (pe - ps).days + 1
            cycle_length: Optional[float] = None
            is_anom = False
            if prev_start is not None:
                raw = (ps - prev_start).days
                if raw < AlgoConfig.MIN_CYCLE_DAYS or raw > AlgoConfig.MAX_CYCLE_DAYS:
                    is_anom = True
                else:
                    raw_f = float(raw)
                    cycle_length = raw_f
                    if len(prev_legal) >= 2 and abs(raw_f - float(statistics.median(prev_legal))) > AlgoConfig.ANOMALY_DEVIATION_THRESHOLD:
                        is_anom = True
                    prev_legal.append(raw_f)
            prev_start = ps
            out.append({
                "id": c.get("id"),
                "period_start": ps,
                "period_end": pe,
                "cycle_length": cycle_length,
                "period_days": period_days,
                "is_anomalous": is_anom,
            })
        return out


class StatisticalPredictionEngine:
    """Exact 1:1 Python port of PeriodIQ v4.0.0 `StatisticalPredictionEngine`."""

    engine_id: str = "statistical_bayesian_v1"

    def predict_from_lengths(
        self,
        last_period_start: dt.date,
        cycle_lengths: Sequence[float],
        *,
        prev_ema: Optional[float] = None,
    ) -> PredictNextPeriodResult:
        eff_ema = AlgoStats.replay_ema(cycle_lengths, exclude_last=True) if prev_ema is None else prev_ema
        return AlgoStats.predict_next_period(
            last_period_start=last_period_start,
            cycle_lengths=cycle_lengths,
            prev_ema=eff_ema,
        )

    def predict_json(
        self,
        last_period_start: dt.date,
        cycle_lengths: Sequence[float],
        *,
        prev_ema: Optional[float] = None,
    ) -> dict[str, Any]:
        res = self.predict_from_lengths(last_period_start, cycle_lengths, prev_ema=prev_ema)
        return {
            **res.to_json_map(),
            "model_params_json": json.dumps(res.model_params.to_json_map(), separators=(",", ":")),
        }
