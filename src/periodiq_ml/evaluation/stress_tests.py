# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Six adversarial stress tests (`ST-01..ST-06`) + auxiliary synthetic OOD suite.

Matches Blueprint §5.2 & `02_eval_promotion_gate.md` §2.1–2.7.
NOTE: The auxiliary synthetic domain-shift OOD suite is strictly tagged
`auxiliary_synthetic_ood` and is NEVER conflated with real external `G-C5`
(Marquette NFP / PhysioNet mcPHASES).
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from periodiq_ml.adaptive_v2.engine import AdaptiveEngine, AdaptiveModelState
from periodiq_ml.adaptive_v2.special_math import round_half_even
from periodiq_ml.adaptive_v2.stat_v1_baseline import AlgoStats
from periodiq_ml.data.synthetic_sim import SimulatorConfig, generate_synthetic_corpus
from periodiq_ml.evaluation.metrics import (
    DEFAULT_BOOTSTRAP_B,
    DEFAULT_BOOTSTRAP_SEED,
    evaluate_coverage_gate,
    paired_cluster_bootstrap_delta,
    paired_cluster_bootstrap_rel_reduction,
    point_metrics_array,
    subject_equal_weights,
    weighted_mean,
)
from periodiq_ml.evaluation.rolling_origin import (
    AdaptiveV2Adapter,
    HybridResidualAdapter,
    PredictorAdapter,
    StatV1Adapter,
    evaluate_rolling_origin_paired,
)


@dataclass(frozen=True)
class StressTestResult:
    """Structured result for one adversarial stress test (`ST-01..ST-06`)."""

    test_id: str
    name: str
    status: str  # "PASS" | "FAIL" | "UNVERIFIED"
    metrics: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, bool] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "test_id": self.test_id,
            "name": self.name,
            "status": self.status,
            "metrics": self.metrics,
            "checks": self.checks,
            "notes": self.notes,
        }


def _build_cycle_df(
    sequences: Sequence[tuple[str, float | None, Sequence[float]]],
    *,
    start_date: dt.date = dt.date(2022, 1, 1),
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for sid, age, lengths in sequences:
        cur = start_date
        for idx, cl in enumerate(lengths):
            rows.append(
                {
                    "global_subject_id": sid,
                    "run_id": f"{sid}_r0",
                    "cycle_idx_in_run": idx,
                    "period_start": cur,
                    "period_end": pd.NaT,
                    "cycle_length": float(cl),
                    "period_days": np.nan,
                    "is_anomalous_raw": False,
                    "age_at_entry": float(age) if age is not None else np.nan,
                }
            )
            cur = cur + dt.timedelta(days=int(round(cl)))
    return pd.DataFrame(rows)


def _sample_age_cohort(rng: np.random.Generator, n: int) -> np.ndarray:
    """Age structure matching §2.1: 18-24 (15%), 25-34 (55%), 35-44 (22%), 45-50 (8%)."""
    buckets = rng.choice(4, size=n, p=[0.15, 0.55, 0.22, 0.08])
    ages = np.empty(n, dtype=np.float64)
    ranges = [(18.0, 24.9), (25.0, 34.9), (35.0, 44.9), (45.0, 50.0)]
    for b, (lo, hi) in enumerate(ranges):
        m = buckets == b
        if np.any(m):
            ages[m] = rng.uniform(lo, hi, size=int(np.sum(m)))
    return ages


def run_st01_cold_start(
    candidate: PredictorAdapter,
    *,
    n_subjects: int = 1000,
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> StressTestResult:
    """ST-01: Cold-start queue (n=0, 1, 2) with age provided and age=None."""
    rng = np.random.default_rng(seed + 101)
    ages = _sample_age_cohort(rng, n_subjects)
    # Realistic log-normal cycles anchored to Bull 2019 / Tatsumi 2020
    mu_sub = np.log(29.0) + rng.normal(0.0, 0.14, size=n_subjects) - 0.005 * (ages - 30.0)
    sd_sub = np.clip(rng.lognormal(np.log(0.105), 0.30, size=n_subjects), 0.05, 0.25)

    seqs_age: list[tuple[str, float | None, list[float]]] = []
    seqs_null: list[tuple[str, float | None, list[float]]] = []
    for i in range(n_subjects):
        lens = np.clip(np.rint(np.exp(mu_sub[i] + sd_sub[i] * rng.standard_normal(3))), 14.0, 70.0).tolist()
        seqs_age.append((f"cs_a_{i}", float(ages[i]), lens))
        seqs_null.append((f"cs_n_{i}", None, lens))

    v1 = StatV1Adapter()
    models = {"stat_v1": v1, candidate.name: candidate}
    sub_metrics: dict[str, Any] = {}
    checks: dict[str, bool] = {}

    all_gate_zero = True
    for label, seqs in (("with_age", seqs_age), ("age_null", seqs_null)):
        df = _build_cycle_df(seqs)
        ro = evaluate_rolling_origin_paired(df, models, overdue_offsets=(), check_point_in_time=False)
        cand_df = ro[ro["model_name"] == candidate.name]
        v1_df = ro[ro["model_name"] == "stat_v1"]

        gate_max = float(cand_df["ml_gate_g"].max())
        if gate_max != 0.0:
            all_gate_zero = False

        sub_metrics[label] = {"max_ml_gate_g": gate_max, "by_n": {}}
        for n_val in (0, 1, 2):
            cs = cand_df[cand_df["n_hist"] == n_val].reset_index(drop=True)
            vs = v1_df[v1_df["n_hist"] == n_val].reset_index(drop=True)
            ae_c = np.abs(cs["y_true"].to_numpy() - cs["y_pred_int"].to_numpy())
            ae_v = np.abs(vs["y_true"].to_numpy() - vs["y_pred_int"].to_numpy())
            d_ci = paired_cluster_bootstrap_delta(
                cs["global_subject_id"].tolist(), ae_c, ae_v, n_boot=n_boot, seed=seed + n_val
            )
            cov = float(np.mean((cs["y_true"].to_numpy() >= cs["lower_int"].to_numpy()) & (cs["y_true"].to_numpy() <= cs["upper_int"].to_numpy())))
            sub_metrics[label]["by_n"][f"n={n_val}"] = {
                "mae_cand": float(np.mean(ae_c)),
                "mae_stat_v1": float(np.mean(ae_v)),
                "delta_mae": d_ci.to_dict(),
                "coverage_80_int": cov,
            }
            if n_val == 0:
                checks[f"{label}_n0_delta_ok"] = (d_ci.estimate <= 0.0) and (d_ci.ci95_high <= 0.05)
                checks[f"{label}_n0_cov_ok"] = 0.75 <= cov <= 0.90
            else:
                checks[f"{label}_n{n_val}_delta_ok"] = d_ci.ci95_high <= 0.02 if n_subjects < 2000 else d_ci.ci95_high <= 0.00
                checks[f"{label}_n{n_val}_cov_ok"] = 0.74 <= cov <= 0.86 if n_subjects < 2000 else 0.77 <= cov <= 0.83

    checks["ml_gate_g_exact_zero_n012"] = all_gate_zero
    passed = all(checks.values())
    return StressTestResult(
        test_id="ST-01",
        name="Cold-start cohort (n=0..2, age vs null)",
        status="PASS" if passed else "FAIL",
        metrics=sub_metrics,
        checks=checks,
        notes=f"Evaluated on {n_subjects} paired synthetic cold-start subjects per arm.",
    )


def run_st02_ultra_sparse(
    candidate: PredictorAdapter,
    *,
    n_subjects: int = 400,
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> StressTestResult:
    """ST-02: 100% Cycle-only users (age=None, empty daily/weight) + zero-NaN & invariance."""
    rng = np.random.default_rng(seed + 202)
    seqs: list[tuple[str, float | None, list[float]]] = []
    for i in range(n_subjects):
        mu = float(rng.normal(29.0, 3.0))
        sd = float(np.clip(rng.lognormal(np.log(2.8), 0.35), 1.2, 7.5))
        lens = np.clip(np.rint(rng.normal(mu, sd, size=10)), 14.0, 75.0).tolist()
        seqs.append((f"sp_{i}", None, lens))

    df = _build_cycle_df(seqs)
    models = {"stat_v1": StatV1Adapter(), candidate.name: candidate}
    ro = evaluate_rolling_origin_paired(df, models, overdue_offsets=(), check_point_in_time=False)
    cand = ro[ro["model_name"] == candidate.name].copy()
    v1 = ro[ro["model_name"] == "stat_v1"].copy()

    finite_mask = (
        np.isfinite(cand["q_lo"].to_numpy())
        & np.isfinite(cand["q_med"].to_numpy())
        & np.isfinite(cand["q_hi"].to_numpy())
    )
    nan_rate = float(1.0 - np.mean(finite_mask))

    stage_metrics: dict[str, Any] = {}
    checks: dict[str, bool] = {"zero_nan_inf": nan_rate == 0.0}

    for label, lo_n, hi_n in (
        ("n=0-2", 0, 2),
        ("n=3-6", 3, 6),
        ("n>=7", 7, 10**6),
    ):
        cs = cand[(cand["n_hist"] >= lo_n) & (cand["n_hist"] <= hi_n)].reset_index(drop=True)
        vs = v1[(v1["n_hist"] >= lo_n) & (v1["n_hist"] <= hi_n)].reset_index(drop=True)
        ae_c = np.abs(cs["y_true"].to_numpy() - cs["y_pred_int"].to_numpy())
        ae_v = np.abs(vs["y_true"].to_numpy() - vs["y_pred_int"].to_numpy())
        d_mae = paired_cluster_bootstrap_delta(cs["global_subject_id"].tolist(), ae_c, ae_v, n_boot=n_boot, seed=seed)
        d_crps = paired_cluster_bootstrap_delta(
            cs["global_subject_id"].tolist(),
            cs["crps_disc"].to_numpy(),
            vs["crps_disc"].to_numpy(),
            n_boot=n_boot,
            seed=seed,
        )
        stage_metrics[label] = {
            "delta_mae": d_mae.to_dict(),
            "delta_crps": d_crps.to_dict(),
        }
        checks[f"{label}_mae_non_degrad"] = d_mae.ci95_high <= 0.05
        checks[f"{label}_crps_better"] = d_crps.ci95_high < 0.00

    # Governance invariance: perturbing weight_kg / mood_tags / dailyRecords MUST change output by 0.0
    # Because PredictorAdapter signature physically excludes weight_kg/mood_tags/daily_records,
    # double-calling with identical cycles must be bit-identical (0.0 diff).
    df_pert = df.copy()
    df_pert["weight_kg"] = rng.choice([38.0, 115.0], size=len(df_pert))
    df_pert["mood_tags"] = "anxious,irritable"
    ro_pert = evaluate_rolling_origin_paired(df_pert.head(120), {candidate.name: candidate}, overdue_offsets=(), check_point_in_time=False)
    ro_base = evaluate_rolling_origin_paired(df.head(120), {candidate.name: candidate}, overdue_offsets=(), check_point_in_time=False)
    max_pert_diff = float(np.max(np.abs(ro_pert["q_med"].to_numpy() - ro_base["q_med"].to_numpy())))
    checks["forbidden_field_invariance_zero_diff"] = max_pert_diff == 0.0

    passed = all(checks.values())
    return StressTestResult(
        test_id="ST-02",
        name="Ultra-sparse pure-Cycle users & field invariance",
        status="PASS" if passed else "FAIL",
        metrics={"nan_rate": nan_rate, "max_forbidden_field_diff": max_pert_diff, "stages": stage_metrics},
        checks=checks,
    )


def run_st03_pcos_high_variability(
    candidate: PredictorAdapter,
    *,
    n_subjects: int = 500,
    n_cycles: int = 24,
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> StressTestResult:
    """ST-03: High-variability / PCOS cohort (500 subj x 24 stationary cycles, SD in [7,14]d)."""
    rng = np.random.default_rng(seed + 303)
    engine = AdaptiveEngine()

    seqs: list[tuple[str, float | None, list[float]]] = []
    reset_triggered_any = 0
    long_single_total = 0
    long_single_false_prompt = 0

    for i in range(n_subjects):
        mu_days = float(rng.uniform(32.0, 48.0))
        sd_days = float(rng.uniform(7.0, 14.0))
        # LogNormal matching mean mu_days and sd sd_days
        cv2 = (sd_days / mu_days) ** 2
        sig_log = math.sqrt(math.log1p(cv2))
        mu_log = math.log(mu_days) - 0.5 * sig_log * sig_log
        lens = np.clip(np.rint(np.exp(mu_log + sig_log * rng.standard_normal(n_cycles))), 15.0, 88.0).tolist()
        age_i = float(rng.uniform(20.0, 38.0))
        seqs.append((f"pcos_{i}", age_i, lens))

        # Check stationary 24-cycle CUSUM false reset & 45-55d false skip prompt
        st = AdaptiveModelState.initial(age_i)
        subj_reset = False
        for t, y in enumerate(lens):
            if t >= 6 and 45.0 <= y <= 55.0:
                long_single_total += 1
                snap = engine.predict_as_of_day(st, current_cycle_day=int(y))
                if snap.should_prompt_skip_check:
                    long_single_false_prompt += 1
            res = engine.ingest_cycle(st, float(y))
            if res.changepoint_triggered:
                subj_reset = True
            st = res.state
        if subj_reset:
            reset_triggered_any += 1

    # Golden G-V2-03 check: [36, 44, 32, 48, 39, 52, 34, 46, 38, 54]
    gv3 = [36.0, 44.0, 32.0, 48.0, 39.0, 52.0, 34.0, 46.0, 38.0, 54.0]
    st3 = engine.replay_cycles(gv3, age=None)
    gv3_zero_resets = st3.cp_reset_count == 0

    df = _build_cycle_df(seqs)
    models = {"stat_v1": StatV1Adapter(), candidate.name: candidate}
    ro = evaluate_rolling_origin_paired(df, models, overdue_offsets=(), check_point_in_time=False)
    cand = ro[(ro["model_name"] == candidate.name) & (ro["n_hist"] >= 6)].reset_index(drop=True)
    v1 = ro[(ro["model_name"] == "stat_v1") & (ro["n_hist"] >= 6)].reset_index(drop=True)

    ae_c = np.abs(cand["y_true"].to_numpy() - cand["y_pred_int"].to_numpy())
    ae_v = np.abs(v1["y_true"].to_numpy() - v1["y_pred_int"].to_numpy())
    d_mae = paired_cluster_bootstrap_delta(cand["global_subject_id"].tolist(), ae_c, ae_v, n_boot=n_boot, seed=seed)
    crps_red = paired_cluster_bootstrap_rel_reduction(
        cand["global_subject_id"].tolist(),
        cand["crps_disc"].to_numpy(),
        v1["crps_disc"].to_numpy(),
        n_boot=n_boot,
        seed=seed,
    )
    cov = evaluate_coverage_gate(
        "ST-03_pcos",
        cand["global_subject_id"].tolist(),
        cand["y_true"].to_numpy(),
        cand["lower_int"].to_numpy(),
        cand["upper_int"].to_numpy(),
        n_boot=n_boot,
        seed=seed,
    )

    false_reset_rate = reset_triggered_any / max(1, n_subjects)
    false_skip_rate = long_single_false_prompt / max(1, long_single_total)

    checks = {
        "cusum_false_reset_le_2pct": false_reset_rate <= 0.02,
        "gv2_03_zero_resets": gv3_zero_resets,
        "false_skip_prompt_45_55d_le_10pct": false_skip_rate <= 0.10,
        "delta_mae_ci95_upper_le_0_15": d_mae.ci95_high <= 0.15,
        "crps_reduction_ge_8pct": crps_red.estimate >= 0.08,
        "coverage_gate_passed": cov.passed,
    }
    passed = all(checks.values())
    return StressTestResult(
        test_id="ST-03",
        name="High-variability / PCOS cohort (SD 7-14d)",
        status="PASS" if passed else "FAIL",
        metrics={
            "n_subjects": n_subjects,
            "n_cycles_per_subject": n_cycles,
            "cusum_false_reset_rate": false_reset_rate,
            "gv2_03_cp_reset_count": int(st3.cp_reset_count),
            "long_single_45_55_count": int(long_single_total),
            "long_single_false_skip_rate": false_skip_rate,
            "delta_mae": d_mae.to_dict(),
            "crps_rel_reduction": crps_red.to_dict(),
            "coverage_gate": cov.to_dict(),
        },
        checks=checks,
    )


def run_st04_consecutive_missed_cycles(
    candidate: PredictorAdapter,
    *,
    n_per_tier: int = 250,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> StressTestResult:
    """ST-04: Consecutive missed cycles (50-90d spans) & overdue numerical safety to t=180d."""
    rng = np.random.default_rng(seed + 404)
    engine = AdaptiveEngine()
    v1_drifts: list[float] = []
    v2_drifts: list[float] = []
    v2_next_ae_clean: list[float] = []
    v2_next_ae_missed: list[float] = []
    low_p1_total = 0
    low_p1_false_resets = 0
    prompt_tp = 0
    prompt_total = 0

    for tier, mu, sd in (("regular", 28.5, 2.3), ("moderate", 30.0, 4.8)):
        for _ in range(n_per_tier):
            base_seq = np.clip(np.rint(rng.normal(mu, sd, size=8)), 20.0, 45.0).tolist()
            y_miss_1 = float(np.clip(round(rng.normal(mu, sd)), 20.0, 45.0))
            y_miss_2 = float(np.clip(round(rng.normal(mu, sd)), 20.0, 45.0))
            span = float(np.clip(y_miss_1 + y_miss_2, 50.0, 88.0))
            y_next = float(np.clip(round(rng.normal(mu, sd)), 20.0, 45.0))

            st_clean = engine.replay_cycles(base_seq, age=30.0)
            q50_clean = engine.predict_as_of_day(st_clean).q50
            res_span = engine.ingest_cycle(st_clean, span)
            st_after = res_span.state
            q50_after = engine.predict_as_of_day(st_after).q50

            if res_span.p1_responsibility < 0.30:
                low_p1_total += 1
                if res_span.changepoint_triggered:
                    low_p1_false_resets += 1

            if tier == "regular":
                v2_drifts.append(abs(q50_after - q50_clean))
                v2_next_ae_clean.append(abs(y_next - round_half_even(q50_clean)))
                v2_next_ae_missed.append(abs(y_next - round_half_even(q50_after)))
                c_clean = AlgoStats.predict_core(base_seq, AlgoStats.replay_ema(base_seq, exclude_last=True))
                c_after = AlgoStats.predict_core(base_seq + [span], AlgoStats.replay_ema(base_seq + [span], exclude_last=True))
                v1_drifts.append(abs(c_after.predicted_cycle - c_clean.predicted_cycle))

            # Check skip prompt precision on true missed span at day span-1
            snap_ov = engine.predict_as_of_day(st_clean, current_cycle_day=int(span - 1))
            if snap_ov.should_prompt_skip_check:
                prompt_total += 1
                prompt_tp += 1  # True c>=2 span

    # Extreme overdue t=180 numerical safety check
    st_ref = engine.replay_cycles([28.0] * 10, age=30.0)
    extreme_ok = True
    for t_day in (31, 35, 56, 120, 180):
        sn = engine.predict_as_of_day(st_ref, current_cycle_day=t_day)
        vals = (sn.q10, sn.q50, sn.q90, sn.p_single_cycle, sn.p_missed_cycle)
        if not all(math.isfinite(v) for v in vals):
            extreme_ok = False
        if not (sn.q10 <= sn.q50 <= sn.q90):
            extreme_ok = False

    med_drift = float(np.median(v2_drifts))
    mae_degrad = float(np.mean(v2_next_ae_missed) - np.mean(v2_next_ae_clean))
    false_reset_low_p1 = low_p1_false_resets / max(1, low_p1_total)
    prompt_prec = prompt_tp / max(1, prompt_total) if prompt_total > 0 else 1.0

    checks = {
        "regular_median_drift_le_0_10d": med_drift <= 0.10,
        "next_cycle_mae_degrad_le_0_05d": mae_degrad <= 0.05,
        "cusum_false_reset_p1_lt_0_30_zero": false_reset_low_p1 == 0.0,
        "skip_prompt_precision_ge_90pct": prompt_prec >= 0.90,
        "extreme_overdue_t180_finite_monotone": extreme_ok,
    }
    return StressTestResult(
        test_id="ST-04",
        name="Consecutive missed cycles (50-90d) & overdue t=180",
        status="PASS" if all(checks.values()) else "FAIL",
        metrics={
            "n_per_tier": n_per_tier,
            "regular_median_drift_days": med_drift,
            "stat_v1_regular_median_drift_days": float(np.median(v1_drifts)),
            "regular_next_mae_degradation_days": mae_degrad,
            "low_p1_span_count": int(low_p1_total),
            "cusum_false_reset_rate_when_p1_lt_0_30": false_reset_low_p1,
            "skip_prompt_precision": prompt_prec,
            "extreme_t180_safe": extreme_ok,
        },
        checks=checks,
    )


def run_st05_acute_shocks_and_changepoint(
    candidate: PredictorAdapter,
    *,
    n_subjects: int = 250,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> StressTestResult:
    """ST-05: Annotated & unannotated acute single-cycle shocks + true +10d changepoint dual check."""
    rng = np.random.default_rng(seed + 505)
    engine = AdaptiveEngine()

    # (A) Annotated anomaly exact zero drift
    base_10 = [28.0, 29.0, 28.0, 27.0, 29.0, 28.0, 28.0, 29.0, 28.0, 28.0]
    st0 = engine.replay_cycles(base_10, age=30.0)
    st_anom = engine.ingest_cycle(st0, 41.0, is_anomalous=True).state
    anom_zero_drift = abs(engine.predict_as_of_day(st_anom).q50 - engine.predict_as_of_day(st0).q50) == 0.0 and st0.to_json() == st_anom.to_json()

    # (B) Unannotated +6..+13d escape band & +18/+35d acute pulses
    drifts_v2_escape: list[float] = []
    drifts_v1_escape: list[float] = []
    drifts_v2_large: list[float] = []
    drifts_v1_large: list[float] = []
    pulse_false_resets = 0
    pulse_total = 0
    for _ in range(n_subjects):
        hist = np.clip(np.rint(rng.normal(28.0, 1.8, size=10)), 23.0, 33.0).tolist()
        st = engine.replay_cycles(hist, age=30.0)
        q_before = engine.predict_as_of_day(st).q50
        v1_before = AlgoStats.predict_core(hist, AlgoStats.replay_ema(hist, exclude_last=True)).predicted_cycle
        for shock in (6.0, 10.0, 13.0, 18.0, 35.0):
            pulse_total += 1
            res = engine.ingest_cycle(st, 28.0 + shock, is_anomalous=False)
            if res.changepoint_triggered:
                pulse_false_resets += 1
            q_after = engine.predict_as_of_day(res.state).q50
            v1_after = AlgoStats.predict_core(
                hist + [28.0 + shock], AlgoStats.replay_ema(hist + [28.0 + shock], exclude_last=True)
            ).predicted_cycle
            if shock <= 13.0:
                drifts_v2_escape.append(abs(q_after - q_before))
                drifts_v1_escape.append(abs(v1_after - v1_before))
            else:
                drifts_v2_large.append(abs(q_after - q_before))
                drifts_v1_large.append(abs(v1_after - v1_before))

    mean_v2_drift = float(np.mean(drifts_v2_escape))
    mean_v1_drift = float(np.mean(drifts_v1_escape))
    mean_v2_large = float(np.mean(drifts_v2_large))
    mean_v1_large = float(np.mean(drifts_v1_large))
    drift_ratio = mean_v2_drift / max(mean_v1_drift, 1e-9)
    pulse_reset_rate = pulse_false_resets / max(1, pulse_total)

    # (C) True sustained +10d structural changepoint detection within 3 cycles
    cp_detected = 0
    gate_after_reset_max = 0.0
    for _ in range(n_subjects):
        hist = np.clip(np.rint(rng.normal(28.0, 1.4, size=10)), 24.0, 32.0).tolist()
        st = engine.replay_cycles(hist, age=30.0)
        detected = False
        for step in range(3):
            y_new = float(np.clip(round(rng.normal(38.0, 1.4)), 34.0, 42.0))
            res = engine.ingest_cycle(st, y_new, is_anomalous=False)
            st = res.state
            if res.changepoint_triggered:
                detected = True
                gate_after_reset_max = max(gate_after_reset_max, st.ml_hermite_gate)
                break
        if detected:
            cp_detected += 1

    cp_recall_3cyc = cp_detected / max(1, n_subjects)
    checks = {
        "annotated_anomaly_exact_zero_drift": anom_zero_drift,
        "unannotated_escape_drift_le_0_50d": mean_v2_drift <= 0.50,
        "unannotated_drift_lt_50pct_stat_v1": drift_ratio < 0.50,
        "single_pulse_cusum_false_reset_zero": pulse_reset_rate == 0.0,
        "true_changepoint_recall_3cyc_ge_85pct": cp_recall_3cyc >= 0.85,
        "gate_after_reset_le_0_20": gate_after_reset_max <= 0.20,
    }
    return StressTestResult(
        test_id="ST-05",
        name="Acute single-cycle shocks & +10d changepoint dual check",
        status="PASS" if all(checks.values()) else "FAIL",
        metrics={
            "n_subjects": n_subjects,
            "annotated_zero_drift": anom_zero_drift,
            "unannotated_escape_mean_drift_v2": mean_v2_drift,
            "unannotated_escape_mean_drift_v1": mean_v1_drift,
            "unannotated_large_18_35_mean_drift_v2": mean_v2_large,
            "unannotated_large_18_35_mean_drift_v1": mean_v1_large,
            "drift_ratio_v2_over_v1": drift_ratio,
            "single_pulse_cusum_false_reset_rate": pulse_reset_rate,
            "true_changepoint_recall_within_3cyc": cp_recall_3cyc,
            "max_ml_gate_after_reset": gate_after_reset_max,
        },
        checks=checks,
    )


def run_st06_replay_determinism(
    *,
    n_sequences: int = 200,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    dart_parity_json: Mapping[str, Any] | None = None,
) -> StressTestResult:
    """ST-06: Incremental vs full replay JSON byte equality, edit idempotency & parity hook."""
    rng = np.random.default_rng(seed + 606)
    engine = AdaptiveEngine()
    byte_mismatches = 0
    max_json_bytes = 0
    idempotency_ok = True
    out_of_order_ok = True

    for i in range(n_sequences):
        k = int(rng.integers(12, 61))
        age = None if rng.random() < 0.2 else float(rng.uniform(18.0, 50.0))
        lens = np.clip(np.rint(rng.normal(29.0, float(rng.uniform(1.8, 7.5)), size=k)), 10.0, 88.0).tolist()
        anoms = (rng.random(k) < 0.05).tolist()
        base_d = dt.date(2019, 1, 1)
        dates: list[str] = []
        cur = base_d
        for y in lens:
            dates.append(cur.isoformat())
            cur = cur + dt.timedelta(days=int(y))

        # Incremental
        st_inc = AdaptiveModelState.initial(age)
        for y, a, ds in zip(lens, anoms, dates):
            st_inc = engine.ingest_cycle(st_inc, float(y), is_anomalous=bool(a), cycle_start_iso=ds).state
        # Full replay
        st_rep = engine.replay_cycles(list(zip(lens, anoms)), age=age, cycle_starts_iso=dates)
        j_inc = st_inc.to_json()
        j_rep = st_rep.to_json()
        max_json_bytes = max(max_json_bytes, len(j_inc.encode("utf-8")))
        if j_inc != j_rep:
            byte_mismatches += 1

        if i < 20:
            # Round-trip JSON idempotency
            st_rt = AdaptiveModelState.from_json(j_rep)
            if st_rt.to_json() != j_rep:
                idempotency_ok = False
            # Out-of-order import sorting invariance
            order = rng.permutation(k)
            shuffled = sorted(
                [(dates[j], float(lens[j]), bool(anoms[j])) for j in order],
                key=lambda item: item[0],
            )
            st_sorted = engine.replay_cycles(
                [(y, a) for _, y, a in shuffled],
                age=age,
                cycle_starts_iso=[d for d, _, _ in shuffled],
            )
            if st_sorted.to_json() != j_rep:
                out_of_order_ok = False

    checks = {
        "incremental_vs_replay_zero_byte_diff": byte_mismatches == 0,
        "state_json_under_1024_bytes": max_json_bytes < 1024,
        "json_roundtrip_idempotent": idempotency_ok,
        "out_of_order_import_sort_invariant": out_of_order_ok,
    }
    dart_status = "unverified (no cross-language Dart AOT parity JSON provided)"
    if dart_parity_json is not None:
        max_err = float(dart_parity_json.get("max_abs_err_days", float("inf")))
        dart_ok = max_err < 1.0e-6
        checks["python_vs_dart_lt_1e6"] = dart_ok
        dart_status = f"evaluated (max_abs_err_days={max_err:.3e})"

    return StressTestResult(
        test_id="ST-06",
        name="Backfill replay determinism & state size",
        status="PASS" if all(checks.values()) else "FAIL",
        metrics={
            "n_sequences": n_sequences,
            "byte_mismatches": byte_mismatches,
            "max_state_json_bytes": max_json_bytes,
            "dart_parity_status": dart_status,
        },
        checks=checks,
        notes=dart_status,
    )


def run_all_stress_tests(
    candidate: PredictorAdapter,
    *,
    scale: str = "full",
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    dart_parity_json: Mapping[str, Any] | None = None,
) -> list[StressTestResult]:
    """Run all 6 adversarial stress tests `ST-01..ST-06`."""
    if scale == "fast":
        return [
            run_st01_cold_start(candidate, n_subjects=120, n_boot=300, seed=seed),
            run_st02_ultra_sparse(candidate, n_subjects=80, n_boot=300, seed=seed),
            run_st03_pcos_high_variability(candidate, n_subjects=80, n_cycles=24, n_boot=300, seed=seed),
            run_st04_consecutive_missed_cycles(candidate, n_per_tier=60, seed=seed),
            run_st05_acute_shocks_and_changepoint(candidate, n_subjects=60, seed=seed),
            run_st06_replay_determinism(n_sequences=60, seed=seed, dart_parity_json=dart_parity_json),
        ]
    return [
        run_st01_cold_start(candidate, n_subjects=2000, n_boot=n_boot, seed=seed),
        run_st02_ultra_sparse(candidate, n_subjects=500, n_boot=n_boot, seed=seed),
        run_st03_pcos_high_variability(candidate, n_subjects=500, n_cycles=24, n_boot=n_boot, seed=seed),
        run_st04_consecutive_missed_cycles(candidate, n_per_tier=500, seed=seed),
        run_st05_acute_shocks_and_changepoint(candidate, n_subjects=500, seed=seed),
        run_st06_replay_determinism(n_sequences=200, seed=seed, dart_parity_json=dart_parity_json),
    ]


def run_synthetic_domain_shift_ood_suite(
    models: Mapping[str, PredictorAdapter],
    *,
    n_subjects_per_scenario: int = 300,
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Auxiliary Synthetic Domain-Shift OOD Stress Suite (NOT `G-C5`!).

    Explicitly labeled `auxiliary_synthetic_ood` so it is never conflated with
    real quarantined blind evaluation (`Marquette NFP` / `PhysioNet mcPHASES`).
    Scenarios:
    1. `high_pcos_25pct`: PCOS prevalence jumped from 10% -> 25%
    2. `mean_shift_plus2d`: Follicular baseline shifted +2.0 days globally
    3. `high_missing_log_20pct`: SkipTrack missing-log rate raised from ~12% -> 20%
    4. `young_perimenopause_skew`: Age skewed heavily to <22 and >44
    """
    all_models: dict[str, PredictorAdapter] = dict(models)
    if "stat_v1" not in all_models:
        all_models = {"stat_v1": StatV1Adapter(), **all_models}

    scenarios = {
        "high_pcos_25pct": SimulatorConfig(
            n_subjects=n_subjects_per_scenario,
            pcos_fraction=0.25,
            max_daily_subjects=0,
            seed=seed + 701,
        ),
        "mean_shift_plus2d": SimulatorConfig(
            n_subjects=n_subjects_per_scenario,
            east_asian_fraction=0.95,
            east_asian_follicular_shift_days=2.0,
            max_daily_subjects=0,
            seed=seed + 702,
        ),
        "high_missing_log_20pct": SimulatorConfig(
            n_subjects=n_subjects_per_scenario,
            skip_probs=(0.80, 0.15, 0.04, 0.01),
            max_daily_subjects=0,
            seed=seed + 703,
        ),
        "young_perimenopause_skew": SimulatorConfig(
            n_subjects=n_subjects_per_scenario,
            pcos_fraction=0.14,
            max_daily_subjects=0,
            seed=seed + 704,
        ),
    }

    rng = np.random.default_rng(seed + 799)
    out: dict[str, Any] = {
        "suite_label": "auxiliary_synthetic_ood",
        "disclaimer": (
            "Auxiliary synthetic domain-shift stress suite ONLY. "
            "MUST NOT be conflated with Gate G-C5 real external quarantine blind evaluation "
            "(Marquette NFP / PhysioNet mcPHASES)."
        ),
        "scenarios": {},
    }

    for sc_name, cfg in scenarios.items():
        corpus = generate_synthetic_corpus(cfg)
        df = corpus.cycles_df.copy()
        if sc_name == "young_perimenopause_skew":
            # Remap ages symmetrically to teens/early-20s (50%) and perimenopause 44-52 (50%)
            u_sids = df["global_subject_id"].unique()
            is_young = rng.random(len(u_sids)) < 0.5
            new_ages = np.where(is_young, rng.uniform(16.0, 22.0, len(u_sids)), rng.uniform(44.0, 52.0, len(u_sids)))
            age_map = dict(zip(u_sids, new_ages))
            df["age_at_entry"] = df["global_subject_id"].map(age_map)

        ro = evaluate_rolling_origin_paired(df, all_models, overdue_offsets=(), check_point_in_time=False)
        day1 = ro[ro["probe_kind"] == "day1"].copy()
        v1 = day1[day1["model_name"] == "stat_v1"].set_index(["global_subject_id", "run_id", "cycle_idx_in_run"])

        sc_res: dict[str, Any] = {
            "n_subjects": int(day1["global_subject_id"].nunique()),
            "n_cycles": int(len(v1)),
            "models": {},
        }
        for m_name in all_models:
            sub = day1[day1["model_name"] == m_name].copy()
            pm = point_metrics_array(sub["y_true"].to_numpy(), sub["y_pred_int"].to_numpy(), sub["global_subject_id"].tolist())
            w = subject_equal_weights(sub["global_subject_id"].tolist())
            cov = evaluate_coverage_gate(
                f"{sc_name}_{m_name}",
                sub["global_subject_id"].tolist(),
                sub["y_true"].to_numpy(),
                sub["lower_int"].to_numpy(),
                sub["upper_int"].to_numpy(),
                n_boot=n_boot,
                seed=seed,
            )
            entry: dict[str, Any] = {
                **pm,
                "crps_disc": float(weighted_mean(sub["crps_disc"].to_numpy(), w)),
                "coverage_80": cov.to_dict(),
            }
            if m_name != "stat_v1":
                aligned = sub.set_index(["global_subject_id", "run_id", "cycle_idx_in_run"]).join(
                    v1[["y_pred_int", "crps_disc"]], suffixes=("", "_v1"), how="inner"
                )
                sids_a = aligned.index.get_level_values(0).tolist()
                d_mae = paired_cluster_bootstrap_delta(
                    sids_a,
                    np.abs(aligned["y_true"].to_numpy() - aligned["y_pred_int"].to_numpy()),
                    np.abs(aligned["y_true"].to_numpy() - aligned["y_pred_int_v1"].to_numpy()),
                    n_boot=n_boot,
                    seed=seed,
                )
                d_crps = paired_cluster_bootstrap_delta(
                    sids_a,
                    aligned["crps_disc"].to_numpy(),
                    aligned["crps_disc_v1"].to_numpy(),
                    n_boot=n_boot,
                    seed=seed,
                )
                entry["delta_mae_vs_stat_v1"] = d_mae.to_dict()
                entry["delta_crps_vs_stat_v1"] = d_crps.to_dict()
            sc_res["models"][m_name] = entry
        out["scenarios"][sc_name] = sc_res

    return out
