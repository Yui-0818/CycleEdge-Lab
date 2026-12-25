# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Multi-Modal Leakage & Integrity CI Guards for PeriodIQ ML v2.0.0 / App v4.1.0.

Asserts:
1. Zero subject overlap across Train / Val / Cal / Test splits.
2. Zero subject overlap with real Utah (`coding/data/processed/utah_clean.parquet`).
3. Strict point-in-time causality for ALL 6 new zero-hardware signals:
   - S1 (`OnboardingPrior`): constant entry prior, never leaks future cycles.
   - #1 (`disruptor_flags`): `recent_disruptor_rate` depends strictly on completed prior cycles `[:t-1]`;
     current cycle disruptor is hidden on `day1` probes.
   - #3 (`weight_logs` -> `weight.delta_90d_pct`): future weight logs strictly after `reference_date`
     never leak into `delta_90d_pct`.
   - #4 (`tz_shift_hours`): future timezone jumps strictly after `reference_date` never leak.
   - #5 (`cervical_mucus` -> `mucus_peak_cd`): future mucus peaks (and unconfirmed peaks whose
     post-peak transition occurs after `reference_date`) never leak.
   - #6 (`ppg_rhr_bpm` -> `ppg_rhr_luteal_delta`): future PPG readings strictly after `reference_date`
     never leak, and low-SQI (`sqi < 0.75`) readings are strictly rejected.
4. Height & BMI (and latent truth columns) are strictly absent from ALL client-visible tables
   and benchmark suites.
5. Clean Modality-Dropout coverage (`>= 30%` skeleton-only rows + all 6 optional signals both
   present and dropped) and exact 8 held-out benchmark suites (`M0..M7`) matching `feature_schema_v2.yaml`.
6. Physical isolation: multi-modal synthetic corpora are strictly separate from `processed/` and
   100% tagged `is_synthetic == True`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from periodiq_ml.contracts.schema_v2 import (
    FEATURE_KEYS_V2,
    MODALITY_BIT_DISRUPTOR,
    MODALITY_BIT_MUCUS,
    MODALITY_BIT_PPG_RHR,
    MODALITY_BIT_S1_ONBOARDING,
    MODALITY_BIT_TIMEZONE,
    MODALITY_BIT_WEIGHT_DELTA,
    PPG_SQI_MIN_ACCEPTED,
)
from periodiq_ml.data.multimodal_synthetic_sim import (
    BENCHMARK_SUITE_NAMES,
    FEATURE_COLS_V2,
    FORBIDDEN_MULTIMODAL_CLIENT_COLUMNS,
    MultiModalSimConfig,
    compute_causal_ppg_luteal_delta,
    compute_causal_recent_disruptor_rate,
    compute_causal_tz_shift_hours,
    compute_causal_weight_delta_90d_pct,
    detect_causal_mucus_peak_cd,
    generate_multimodal_corpus,
)

MM_DIR = Path(__file__).resolve().parents[1] / "data" / "multimodal_sim"
UTAH_PARQUET = Path(__file__).resolve().parents[1] / "data" / "processed" / "utah_clean.parquet"


@pytest.fixture(scope="module")
def mm_artifacts() -> dict[str, object]:
    """Load generated `coding/data/multimodal_sim/` if present, else build a small fixture."""
    req = (
        "profiles.parquet",
        "cycles.parquet",
        "weight_logs.parquet",
        "tz_events.parquet",
        "mucus_daily.parquet",
        "ppg_daily.parquet",
        "snapshots_all.parquet",
        "train_modality_dropout.parquet",
        "split_manifest_v2.json",
    )
    if all((MM_DIR / name).exists() for name in req) and all(
        (MM_DIR / "benchmarks" / f"{b}.parquet").exists() for b in BENCHMARK_SUITE_NAMES
    ):
        return {
            "from_disk": True,
            "profiles": pd.read_parquet(MM_DIR / "profiles.parquet"),
            "cycles": pd.read_parquet(MM_DIR / "cycles.parquet"),
            "weight_logs": pd.read_parquet(MM_DIR / "weight_logs.parquet"),
            "tz_events": pd.read_parquet(MM_DIR / "tz_events.parquet"),
            "mucus_daily": pd.read_parquet(MM_DIR / "mucus_daily.parquet"),
            "ppg_daily": pd.read_parquet(MM_DIR / "ppg_daily.parquet"),
            "snapshots": pd.read_parquet(MM_DIR / "snapshots_all.parquet"),
            "train_dropout": pd.read_parquet(MM_DIR / "train_modality_dropout.parquet"),
            "benchmarks": {
                b: pd.read_parquet(MM_DIR / "benchmarks" / f"{b}.parquet")
                for b in BENCHMARK_SUITE_NAMES
            },
            "manifest": json.loads((MM_DIR / "split_manifest_v2.json").read_text(encoding="utf-8")),
        }

    corpus = generate_multimodal_corpus(
        MultiModalSimConfig(n_train=60, n_val=20, n_cal=20, n_test=30, seed=42)
    )
    return {
        "from_disk": False,
        "profiles": corpus.profiles_df,
        "cycles": corpus.cycles_df,
        "weight_logs": corpus.weight_logs_df,
        "tz_events": corpus.tz_events_df,
        "mucus_daily": corpus.mucus_daily_df,
        "ppg_daily": corpus.ppg_daily_df,
        "snapshots": corpus.snapshots_df,
        "train_dropout": corpus.train_modality_dropout_df,
        "benchmarks": corpus.benchmarks,
        "manifest": None,
    }


def test_schema_v2_alignment() -> None:
    assert len(FEATURE_COLS_V2) == 14
    assert len(FEATURE_KEYS_V2) == 14
    assert FEATURE_KEYS_V2[0] == "stat.lag1_dev"
    assert FEATURE_KEYS_V2[7] == "profile.self_regularity_code"
    assert FEATURE_KEYS_V2[13] == "signal.active_modality_mask"


def test_guard_zero_subject_overlap_internal_and_utah(mm_artifacts: dict[str, object]) -> None:
    profiles: pd.DataFrame = mm_artifacts["profiles"]  # type: ignore[assignment]
    sets = {
        s: set(profiles.loc[profiles["split"] == s, "global_subject_id"].astype(str))
        for s in ("train", "val", "cal", "test")
    }
    names = list(sets.keys())
    for i, a in enumerate(names):
        assert len(sets[a]) > 0, f"Split {a} is empty"
        for b in names[i + 1 :]:
            assert sets[a].isdisjoint(sets[b]), f"Subject overlap between {a} and {b}"

    all_mm = set().union(*sets.values())
    if mm_artifacts["from_disk"]:
        assert len(sets["train"]) == 10000
        assert len(sets["val"]) == 1500
        assert len(sets["cal"]) == 1500
        assert len(sets["test"]) == 3000

    if UTAH_PARQUET.exists():
        utah_sids = set(
            pd.read_parquet(UTAH_PARQUET, columns=["global_subject_id"])["global_subject_id"].astype(str)
        )
        assert all_mm.isdisjoint(utah_sids), "Multi-modal synthetic IDs overlapped with real Utah!"


def test_guard_strict_point_in_time_causality_unit_all_6_signals() -> None:
    # #1 Disruptor rate: uses only prior cycles slice
    assert np.isnan(compute_causal_recent_disruptor_rate(np.array([], dtype=np.int32)))
    assert compute_causal_recent_disruptor_rate(np.array([0, 1, 0, 2], dtype=np.int32), window=4) == pytest.approx(0.5)

    # #3 Weight delta: future weight spike at day 105 MUST NOT leak into ref_day=100
    w_days = np.array([20, 80, 105], dtype=np.int32)
    w_vals = np.array([60.0, 60.0, 72.0], dtype=np.float64)
    assert compute_causal_weight_delta_90d_pct(w_days, w_vals, ref_day=100) == pytest.approx(0.0)
    assert compute_causal_weight_delta_90d_pct(w_days, w_vals, ref_day=105) == pytest.approx(0.20)
    # Single log inside 90d window -> NaN
    assert np.isnan(compute_causal_weight_delta_90d_pct(np.array([80]), np.array([60.0]), ref_day=100))

    # #4 Timezone shift: future jump at day 15 MUST NOT leak into ref_day=10; returns abs [0, 14]
    tz_days = np.array([5, 15], dtype=np.int32)
    tz_hrs = np.array([-4.5, 9.0], dtype=np.float64)
    assert np.isnan(compute_causal_tz_shift_hours(tz_days, tz_hrs, cycle_start_day=1, ref_day=3))
    assert compute_causal_tz_shift_hours(tz_days, tz_hrs, cycle_start_day=1, ref_day=10) == pytest.approx(4.5)
    assert compute_causal_tz_shift_hours(tz_days, tz_hrs, cycle_start_day=1, ref_day=20) == pytest.approx(9.0)

    # #5 Cervical mucus Peak Day: MUST NOT leak before post-peak dry/sticky transition <= ref_cd
    mu_cds = np.array([10, 11, 12, 13, 14, 15], dtype=np.int32)
    mu_labs = np.array([0, 1, 2, 2, 0, 0], dtype=np.int8)  # Peak on CD 13, confirmed on CD 14
    assert np.isnan(detect_causal_mucus_peak_cd(mu_cds, mu_labs, ref_cd=12))
    assert np.isnan(detect_causal_mucus_peak_cd(mu_cds, mu_labs, ref_cd=13))
    assert detect_causal_mucus_peak_cd(mu_cds, mu_labs, ref_cd=14) == pytest.approx(13.0)

    # #6 PPG RHR luteal delta: future elevated readings MUST NOT leak, and sqi < 0.75 rejected
    p_cds = np.array([1, 2, 3, 4, 5, 14, 15, 16], dtype=np.int32)
    p_bpms = np.array([60.0, 60.0, 60.0, 60.0, 60.0, 63.0, 63.0, 63.0], dtype=np.float64)
    p_sqis = np.array([0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90], dtype=np.float64)
    assert np.isnan(compute_causal_ppg_luteal_delta(p_cds, p_bpms, p_sqis, ref_cd=15))
    assert compute_causal_ppg_luteal_delta(p_cds, p_bpms, p_sqis, ref_cd=16) == pytest.approx(3.0)
    # Low-SQI corruption on CD 15 MUST break the consecutive elevated run -> NaN
    p_sqis_bad = p_sqis.copy()
    p_sqis_bad[6] = 0.60
    assert np.isnan(compute_causal_ppg_luteal_delta(p_cds, p_bpms, p_sqis_bad, ref_cd=16))


def test_guard_snapshot_temporal_monotonicity_all_signals(mm_artifacts: dict[str, object]) -> None:
    snaps: pd.DataFrame = mm_artifacts["snapshots"]  # type: ignore[assignment]
    assert len(snaps) > 0
    ref = pd.to_datetime(snaps["reference_date"])

    # Weight timestamps strictly <= reference_date
    wt_ts = pd.to_datetime(snaps["max_feat_weight_date"])
    vm = wt_ts.notna()
    assert (wt_ts[vm] <= ref[vm]).all(), "Future weight log leaked!"

    # Timezone timestamps strictly <= reference_date
    tz_ts = pd.to_datetime(snaps["max_feat_tz_date"])
    tm = tz_ts.notna()
    assert (tz_ts[tm] <= ref[tm]).all(), "Future timezone jump leaked!"

    # Mucus & PPG cycle days strictly <= reference_cd
    mu_cd = snaps["max_feat_mucus_cd"]
    mm = mu_cd.notna()
    assert (mu_cd[mm] <= snaps.loc[mm, "reference_cd"]).all(), "Future mucus observation leaked!"

    ppg_cd = snaps["max_feat_ppg_cd"]
    pm = ppg_cd.notna()
    assert (ppg_cd[pm] <= snaps.loc[pm, "reference_cd"]).all(), "Future PPG reading leaked!"

    # Day 1 probes MUST NEVER leak intra-cycle #1 flag, #5 mucus peak, or #6 PPG luteal delta
    day1 = snaps.loc[snaps["probe_kind"] == "day1"]
    assert len(day1) > 0
    assert (day1["cur_disruptor_flags"] == 0).all()
    assert day1["feat_mucus_peak_cd"].isna().all()
    assert day1["feat_ppg_rhr_luteal_delta"].isna().all()

    # Check feature value domain ranges align with feature_schema_v2.yaml
    tz_ok = snaps["feat_tz_shift_hours"].dropna()
    if len(tz_ok):
        assert ((tz_ok >= 0.0) & (tz_ok <= 14.0)).all()
    wt_ok = snaps["feat_weight_delta_90d_pct"].dropna()
    if len(wt_ok):
        assert ((wt_ok >= -0.30) & (wt_ok <= 0.30)).all()
    mu_ok = snaps["feat_mucus_peak_cd"].dropna()
    if len(mu_ok):
        assert ((mu_ok >= 7.0) & (mu_ok <= 45.0)).all()

    # PPG accepted flag strictly respects SQI >= 0.75
    ppg_df: pd.DataFrame = mm_artifacts["ppg_daily"]  # type: ignore[assignment]
    if len(ppg_df):
        assert (ppg_df.loc[ppg_df["accepted"], "sqi"] >= PPG_SQI_MIN_ACCEPTED).all()
        assert (~ppg_df.loc[ppg_df["sqi"] < PPG_SQI_MIN_ACCEPTED, "accepted"]).all()


def test_guard_height_bmi_and_latent_strictly_absent(mm_artifacts: dict[str, object]) -> None:
    tables_to_check: list[tuple[str, pd.DataFrame]] = [
        ("profiles", mm_artifacts["profiles"]),  # type: ignore[list-item]
        ("cycles", mm_artifacts["cycles"]),  # type: ignore[list-item]
        ("weight_logs", mm_artifacts["weight_logs"]),  # type: ignore[list-item]
        ("tz_events", mm_artifacts["tz_events"]),  # type: ignore[list-item]
        ("mucus_daily", mm_artifacts["mucus_daily"]),  # type: ignore[list-item]
        ("ppg_daily", mm_artifacts["ppg_daily"]),  # type: ignore[list-item]
        ("snapshots", mm_artifacts["snapshots"]),  # type: ignore[list-item]
        ("train_dropout", mm_artifacts["train_dropout"]),  # type: ignore[list-item]
    ]
    benchmarks: dict[str, pd.DataFrame] = mm_artifacts["benchmarks"]  # type: ignore[assignment]
    for bname, bdf in benchmarks.items():
        tables_to_check.append((f"benchmark:{bname}", bdf))

    for tname, df in tables_to_check:
        bad = set(df.columns).intersection(FORBIDDEN_MULTIMODAL_CLIENT_COLUMNS)
        assert not bad, f"Forbidden height/BMI/latent columns in {tname}: {sorted(bad)}"
        if "is_synthetic" in df.columns:
            assert (df["is_synthetic"] == True).all(), f"Non-synthetic row found in {tname}"  # noqa: E712

    # weight_logs strictly exports ONLY subject id, recorded_date, weight_kg
    wt_df: pd.DataFrame = mm_artifacts["weight_logs"]  # type: ignore[assignment]
    assert set(wt_df.columns) == {"global_subject_id", "recorded_date", "weight_kg"}


def test_guard_modality_dropout_and_8_benchmarks(mm_artifacts: dict[str, object]) -> None:
    td: pd.DataFrame = mm_artifacts["train_dropout"]  # type: ignore[assignment]
    assert len(td) > 0
    assert (td["split"] == "train").all(), "Non-train row leaked into train_modality_dropout!"

    skel_frac = float((td["feat_active_modality_mask"] == 0.0).mean())
    assert skel_frac >= 0.30, f"Expected >=30% skeleton-only rows in Modality Dropout, got {skel_frac:.3%}"

    # Ensure every optional modality is sometimes present AND sometimes dropped
    for col in (
        "feat_self_regularity_code",
        "feat_recent_disruptor_rate",
        "feat_weight_delta_90d_pct",
        "feat_tz_shift_hours",
        "feat_mucus_peak_cd",
        "feat_ppg_rhr_luteal_delta",
    ):
        assert td[col].isna().any(), f"Modality {col} was never dropped!"
        if mm_artifacts["from_disk"]:
            assert td[col].notna().any(), f"Modality {col} was never present!"

    # Verify all 8 held-out missingness benchmark suites strictly use test subjects only
    benchmarks: dict[str, pd.DataFrame] = mm_artifacts["benchmarks"]  # type: ignore[assignment]
    profiles: pd.DataFrame = mm_artifacts["profiles"]  # type: ignore[assignment]
    test_sids = set(profiles.loc[profiles["split"] == "test", "global_subject_id"].astype(str))
    assert set(benchmarks.keys()) == set(BENCHMARK_SUITE_NAMES)

    for bname, bdf in benchmarks.items():
        assert (bdf["split"] == "test").all(), f"{bname} contains non-test rows!"
        assert set(bdf["global_subject_id"].astype(str)) == test_sids, f"{bname} missing test subjects!"

    # Verify exact single-modality isolation in M0..M6
    m0 = benchmarks["M0_skeleton_only"]
    assert (m0["feat_active_modality_mask"] == 0.0).all()
    assert m0[list(FEATURE_COLS_V2[7:13])].isna().all().all()

    for bname, bit, allowed_col in (
        ("M1_onboarding_only", MODALITY_BIT_S1_ONBOARDING, "feat_self_regularity_code"),
        ("M2_disruptor_only", MODALITY_BIT_DISRUPTOR, "feat_recent_disruptor_rate"),
        ("M3_weight_delta_only", MODALITY_BIT_WEIGHT_DELTA, "feat_weight_delta_90d_pct"),
        ("M4_timezone_only", MODALITY_BIT_TIMEZONE, "feat_tz_shift_hours"),
        ("M5_mucus_optin", MODALITY_BIT_MUCUS, "feat_mucus_peak_cd"),
        ("M6_ppg_rhr_optin", MODALITY_BIT_PPG_RHR, "feat_ppg_rhr_luteal_delta"),
    ):
        bdf = benchmarks[bname]
        other_cols = [c for c in FEATURE_COLS_V2[7:13] if c != allowed_col]
        assert bdf[other_cols].isna().all().all(), f"{bname} leaked other optional columns!"
        masks = bdf["feat_active_modality_mask"].astype(int)
        assert ((masks & ~bit) == 0).all(), f"{bname} set unexpected modality bits!"
