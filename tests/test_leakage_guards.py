# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""All 6 mandatory CI leakage guards + point-in-time parity tests.

From `01_blueprint_v1.md` §5.1 & `06_training_data_synth.md` §3.2:
1. Subject zero-intersection across Train / Val / Cal / Test.
2. Strict temporal monotonicity (`max_feat_completed_cycle_end_date <= reference_date`
   and `max_feat_daily_record_date <= reference_date`).
3. Ongoing period masking (`reference_date < raw_period_end` => `cur_period_days` is NaN).
4. Causal anomaly & forbidden columns (no `MeanCycleLength`, `Height`, `BMI`, etc.,
   and `is_anomalous_causal` depends strictly on `cycles[:t-1]`).
5. 100% real Val / Cal / Test (`is_synthetic == False`) and zero quarantine cohorts.
6. Within-subject Permutation Canary Test (shuffled target residuals inside each subject
   must NOT yield MAE significantly better than constant median baseline).
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from periodiq_ml.data.etl_cleanroom import (
    FORBIDDEN_COLUMNS,
    QUARANTINE_COHORTS,
    CleanRoomViolationError,
    assert_clean_schema,
)
from periodiq_ml.data.point_in_time import (
    CycleRecord,
    DailyObservation,
    PointInTimeContext,
    TimedSignalRecord,
    is_anomalous_causal,
    round_half_even,
)
from periodiq_ml.data.splits import build_subject_disjoint_split, expand_rolling_origin
from periodiq_ml.data.synthetic_sim import SimulatorConfig, generate_synthetic_corpus

DATA_PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def _load_or_build_fixture() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """Use real `coding/data/processed/` outputs if present, else build a small deterministic fixture."""
    req = (
        "train_real.parquet",
        "val_real.parquet",
        "cal_real.parquet",
        "test_real.parquet",
        "rolling_origin_real.parquet",
    )
    if all((DATA_PROCESSED / name).exists() for name in req):
        return (
            pd.read_parquet(DATA_PROCESSED / "train_real.parquet"),
            pd.read_parquet(DATA_PROCESSED / "val_real.parquet"),
            pd.read_parquet(DATA_PROCESSED / "cal_real.parquet"),
            pd.read_parquet(DATA_PROCESSED / "test_real.parquet"),
            pd.read_parquet(DATA_PROCESSED / "train_synthetic.parquet"),
            pd.read_parquet(DATA_PROCESSED / "rolling_origin_real.parquet"),
        )

    corpus = generate_synthetic_corpus(SimulatorConfig(n_subjects=80, seed=7))
    real_like = corpus.cycles_df.copy()
    real_like["is_synthetic"] = False
    real_like["cohort_id"] = "utah_fixture"
    split = build_subject_disjoint_split(real_like, seed=7)
    smap = {sid: k for k, s in split.subject_sets().items() for sid in s}
    ro = expand_rolling_origin(real_like, daily_df=corpus.daily_df, split_map=smap)
    return (
        real_like[real_like["global_subject_id"].isin(split.train_subjects)],
        real_like[real_like["global_subject_id"].isin(split.val_subjects)],
        real_like[real_like["global_subject_id"].isin(split.cal_subjects)],
        real_like[real_like["global_subject_id"].isin(split.test_subjects)],
        corpus.cycles_df,
        ro,
    )


def test_round_half_even_parity() -> None:
    assert round_half_even(27.5) == 28
    assert round_half_even(28.5) == 28
    assert round_half_even(29.5) == 30
    assert round_half_even(-0.0) == 0
    assert round_half_even(-2.5) == -2
    assert round_half_even(-3.5) == -4
    with pytest.raises(ValueError):
        round_half_even(float("nan"))
    with pytest.raises(ValueError):
        round_half_even(float("inf"))


def test_point_in_time_exact_truncation_semantics() -> None:
    ref = date(2025, 3, 10)
    c1 = CycleRecord(
        period_start=date(2025, 2, 1),
        period_end=date(2025, 2, 5),
        cycle_length=28.0,
        period_days=5,
        is_anomalous=True,
    )
    # Ongoing cycle crossing ref via both period_end and cycle_length (tie 27.5 -> 28 -> Apr 5)
    c2 = CycleRecord(
        period_start=date(2025, 3, 8),
        period_end=date(2025, 3, 12),
        cycle_length=27.5,
        period_days=5,
        is_anomalous=True,
    )
    # Future cycle
    c3 = CycleRecord(period_start=date(2025, 4, 5), period_end=date(2025, 4, 9), period_days=5)

    d_ok = DailyObservation(record_date=date(2025, 3, 10), pain_present=False, flow_level=4, mood_level=6)
    d_bad = DailyObservation(record_date=date(2025, 3, 11), pain_present=True, pain_level=5, flow_level=3, mood_level=5)

    s_keep = TimedSignalRecord(signal_date=date(2025, 3, 10), value=1.0)
    s_drop = TimedSignalRecord(signal_date=date(2025, 3, 11), value=2.0)

    ctx = PointInTimeContext(
        reference_date=ref,
        cycles=(c1, c2, c3),
        daily_records=(d_ok, d_bad),
        extra_signals={"mixed": (s_keep, s_drop), "future_only": (s_drop,)},
    )
    assert ctx.has_future_leakage() is True

    safe = ctx.as_of_reference_date()
    assert safe.has_future_leakage() is False
    assert safe.cycles is not None and len(safe.cycles) == 2
    assert safe.cycles[0] == c1
    assert safe.cycles[1].period_end is None
    assert safe.cycles[1].period_days is None
    assert safe.cycles[1].cycle_length is None
    assert safe.cycles[1].is_anomalous is False
    assert safe.daily_records == (d_ok,)
    assert safe.extra_signals == {"mixed": (s_keep,)}


def test_guard_1_subject_zero_intersection() -> None:
    train_r, val_r, cal_r, test_r, _, _ = _load_or_build_fixture()
    sets = {
        "train": set(train_r["global_subject_id"].astype(str)),
        "val": set(val_r["global_subject_id"].astype(str)),
        "cal": set(cal_r["global_subject_id"].astype(str)),
        "test": set(test_r["global_subject_id"].astype(str)),
    }
    names = list(sets.keys())
    for i, a in enumerate(names):
        assert len(sets[a]) > 0, f"Split {a} is empty"
        for b in names[i + 1 :]:
            assert sets[a].isdisjoint(sets[b]), f"Subject leak between {a} and {b}"


def test_guard_2_strict_temporal_monotonicity() -> None:
    _, _, _, _, _, ro = _load_or_build_fixture()
    assert len(ro) > 0
    ref = pd.to_datetime(ro["reference_date"])
    hist_end = pd.to_datetime(ro["max_feat_completed_cycle_end_date"])
    valid_h = hist_end.notna()
    assert (hist_end[valid_h] <= ref[valid_h]).all(), "Future completed cycle leaked!"

    daily_end = pd.to_datetime(ro["max_feat_daily_record_date"])
    valid_d = daily_end.notna()
    if valid_d.any():
        assert (daily_end[valid_d] <= ref[valid_d]).all(), "Future daily record leaked!"


def test_guard_3_ongoing_period_masking() -> None:
    corpus = generate_synthetic_corpus(SimulatorConfig(n_subjects=25, seed=99))
    ro = expand_rolling_origin(corpus.cycles_df, daily_df=corpus.daily_df, mid_period_probe=True)
    ref = pd.to_datetime(ro["reference_date"])
    raw_end = pd.to_datetime(ro["raw_period_end"])
    ongoing = raw_end.notna() & (ref < raw_end)
    assert ongoing.any(), "Fixture must include ongoing menses slices"
    assert ro.loc[ongoing, "cur_period_days"].isna().all(), "Ongoing periodDays leaked!"
    assert ro.loc[ongoing, "masked_period_end"].isna().all(), "Ongoing periodEnd leaked!"


def test_guard_4_causal_anomaly_and_forbidden_columns() -> None:
    train_r, val_r, cal_r, test_r, syn_df, ro = _load_or_build_fixture()
    for df in (train_r, val_r, cal_r, test_r, syn_df, ro):
        assert_clean_schema(df, allow_quarantine=False)
        overlap = set(df.columns).intersection(FORBIDDEN_COLUMNS)
        assert not overlap, f"Forbidden columns found: {overlap}"

    # Verify clean-room guard rejects forbidden columns and quarantine cohorts
    bad_df = pd.DataFrame({"cohort_id": ["marquette_nfp"], "MeanCycleLength": [28.0]})
    with pytest.raises(CleanRoomViolationError):
        assert_clean_schema(bad_df, allow_quarantine=False)

    # Verify causal anomaly depends strictly on cycles[:t-1]
    assert is_anomalous_causal(50.0, []) is False
    assert is_anomalous_causal(29.0, [28.0, 29.0, 30.0]) is False
    assert is_anomalous_causal(45.0, [28.0, 29.0, 30.0]) is True


def test_guard_5_pure_real_eval_splits_and_no_quarantine() -> None:
    _, val_r, cal_r, test_r, _, _ = _load_or_build_fixture()
    for name, df in (("val_real", val_r), ("cal_real", cal_r), ("test_real", test_r)):
        assert len(df) > 0, f"{name} is empty"
        assert (df["is_synthetic"] == False).all(), f"Synthetic row leaked into {name}"  # noqa: E712
        bad = set(df["cohort_id"].dropna().astype(str)).intersection(QUARANTINE_COHORTS)
        assert not bad, f"Quarantine cohort leaked into {name}: {bad}"


def test_guard_6_within_subject_permutation_canary() -> None:
    """Permuting target residuals inside each subject must destroy predictive signal."""
    _, _, _, _, _, ro = _load_or_build_fixture()
    df = ro.loc[ro["n_hist_completed"] >= 2].copy()
    feat_cols = [
        "feat_lag1_dev",
        "feat_sd_past",
        "feat_cld_med",
        "feat_anom_rate",
        "feat_age_years",
        "feat_age_is_missing",
    ]
    df["residual"] = df["target_cycle_length"] - df["feat_med_past"]
    df = df.dropna(subset=["residual"])

    rng = np.random.default_rng(2026)
    permuted = df["residual"].to_numpy(dtype=np.float64).copy()
    for _, idx in df.groupby("global_subject_id").groups.items():
        pos = df.index.get_indexer(idx)
        permuted[pos] = rng.permutation(permuted[pos])
    df["perm_residual"] = permuted

    train_mask = df["split"] == "train"
    val_mask = df["split"] == "val"
    if train_mask.sum() < 20 or val_mask.sum() < 20:
        # Fallback deterministic split on synthetic fixture
        sids = sorted(df["global_subject_id"].unique())
        cut = int(0.7 * len(sids))
        train_mask = df["global_subject_id"].isin(set(sids[:cut]))
        val_mask = ~train_mask

    X_tr = df.loc[train_mask, feat_cols].fillna(0.0).to_numpy(dtype=np.float64)
    y_tr = df.loc[train_mask, "perm_residual"].to_numpy(dtype=np.float64)
    X_va = df.loc[val_mask, feat_cols].fillna(0.0).to_numpy(dtype=np.float64)
    y_va = df.loc[val_mask, "perm_residual"].to_numpy(dtype=np.float64)

    model = Ridge(alpha=10.0)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_va)

    const_med = float(np.median(y_tr))
    mae_model = float(np.mean(np.abs(y_va - pred)))
    mae_const = float(np.mean(np.abs(y_va - const_med)))

    # Under zero signal (within-subject permutation), model MUST NOT significantly beat constant median
    assert mae_model >= mae_const - 0.15, (
        f"Permutation Canary FAILED (potential hidden leakage!): "
        f"mae_model={mae_model:.4f}, mae_const={mae_const:.4f}"
    )
