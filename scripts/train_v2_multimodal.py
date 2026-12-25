# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""PeriodIQ ML v2.0.0 Dual-Regime Multi-Modal Trainer & Colab Pro Orchestrator.

STRICT ZERO-LEAKAGE GUARANTEES:
- Hard-blocks ANY access to `test_real.parquet`, `test_snapshots.parquet`,
  `quarantine_eval/`, or `benchmarks/M*`.
- Replays ONLY `split in {'train', 'val', 'cal'}` strictly causally (`<= reference_date`).
- Trains Layer 3 `F=14` residual models strictly on mature modality-dropout data
  (`train_modality_dropout.parquet`) + optional weighted Utah `train_real.parquet`.
- Selects finalists strictly on `val_real` + `val_m0_skeleton` + `val_m7_partial` + `val_full`.
- Fits Mondrian CQR-r (non-shrinking sparse guard, no coldstart override) strictly on `cal`.

CLI usage:
  # 1. Build compact causal feature cache locally (~10-20s, <10 MB total for Colab upload!)
  python scripts/train_v2_multimodal.py --build-cache

  # 2. Fast local 1-seed smoke verification
  python scripts/train_v2_multimodal.py --smoke

  # 3. Parallel Colab Pro CPU Highmem shards
  python scripts/train_v2_multimodal.py --full --shard baselines --out-dir reports/experiments_v2
  python scripts/train_v2_multimodal.py --full --shard catboost --seeds 42,101,202,303,404 --out-dir reports/experiments_v2
  python scripts/train_v2_multimodal.py --full --shard lgbm --seeds 42,101,202,303,404 --out-dir reports/experiments_v2
  python scripts/train_v2_multimodal.py --full --shard linear_mlp --seeds 42,101,202,303,404 --out-dir reports/experiments_v2
  python scripts/train_v2_multimodal.py --finalize --out-dir reports/experiments_v2 --candidates-dir artifacts/candidates_v2
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
_CODING_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = _CODING_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from periodiq_ml.adaptive_v2 import AdaptiveEngine, AdaptiveModelState, round_half_even
from periodiq_ml.adaptive_v2.multimodal_fusion import (
    FEATURE_KEYS_V2,
    DualRegimePredictor,
    MucusObservation,
    OnboardingPriorInput,
    PpgRhrObservation,
    compute_tz_shift_hours,
    compute_weight_delta_90d_pct,
)
from periodiq_ml.contracts.manifest import BundleManifest, CanarySelfTest, FeatureSchemaEntry
from periodiq_ml.contracts.piqb_v1 import (
    LEAF_DTYPE_FP32,
    eval_oblivious_tree_f32,
    serialize_piqb_v1,
)
from periodiq_ml.models.catboost_mq import CatBoostMqConfig, CatBoostMqModel
from periodiq_ml.models.cqr_mondrian import CalibrationFitConfig, MondrianCqrCalibrator
from periodiq_ml.models.lgbm_mq import LgbmMqConfig, LgbmMqModel
from periodiq_ml.models.linear_residual import LinearResidualConfig, LinearResidualModel
from periodiq_ml.models.mlp_residual import MlpResidualConfig, MlpResidualModel
from periodiq_ml.models.v2_mature_hybrid import (
    V2DualRegimeConfig,
    V2DualRegimePredictor,
    build_default_feature_meta_v2,
)

# Exact feature column names in multimodal_sim parquet snapshots
SNAPSHOT_FEAT_COLS: tuple[str, ...] = (
    "feat_lag1_dev",
    "feat_sd_raw_eb",
    "feat_cld_med",
    "feat_n_eff",
    "feat_anom_rate",
    "feat_age_years",
    "feat_age_is_missing",
    "feat_self_regularity_code",
    "feat_recent_disruptor_rate",
    "feat_weight_delta_90d_pct",
    "feat_tz_shift_hours",
    "feat_mucus_peak_cd",
    "feat_ppg_rhr_luteal_delta",
    "feat_active_modality_mask",
)

FEATURE_FAMILIES_V2: dict[str, str] = {
    "stat.lag1_dev": "recent_rhythm",
    "stat.sd_raw_eb": "variability",
    "stat.cld_med": "variability",
    "stat.n_eff": "history_depth",
    "stat.anom_rate": "variability",
    "profile.age_years": "age_prior",
    "profile.age_is_missing": "age_prior",
    "profile.self_regularity_code": "onboarding_prior",
    "cycle.recent_disruptor_rate": "disruptors",
    "weight.delta_90d_pct": "metabolic_shift",
    "phone.tz_shift_hours": "circadian_shift",
    "signal.mucus_peak_cd": "ovulation_mucus",
    "signal.ppg_rhr_luteal_delta": "ovulation_ppg",
    "signal.active_modality_mask": "modality_meta",
}

QUANTILES_SYM: tuple[float, float, float] = (0.10, 0.50, 0.90)


def _assert_no_forbidden_path(path: Path) -> None:
    s = str(path).lower().replace("\\", "/")
    for bad in ("test_real", "test_snapshots", "quarantine_eval", "benchmarks/m"):
        if bad in s:
            raise RuntimeError(f"LEAKAGE GUARD VIOLATION: forbidden path in v2 training: {path}")


def _build_utah_real_v2_cache(real_data_dir: Path) -> pd.DataFrame:
    """Replay cleanroom Utah train/val/cal strictly causally into F=14 skeleton rows."""
    adaptive = AdaptiveEngine()
    rows: list[dict[str, Any]] = []
    for split_name, fname in (
        ("train", "train_real.parquet"),
        ("val", "val_real.parquet"),
        ("cal", "cal_real.parquet"),
    ):
        src = real_data_dir / fname
        _assert_no_forbidden_path(src)
        df = pd.read_parquet(src).sort_values(["global_subject_id", "run_id", "cycle_idx_in_run"]).reset_index(drop=True)
        for (subj_id, run_id), grp in df.groupby(["global_subject_id", "run_id"], sort=False):
            age_vals = grp["age_at_entry"].to_numpy(dtype=np.float64)
            age_miss = grp["age_missing"].to_numpy(dtype=np.int64)
            base_age = None if (len(age_vals) == 0 or age_miss[0] == 1 or not math.isfinite(age_vals[0])) else float(age_vals[0])
            starts = pd.to_datetime(grp["period_start"]).dt.date.tolist()
            lens = grp["cycle_length"].to_numpy(dtype=np.float64)
            anoms = grp["is_anomalous_causal"].to_numpy(dtype=bool)
            cens = grp["right_censored"].to_numpy(dtype=bool) if "right_censored" in grp.columns else np.zeros(len(grp), dtype=bool)
            state = AdaptiveModelState.initial(base_age)
            past_legal: list[float] = []
            t0 = starts[0]
            for i in range(len(grp)):
                cur_start = starts[i]
                cur_age = None if base_age is None else base_age + (cur_start - t0).days / 365.2425
                y = float(lens[i])
                if not bool(cens[i]) and math.isfinite(y) and 7.0 <= y <= 90.0:
                    snap = adaptive.predict_as_of_day(state, current_cycle_day=1)
                    from periodiq_ml.adaptive_v2.multimodal_fusion import extract_features_v2

                    feats = extract_features_v2(past_legal, state, age_years=cur_age)
                    rec: dict[str, Any] = {
                        "global_subject_id": str(subj_id),
                        "split": split_name,
                        "cycle_idx_in_run": int(i),
                        "probe_kind": "day1",
                        "n_valid": int(state.valid_count),
                        "n_eff": float(snap.n_eff),
                        "y_true": y,
                        "q10_l12": float(snap.q10),
                        "q12_l12": float(snap.q12),
                        "q50_l12": float(snap.q50),
                        "q90_l12": float(snap.q90),
                        "q92_l12": float(snap.q92),
                        "sigma_l12": float(snap.sigma_post),
                        "is_synthetic": False,
                        "dropout_is_skeleton_only": True,
                        "true_regularity_tier": "utah_real",
                        "delta_y": float(y - snap.q50),
                    }
                    for src_k, dst_c in zip(FEATURE_KEYS_V2, SNAPSHOT_FEAT_COLS):
                        rec[dst_c] = float(feats[src_k])
                    rows.append(rec)
                if not bool(cens[i]) and math.isfinite(y) and 7.0 <= y <= 90.0:
                    is_anom = bool(anoms[i])
                    state = adaptive.ingest_cycle(state, y, is_anomalous=is_anom, cycle_start_iso=cur_start.isoformat()).state
                    if not is_anom:
                        past_legal.append(y)
    return pd.DataFrame(rows)


def _replay_subject_chunk(
    chunk_items: list[tuple[str, str, float | None, OnboardingPriorInput, list[tuple[int, date, float, int]], dict[int, dict[str, int]], list[tuple[date, float]] | None, list[tuple[date, float]] | None, dict[int, list[MucusObservation]], dict[int, list[PpgRhrObservation]]]],
) -> list[dict[str, Any]]:
    """Windows-safe multiprocessing worker replaying a chunk of subjects strictly causally."""
    adaptive_skel = AdaptiveEngine()
    enhanced = DualRegimePredictor()
    out: list[dict[str, Any]] = []

    for sid_s, split_name, age_v, onb, cyc_rows, needed_for_subj, wl, tzs, muc_by_c, ppg_by_c in chunk_items:
        has_onb = (onb.typical_cycle_days is not None) or (onb.self_regularity is not None)
        st_skel = AdaptiveModelState.initial(age_v)
        st_enh = enhanced.initial_state(age_v, onb)
        is_train = split_name == "train"

        for cidx, p_start, y_len, cur_df in cyc_rows:
            probes = needed_for_subj.get(cidx)
            # For train split, skip unused cold-start predict calls (n < 4) while still advancing state!
            if probes and (not is_train or st_skel.valid_count >= 4 or st_enh.valid_count >= 4):
                muc_obs = muc_by_c.get(cidx)
                ppg_obs = ppg_by_c.get(cidx)
                for pk, rcd in probes.items():
                    ref_date = p_start + timedelta(days=max(0, rcd - 1))
                    snap_sk = adaptive_skel.predict_as_of_day(st_skel, current_cycle_day=rcd)
                    w_delta = compute_weight_delta_90d_pct(wl, ref_date)
                    if tzs:
                        in_c = [abs(off) for d, off in tzs if p_start <= d <= ref_date]
                        tz_jump = float(min(14.0, max(in_c))) if in_c else 0.0
                    else:
                        tz_jump = math.nan
                    mm = enhanced.predict(
                        st_enh,
                        current_cycle_day=rcd,
                        current_disruptor_flags=cur_df,
                        weight_delta_90d_pct=w_delta,
                        tz_shift_hours=tz_jump,
                        mucus_observations=muc_obs,
                        ppg_observations=ppg_obs,
                        has_onboarding=has_onb,
                    )
                    s_mm = mm.snapshot
                    out.append(
                        {
                            "global_subject_id": sid_s,
                            "cycle_idx_in_run": cidx,
                            "probe_kind": pk,
                            "n_valid_skel": int(st_skel.valid_count),
                            "n_eff_skel": float(snap_sk.n_eff),
                            "q10_skel": float(snap_sk.q10),
                            "q12_skel": float(snap_sk.q12),
                            "q50_skel": float(snap_sk.q50),
                            "q90_skel": float(snap_sk.q90),
                            "q92_skel": float(snap_sk.q92),
                            "sigma_skel": float(snap_sk.sigma_post),
                            "n_valid_l12": int(st_enh.valid_count),
                            "n_eff_l12": float(s_mm.n_eff),
                            "q10_l12": float(s_mm.q10),
                            "q12_l12": float(s_mm.q12),
                            "q50_l12": float(s_mm.q50),
                            "q90_l12": float(s_mm.q90),
                            "q92_l12": float(s_mm.q92),
                            "sigma_l12": float(s_mm.sigma_post),
                        }
                    )

            if math.isfinite(y_len) and 7.0 <= y_len <= 90.0:
                st_skel = adaptive_skel.ingest_cycle(st_skel, y_len, is_anomalous=False, cycle_start_iso=p_start.isoformat()).state
                st_enh = enhanced.ingest_cycle(st_enh, y_len, is_anomalous=False, disruptor_flags=cur_df, cycle_start_iso=p_start.isoformat()).state
    return out


def build_v2_feature_cache(
    sim_dir: Path,
    real_data_dir: Path,
    cache_dir: Path,
    *,
    workers: int = 0,
) -> dict[str, pd.DataFrame]:
    """Build compact strictly-causal Layer 1+2 base caches for train/val/cal (NEVER touches test)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    tr_drop_path = sim_dir / "train_modality_dropout.parquet"
    val_snap_path = sim_dir / "val_snapshots.parquet"
    cal_snap_path = sim_dir / "cal_snapshots.parquet"
    for p in (tr_drop_path, val_snap_path, cal_snap_path):
        _assert_no_forbidden_path(p)

    print("[cache-v2] Loading train/val/cal multimodal_sim tables (test strictly excluded) ...", flush=True)
    tr_drop = pd.read_parquet(tr_drop_path)
    val_snap = pd.read_parquet(val_snap_path)
    cal_snap = pd.read_parquet(cal_snap_path)

    keep_splits = {"train", "val", "cal"}
    profiles = pd.read_parquet(sim_dir / "profiles.parquet")
    profiles = profiles[profiles["split"].isin(keep_splits)].reset_index(drop=True)
    keep_subjs = set(profiles["global_subject_id"].unique().tolist())

    cycles = pd.read_parquet(sim_dir / "cycles.parquet")
    cycles = cycles[cycles["split"].isin(keep_splits)].sort_values(["global_subject_id", "cycle_idx_in_run"]).reset_index(drop=True)

    wlogs_df = pd.read_parquet(sim_dir / "weight_logs.parquet")
    wlogs_df = wlogs_df[wlogs_df["global_subject_id"].isin(keep_subjs)]
    wlogs_map: dict[str, list[tuple[date, float]]] = {}
    for sid, d, w in zip(wlogs_df["global_subject_id"].tolist(), pd.to_datetime(wlogs_df["recorded_date"]).dt.date.tolist(), wlogs_df["weight_kg"].to_numpy(dtype=np.float64).tolist()):
        wlogs_map.setdefault(sid, []).append((d, w))

    tz_df = pd.read_parquet(sim_dir / "tz_events.parquet")
    tz_df = tz_df[tz_df["global_subject_id"].isin(keep_subjs)]
    tz_map: dict[str, list[tuple[date, float]]] = {}
    for sid, d, off in zip(tz_df["global_subject_id"].tolist(), pd.to_datetime(tz_df["observed_date"]).dt.date.tolist(), tz_df["tz_shift_hours"].to_numpy(dtype=np.float64).tolist()):
        tz_map.setdefault(sid, []).append((d, off))

    muc_df = pd.read_parquet(sim_dir / "mucus_daily.parquet")
    muc_df = muc_df[muc_df["global_subject_id"].isin(keep_subjs)]
    muc_map: dict[str, dict[int, list[MucusObservation]]] = {}
    for sid, cidx, cd, tier in zip(muc_df["global_subject_id"].tolist(), muc_df["cycle_idx_in_run"].to_numpy(dtype=np.int64).tolist(), muc_df["cycle_day"].to_numpy(dtype=np.int64).tolist(), muc_df["tier"].tolist()):
        muc_map.setdefault(sid, {}).setdefault(int(cidx), []).append(MucusObservation(cycle_day=int(cd), grade=str(tier)))

    ppg_df = pd.read_parquet(sim_dir / "ppg_daily.parquet")
    ppg_df = ppg_df[ppg_df["global_subject_id"].isin(keep_subjs)]
    ppg_map: dict[str, dict[int, list[PpgRhrObservation]]] = {}
    for sid, cidx, cd, bpm, sqi in zip(ppg_df["global_subject_id"].tolist(), ppg_df["cycle_idx_in_run"].to_numpy(dtype=np.int64).tolist(), ppg_df["cycle_day"].to_numpy(dtype=np.int64).tolist(), ppg_df["bpm"].to_numpy(dtype=np.float64).tolist(), ppg_df["sqi"].to_numpy(dtype=np.float64).tolist()):
        ppg_map.setdefault(sid, {}).setdefault(int(cidx), []).append(PpgRhrObservation(cycle_day=int(cd), bpm=float(bpm), sqi=float(sqi)))

    prof_map: dict[str, tuple[str, float | None, OnboardingPriorInput]] = {}
    for r in profiles.itertuples(index=False):
        age_v = None if (int(r.age_missing) == 1 or not math.isfinite(float(r.age_at_entry))) else float(r.age_at_entry)
        typ = None if not math.isfinite(float(r.s1_typical_cycle_days)) else float(r.s1_typical_cycle_days)
        reg = None if (r.s1_self_regularity is None or (isinstance(r.s1_self_regularity, float) and math.isnan(r.s1_self_regularity))) else str(r.s1_self_regularity)
        prof_map[str(r.global_subject_id)] = (str(r.split), age_v, OnboardingPriorInput(typical_cycle_days=typ, self_regularity=reg))

    needed_cds: dict[str, dict[int, dict[str, int]]] = {}
    for df_s in (tr_drop, val_snap, cal_snap):
        for sid, cidx, pk, rcd in zip(df_s["global_subject_id"].tolist(), df_s["cycle_idx_in_run"].to_numpy(dtype=np.int64).tolist(), df_s["probe_kind"].tolist(), df_s["reference_cd"].to_numpy(dtype=np.int64).tolist()):
            needed_cds.setdefault(str(sid), {}).setdefault(int(cidx), {})[str(pk)] = int(rcd)

    # Pack subject tuples for parallel replay
    cyc_by_subj: dict[str, list[tuple[int, date, float, int]]] = {}
    for sid, cidx, ps, y_l, df_v in zip(
        cycles["global_subject_id"].tolist(),
        cycles["cycle_idx_in_run"].to_numpy(dtype=np.int64).tolist(),
        pd.to_datetime(cycles["period_start"]).dt.date.tolist(),
        cycles["cycle_length"].to_numpy(dtype=np.float64).tolist(),
        cycles["disruptor_flags"].to_numpy(dtype=np.int64).tolist(),
    ):
        cyc_by_subj.setdefault(str(sid), []).append((int(cidx), ps, float(y_l), int(df_v)))

    all_items = [
        (sid_s, sp, age_v, onb, cyc_by_subj.get(sid_s, []), needed_cds.get(sid_s, {}), wlogs_map.get(sid_s), tz_map.get(sid_s), muc_map.get(sid_s, {}), ppg_map.get(sid_s, {}))
        for sid_s, (sp, age_v, onb) in prof_map.items()
    ]
    n_workers = workers if workers > 0 else max(1, min(10, (os.cpu_count() or 4) - 2))
    chunk_sz = 500
    chunks = [all_items[i : i + chunk_sz] for i in range(0, len(all_items), chunk_sz)]
    print(f"[cache-v2] Replaying {len(all_items)} train/val/cal subjects across {n_workers} workers ({len(chunks)} chunks) ...", flush=True)

    base_records: list[dict[str, Any]] = []
    if n_workers <= 1:
        for ci, ch in enumerate(chunks, 1):
            base_records.extend(_replay_subject_chunk(ch))
            print(f"  [cache-v2] chunk {ci}/{len(chunks)} done ({len(base_records)} rows)", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            for ci, res in enumerate(pool.map(_replay_subject_chunk, chunks), 1):
                base_records.extend(res)
                if ci % 4 == 0 or ci == len(chunks):
                    print(f"  [cache-v2] chunk {ci}/{len(chunks)} done ({len(base_records)} rows, {time.perf_counter()-t_start:.1f}s)", flush=True)

    base_df = pd.DataFrame(base_records)
    key_cols = ["global_subject_id", "cycle_idx_in_run", "probe_kind"]

    # Join train_modality_dropout (keep n_hist_completed >= 4 for smooth_n4_6 & hard_n6 training/eval)
    tr_j = tr_drop.merge(base_df, on=key_cols, how="inner")
    use_sk = tr_j["dropout_is_skeleton_only"].to_numpy(dtype=bool)
    for k in ("q10", "q12", "q50", "q90", "q92", "sigma", "n_valid", "n_eff"):
        tr_j[f"{k}_base"] = np.where(use_sk, tr_j[f"{k}_skel"], tr_j[f"{k}_l12"])
    tr_j["y_true"] = tr_j["target_cycle_length"].to_numpy(dtype=np.float64)
    tr_j["delta_y"] = tr_j["y_true"] - tr_j["q50_base"]
    tr_j["is_synthetic"] = True
    keep_tr_cols = (
        ["global_subject_id", "cycle_idx_in_run", "probe_kind", "n_hist_completed", "regime_label",
         "true_regularity_tier", "dropout_is_skeleton_only", "is_synthetic", "y_true", "delta_y",
         "q10_base", "q12_base", "q50_base", "q90_base", "q92_base", "sigma_base", "n_valid_base", "n_eff_base"]
        + list(SNAPSHOT_FEAT_COLS)
    )
    tr_mature = tr_j[tr_j["n_hist_completed"] >= 4][keep_tr_cols].reset_index(drop=True)

    # Join val & cal (keep ALL n_hist_completed so we evaluate n<6 AND n>=6 honestly!)
    def _join_eval(snap_df: pd.DataFrame) -> pd.DataFrame:
        j = snap_df.merge(base_df, on=key_cols, how="inner")
        j["y_true"] = j["target_cycle_length"].to_numpy(dtype=np.float64)
        j["is_synthetic"] = True
        keep_cols = (
            ["global_subject_id", "cycle_idx_in_run", "probe_kind", "n_hist_completed", "regime_label",
             "true_regularity_tier", "is_synthetic", "y_true",
             "q10_skel", "q12_skel", "q50_skel", "q90_skel", "q92_skel", "sigma_skel", "n_valid_skel", "n_eff_skel",
             "q10_l12", "q12_l12", "q50_l12", "q90_l12", "q92_l12", "sigma_l12", "n_valid_l12", "n_eff_l12"]
            + list(SNAPSHOT_FEAT_COLS)
        )
        return j[keep_cols].reset_index(drop=True)

    val_full = _join_eval(val_snap)
    cal_full = _join_eval(cal_snap)
    utah_v2 = _build_utah_real_v2_cache(real_data_dir)

    tr_mature.to_parquet(cache_dir / "train_v2_mature.parquet", index=False)
    val_full.to_parquet(cache_dir / "val_v2_full.parquet", index=False)
    cal_full.to_parquet(cache_dir / "cal_v2_full.parquet", index=False)
    utah_v2.to_parquet(cache_dir / "utah_real_v2_cache.parquet", index=False)

    dt_s = time.perf_counter() - t_start
    total_mb = sum((cache_dir / fn).stat().st_size for fn in (
        "train_v2_mature.parquet", "val_v2_full.parquet", "cal_v2_full.parquet", "utah_real_v2_cache.parquet"
    )) / (1024 * 1024)
    print(
        f"[cache-v2] Done in {dt_s:.1f}s! Compact upload size: {total_mb:.2f} MB "
        f"(train_mature={len(tr_mature)}, val={len(val_full)}, cal={len(cal_full)}, utah={len(utah_v2)})",
        flush=True,
    )
    return {
        "train_v2_mature": tr_mature,
        "val_v2_full": val_full,
        "cal_v2_full": cal_full,
        "utah_real_v2_cache": utah_v2,
    }


def load_v2_cache(cache_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        name: pd.read_parquet(cache_dir / f"{name}.parquet")
        for name in ("train_v2_mature", "val_v2_full", "cal_v2_full", "utah_real_v2_cache")
    }


def _pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    d = y - q
    return np.maximum(tau * d, (tau - 1.0) * d)


def _subj_mean(vals: np.ndarray, subjs: np.ndarray) -> float:
    return float(pd.DataFrame({"s": subjs, "v": vals}).groupby("s")["v"].mean().mean())


def _eval_slice(
    df: pd.DataFrame,
    lo: np.ndarray,
    mid: np.ndarray,
    hi: np.ndarray,
    *,
    alpha_lo: float = 0.10,
    alpha_hi: float = 0.10,
) -> dict[str, float]:
    y = df["y_true"].to_numpy(dtype=np.float64)
    subjs = df["global_subject_id"].to_numpy()
    mid_i = np.array([round_half_even(float(v)) for v in mid], dtype=np.int64)
    lo_i = np.array([round_half_even(float(v)) for v in lo], dtype=np.int64)
    hi_i = np.array([round_half_even(float(v)) for v in hi], dtype=np.int64)
    y_i = np.array([round_half_even(float(v)) for v in y], dtype=np.int64)

    ae = np.abs(y - mid)
    pb = (_pinball(y, lo, alpha_lo) + _pinball(y, mid, 0.50) + _pinball(y, hi, 1.0 - alpha_hi)) / 3.0
    pb_t = 0.5 * (_pinball(y, lo, alpha_lo) + _pinball(y, hi, 1.0 - alpha_hi))
    cov = ((y_i >= lo_i) & (y_i <= hi_i)).astype(np.float64)
    hit3 = (np.abs(y_i - mid_i) <= 3).astype(np.float64)
    cross = ((lo > mid) | (mid > hi) | (lo_i > mid_i) | (mid_i > hi_i)).astype(np.float64)
    return {
        "mae": _subj_mean(ae, subjs),
        "pb": _subj_mean(pb, subjs),
        "pb_tail": _subj_mean(pb_t, subjs),
        "hit3": _subj_mean(hit3, subjs),
        "cov": _subj_mean(cov, subjs),
        "width": float(np.mean(hi - lo)),
        "crossing": float(np.mean(cross)),
    }


def _make_val_m0_and_m7(val_full: pd.DataFrame, seed: int = 2027) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Derive deterministic `val_m0_skeleton` and `val_m7_partial` validation views."""
    m0 = val_full.copy()
    for c in SNAPSHOT_FEAT_COLS[7:13]:
        m0[c] = np.nan
    m0["feat_active_modality_mask"] = 0.0
    for k in ("q10", "q12", "q50", "q90", "q92", "sigma", "n_valid", "n_eff"):
        m0[f"{k}_use"] = m0[f"{k}_skel"]

    m7 = val_full.copy()
    rng = np.random.default_rng(seed)
    n = len(m7)
    # Realistic random partial missingness matching M7_random_partial rates
    drop_probs = {
        "feat_self_regularity_code": 0.35,
        "feat_recent_disruptor_rate": 0.25,
        "feat_weight_delta_90d_pct": 0.55,
        "feat_tz_shift_hours": 0.20,
        "feat_mucus_peak_cd": 0.70,
        "feat_ppg_rhr_luteal_delta": 0.75,
    }
    bits = {
        "feat_self_regularity_code": 1,
        "feat_recent_disruptor_rate": 2,
        "feat_weight_delta_90d_pct": 4,
        "feat_tz_shift_hours": 8,
        "feat_mucus_peak_cd": 16,
        "feat_ppg_rhr_luteal_delta": 32,
    }
    new_mask = np.zeros(n, dtype=np.int64)
    for col, dp in drop_probs.items():
        vals = m7[col].to_numpy(dtype=np.float64).copy()
        drop = rng.random(n) < dp
        vals[drop] = np.nan
        m7[col] = vals
        present = np.isfinite(vals)
        if col == "feat_tz_shift_hours":
            present = present & (vals > 0.0)
        new_mask |= np.where(present, bits[col], 0).astype(np.int64)
    m7["feat_active_modality_mask"] = new_mask.astype(np.float64)
    # Where no optional signal remains, use skeleton base; otherwise Layer 1+2 base
    is_sk = new_mask == 0
    for k in ("q10", "q12", "q50", "q90", "q92", "sigma", "n_valid", "n_eff"):
        m7[f"{k}_use"] = np.where(is_sk, m7[f"{k}_skel"], m7[f"{k}_l12"])
    return m0, m7


def _eval_predictor_on_all_val(
    predictor: V2DualRegimePredictor,
    val_real: pd.DataFrame,
    val_m0: pd.DataFrame,
    val_m7: pd.DataFrame,
    *,
    alpha_mode: str = "symmetric",
) -> dict[str, Any]:
    lo_k = "q12" if alpha_mode == "asymmetric" else "q10"
    hi_k = "q92" if alpha_mode == "asymmetric" else "q90"
    alo, ahi = (0.12, 0.08) if alpha_mode == "asymmetric" else (0.10, 0.10)

    def _run(df: pd.DataFrame, suffix: str) -> tuple[dict[str, float], dict[str, float], dict[str, np.ndarray]]:
        X = df[list(SNAPSHOT_FEAT_COLS)].to_numpy(dtype=np.float32)
        out = predictor.predict_batch(
            q_lo_l12=df[f"{lo_k}_{suffix}"].to_numpy(dtype=np.float64),
            q_50_l12=df[f"q50_{suffix}"].to_numpy(dtype=np.float64),
            q_hi_l12=df[f"{hi_k}_{suffix}"].to_numpy(dtype=np.float64),
            sigma_l12=df[f"sigma_{suffix}"].to_numpy(dtype=np.float64),
            n_valid=df[f"n_valid_{suffix}"].to_numpy(dtype=np.int64),
            n_eff=df[f"n_eff_{suffix}"].to_numpy(dtype=np.float64),
            sd_raw_eb=df["feat_sd_raw_eb"].to_numpy(dtype=np.float64),
            X_v2=X,
        )
        m_all = _eval_slice(df, out["lo"], out["mid"], out["hi"], alpha_lo=alo, alpha_hi=ahi)
        m_all["ood"] = float(np.sum(out["ood"]))
        m_all["clip"] = float(np.sum(out["clip"]))
        m_all["w_ml_mean"] = float(np.mean(out["w_ml"][out["g_gate"] > 0])) if np.any(out["g_gate"] > 0) else 0.0
        mat = df[f"n_valid_{suffix}"].to_numpy(dtype=np.int64) >= 6
        m_mat = _eval_slice(df[mat], out["lo"][mat], out["mid"][mat], out["hi"][mat], alpha_lo=alo, alpha_hi=ahi) if np.any(mat) else m_all
        return m_all, m_mat, out

    vr_df = val_real.rename(columns={"n_valid": "n_valid_l12", "n_eff": "n_eff_l12"})
    vr_all, vr_mat, _ = _run(vr_df, "l12")
    m0_all, m0_mat, _ = _run(val_m0, "use")
    m7_all, m7_mat, _ = _run(val_m7, "use")
    return {
        "val_real_all": vr_all,
        "val_real_mat": vr_mat,
        "val_m0_all": m0_all,
        "val_m0_mat": m0_mat,
        "val_m7_all": m7_all,
        "val_m7_mat": m7_mat,
    }


def _make_train_arrays(
    tr_mature: pd.DataFrame,
    utah_train_mature: pd.DataFrame,
    sim_real_weight: str,
    *,
    gate_mode: str = "hard_n6",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if gate_mode == "hard_n6":
        df_s = tr_mature[tr_mature["n_valid_base"] >= 6]
        df_r = utah_train_mature[utah_train_mature["n_valid"] >= 6]
    else:
        df_s = tr_mature[tr_mature["n_eff_base"] >= 4.0]
        df_r = utah_train_mature[utah_train_mature["n_eff"] >= 4.0]

    cols = list(SNAPSHOT_FEAT_COLS)
    if sim_real_weight == "synth_only":
        X = df_s[cols].to_numpy(dtype=np.float32)
        y = df_s["delta_y"].to_numpy(dtype=np.float64)
        w = np.ones(len(df_s), dtype=np.float64)
        return X, y, w

    rw = float(sim_real_weight)
    X = np.vstack([df_s[cols].to_numpy(dtype=np.float32), df_r[cols].to_numpy(dtype=np.float32)])
    y = np.concatenate([df_s["delta_y"].to_numpy(dtype=np.float64), df_r["delta_y"].to_numpy(dtype=np.float64)])
    w = np.concatenate([np.ones(len(df_s), dtype=np.float64), np.full(len(df_r), rw, dtype=np.float64)])
    return X, y, w


def _record_v2(
    *,
    shard: str,
    family: str,
    config_id: str,
    gate_mode: str,
    signal_aware_only: bool,
    sim_real_weight: str,
    seed: int,
    params: dict[str, Any],
    ev: dict[str, Any],
    size_bytes: int,
    fit_seconds: float,
) -> dict[str, Any]:
    return {
        "shard": shard,
        "family": family,
        "config_id": config_id,
        "gate_mode": gate_mode,
        "signal_aware_only": bool(signal_aware_only),
        "sim_real_weight": sim_real_weight,
        "seed": int(seed),
        "params_json": json.dumps(params, sort_keys=True),
        "size_bytes": int(size_bytes),
        "size_kb": round(size_bytes / 1024.0, 3),
        "fit_seconds": round(fit_seconds, 3),
        "val_real_mae": ev["val_real_all"]["mae"],
        "val_real_pb": ev["val_real_all"]["pb"],
        "val_real_mat_mae": ev["val_real_mat"]["mae"],
        "val_real_mat_pb": ev["val_real_mat"]["pb"],
        "val_m0_mae": ev["val_m0_all"]["mae"],
        "val_m0_pb": ev["val_m0_all"]["pb"],
        "val_m0_mat_mae": ev["val_m0_mat"]["mae"],
        "val_m0_mat_pb": ev["val_m0_mat"]["pb"],
        "val_m7_mae": ev["val_m7_all"]["mae"],
        "val_m7_pb": ev["val_m7_all"]["pb"],
        "val_m7_mat_mae": ev["val_m7_mat"]["mae"],
        "val_m7_mat_pb": ev["val_m7_mat"]["pb"],
        "val_m7_cov": ev["val_m7_all"]["cov"],
        "val_m7_crossing": ev["val_m7_all"]["crossing"],
        "val_m7_ood": ev["val_m7_all"]["ood"],
        "val_m7_clip": ev["val_m7_all"]["clip"],
        "val_m7_w_ml": ev["val_m7_all"]["w_ml_mean"],
    }


def run_baselines_shard(tables: dict[str, pd.DataFrame], out_dir: Path) -> Path:
    utah = tables["utah_real_v2_cache"]
    val_real = utah[utah["split"] == "val"].reset_index(drop=True)
    val_m0, val_m7 = _make_val_m0_and_m7(tables["val_v2_full"])

    records: list[dict[str, Any]] = []
    for mode in ("symmetric", "asymmetric"):
        p_l12 = V2DualRegimePredictor(model=None, calibrator=None, config=V2DualRegimeConfig(alpha_mode=mode))
        ev = _eval_predictor_on_all_val(p_l12, val_real, val_m0, val_m7, alpha_mode=mode)
        records.append(
            _record_v2(
                shard="baselines",
                family="layer1_plus_layer2",
                config_id=f"l12_raw_{mode}",
                gate_mode="layer12_only",
                signal_aware_only=False,
                sim_real_weight="none",
                seed=0,
                params={"alpha_mode": mode},
                ev=ev,
                size_bytes=768,
                fit_seconds=0.0,
            )
        )

    out_path = out_dir / "shards" / "baselines.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out_path, index=False)
    print(f"[v2-baselines] Saved {len(records)} rows -> {out_path}", flush=True)
    return out_path


def _fit_and_eval_family(
    *,
    shard: str,
    family: str,
    cfgs: list[tuple[str, str, str, dict[str, Any]]],
    tables: dict[str, pd.DataFrame],
    seeds: Sequence[int],
    out_dir: Path,
    n_threads: int = 4,
) -> Path:
    tr_mature = tables["train_v2_mature"]
    utah = tables["utah_real_v2_cache"]
    utah_tr = utah[utah["split"] == "train"].reset_index(drop=True)
    val_real = utah[utah["split"] == "val"].reset_index(drop=True)
    val_m0, val_m7 = _make_val_m0_and_m7(tables["val_v2_full"])

    records: list[dict[str, Any]] = []
    print(f"[v2-{shard}] Running {len(cfgs)} configs x {len(seeds)} seeds = {len(cfgs)*len(seeds)} fits ...", flush=True)
    for ci, (cid, gate_mode, w_tag, params) in enumerate(cfgs, 1):
        X_tr, y_tr, w_tr = _make_train_arrays(tr_mature, utah_tr, w_tag, gate_mode=gate_mode)
        for seed in seeds:
            t0 = time.perf_counter()
            if family == "catboost_mq":
                mdl: Any = CatBoostMqModel(
                    CatBoostMqConfig(
                        depth=int(params["depth"]),
                        iterations=int(params["iterations"]),
                        l2_leaf_reg=float(params["l2_leaf_reg"]),
                        learning_rate=float(params["learning_rate"]),
                        quantiles=QUANTILES_SYM,
                        seed=int(seed),
                        thread_count=n_threads,
                    )
                )
            elif family == "lgbm_mq":
                mdl = LgbmMqModel(
                    LgbmMqConfig(
                        max_depth=int(params["max_depth"]),
                        num_leaves=int(params["num_leaves"]),
                        n_estimators=int(params["n_estimators"]),
                        reg_lambda=float(params["reg_lambda"]),
                        min_child_samples=int(params["min_child_samples"]),
                        quantiles=QUANTILES_SYM,
                        seed=int(seed),
                        n_jobs=n_threads,
                    )
                )
            elif family == "linear_residual":
                mdl = LinearResidualModel(
                    LinearResidualConfig(l2_alpha=float(params["l2_alpha"]), quantiles=QUANTILES_SYM, seed=int(seed))
                )
            else:
                mdl = MlpResidualModel(
                    MlpResidualConfig(
                        hidden_sizes=tuple(params["hidden_sizes"]),
                        weight_decay=float(params["weight_decay"]),
                        epochs=int(params["epochs"]),
                        quantiles=QUANTILES_SYM,
                        seed=int(seed),
                    )
                )
            mdl.fit(X_tr, y_tr, sample_weight=w_tr, feature_names=FEATURE_KEYS_V2)
            fit_s = time.perf_counter() - t0
            sz = (
                len(serialize_piqb_v1(mdl.to_piqb_bundle(_dummy_cal_obj().calibration, feature_meta=build_default_feature_meta_v2(), leaf_dtype=LEAF_DTYPE_FP32)))
                if family == "catboost_mq"
                else mdl.estimate_compact_size_bytes()
            )
            # Evaluate BOTH full_mature & signal_aware_only cheaply from same fitted model!
            for sa in (False, True):
                pred = V2DualRegimePredictor(
                    model=mdl,
                    calibrator=None,
                    config=V2DualRegimeConfig(gate_mode=gate_mode, alpha_mode="symmetric", signal_aware_only=sa),
                )
                ev = _eval_predictor_on_all_val(pred, val_real, val_m0, val_m7, alpha_mode="symmetric")
                records.append(
                    _record_v2(
                        shard=shard,
                        family=family,
                        config_id=f"{cid}{'_sa' if sa else ''}",
                        gate_mode=gate_mode,
                        signal_aware_only=sa,
                        sim_real_weight=w_tag,
                        seed=int(seed),
                        params=params,
                        ev=ev,
                        size_bytes=sz,
                        fit_seconds=fit_s,
                    )
                )
        print(
            f"  [{ci}/{len(cfgs)}] {cid} m7_mat_pb={records[-2]['val_m7_mat_pb']:.4f} "
            f"m0_mat_pb={records[-2]['val_m0_mat_pb']:.4f} utah_pb={records[-2]['val_real_pb']:.4f} sz={records[-2]['size_kb']:.1f}KB",
            flush=True,
        )

    out_path = out_dir / "shards" / f"{shard}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out_path, index=False)
    print(f"[v2-{shard}] Saved {len(records)} rows -> {out_path}", flush=True)
    return out_path


def _dummy_cal_obj() -> MondrianCqrCalibrator:
    from periodiq_ml.contracts.piqb_v1 import CalibrationBucket, CalibrationCQR

    return MondrianCqrCalibrator(
        CalibrationCQR(
            buckets=(
                CalibrationBucket(2.0, 1.0, 0.0, 0.0),
                CalibrationBucket(4.5, 1.0, 0.0, 0.0),
                CalibrationBucket(8.0, 1.0, 0.0, 0.0),
            )
        ),
        CalibrationFitConfig(),
    )


def _catboost_v2_cfgs(smoke: bool) -> list[tuple[str, str, str, dict[str, Any]]]:
    if smoke:
        return [("cb2_d4_t30_w64_hard", "hard_n6", "64.0", {"depth": 4, "iterations": 30, "l2_leaf_reg": 15.0, "learning_rate": 0.06})]
    cfgs: list[tuple[str, str, str, dict[str, Any]]] = []
    for d, t, l2 in ((3, 60, 15.0), (4, 80, 15.0), (4, 120, 15.0), (4, 120, 30.0), (5, 100, 30.0)):
        for w in ("synth_only", "16.0", "64.0"):
            cfgs.append((f"cb2_d{d}_t{t}_l2_{int(l2)}_w{w}_hard", "hard_n6", w, {"depth": d, "iterations": t, "l2_leaf_reg": l2, "learning_rate": 0.06}))
    # Compare smooth_n4_6 on best capacity anchors
    for w in ("synth_only", "64.0"):
        cfgs.append((f"cb2_d4_t120_l2_15_w{w}_smooth", "smooth_n4_6", w, {"depth": 4, "iterations": 120, "l2_leaf_reg": 15.0, "learning_rate": 0.06}))
    return cfgs


def _lgbm_v2_cfgs(smoke: bool) -> list[tuple[str, str, str, dict[str, Any]]]:
    if smoke:
        return [("lgbm2_d3_t30_w64_hard", "hard_n6", "64.0", {"max_depth": 3, "num_leaves": 7, "n_estimators": 30, "reg_lambda": 15.0, "min_child_samples": 40})]
    cfgs: list[tuple[str, str, str, dict[str, Any]]] = []
    for d, lv, t, mc in ((3, 7, 80, 40), (4, 15, 80, 60), (4, 15, 120, 60)):
        for w in ("synth_only", "16.0", "64.0"):
            cfgs.append((f"lgbm2_d{d}_t{t}_mc{mc}_w{w}_hard", "hard_n6", w, {"max_depth": d, "num_leaves": lv, "n_estimators": t, "reg_lambda": 15.0, "min_child_samples": mc}))
    cfgs.append(("lgbm2_d4_t80_mc60_w64_smooth", "smooth_n4_6", "64.0", {"max_depth": 4, "num_leaves": 15, "n_estimators": 80, "reg_lambda": 15.0, "min_child_samples": 60}))
    return cfgs


def _linear_v2_cfgs(smoke: bool) -> list[tuple[str, str, str, dict[str, Any]]]:
    if smoke:
        return [("lin2_a0.1_w64_hard", "hard_n6", "64.0", {"l2_alpha": 0.1})]
    cfgs: list[tuple[str, str, str, dict[str, Any]]] = []
    for a in (0.01, 0.1, 1.0, 10.0):
        for w in ("synth_only", "64.0"):
            cfgs.append((f"lin2_a{a}_w{w}_hard", "hard_n6", w, {"l2_alpha": a}))
    cfgs.append(("lin2_a0.1_w64_smooth", "smooth_n4_6", "64.0", {"l2_alpha": 0.1}))
    return cfgs


def _mlp_v2_cfgs(smoke: bool) -> list[tuple[str, str, str, dict[str, Any]]]:
    if smoke:
        return [("mlp2_16x8_wd0.01_w64_hard", "hard_n6", "64.0", {"hidden_sizes": [16, 8], "weight_decay": 1e-2, "epochs": 8})]
    cfgs: list[tuple[str, str, str, dict[str, Any]]] = []
    for hs in ([32, 16], [16, 8]):
        for wd in (1e-2, 5e-2):
            for w in ("synth_only", "64.0"):
                cfgs.append((f"mlp2_{hs[0]}x{hs[1]}_wd{wd}_w{w}_hard", "hard_n6", w, {"hidden_sizes": hs, "weight_decay": wd, "epochs": 30}))
    cfgs.append(("mlp2_32x16_wd0.01_w64_smooth", "smooth_n4_6", "64.0", {"hidden_sizes": [32, 16], "weight_decay": 1e-2, "epochs": 30}))
    return cfgs


def _build_manifest_v2(model_id: str, piqb_bytes: bytes, bundle: Any) -> BundleManifest:
    sha_hex = hashlib.sha256(piqb_bytes).hexdigest()
    entries = tuple(
        FeatureSchemaEntry(
            slot=i,
            key=FEATURE_KEYS_V2[i],
            source="v2_optional" if i >= 7 else ("profile" if FEATURE_KEYS_V2[i].startswith("profile.") else "statistical_state"),
            signal_kind="flag" if i in (6, 13) else ("category" if i == 7 else "numeric"),
            required=(i < 7 and i != 5),
            nan_treatment="AsFalse",
            missing_encoding="zero_bitmask" if i == 13 else ("zero_one" if i == 6 else "nan"),
            family=FEATURE_FAMILIES_V2[FEATURE_KEYS_V2[i]],
            fallback_value=0.0 if i == 13 else (1.0 if i == 6 else None),
        )
        for i in range(14)
    )
    canary_in = (-1.5, 2.8, 2.0, 8.0, 0.05, 29.0, 0.0, 0.0, 0.0, 0.0, 0.0, 14.0, 2.1, 49.0)
    canary_out = eval_oblivious_tree_f32(bundle, canary_in)
    return BundleManifest(
        bundle_schema_version="1.1.0",
        model_id=model_id,
        model_version="2.0.0",
        engine_id="hybrid_edge_ai_v2",
        base_engine_id="statistical_adaptive_v2_enhanced",
        min_host_domain_semver="4.1.0",
        max_host_domain_major=4,
        tree_spec={
            "family": "catboost_oblivious",
            "quantiles": list(QUANTILES_SYM),
            "num_trees": int(bundle.num_trees),
            "depth": int(bundle.depth),
            "threshold_dtype": "float32",
            "leaf_dtype": "float32",
            "split_operator": "gt_f32",
            "bit_order": "lsb_depth_0",
            "has_leaf_weights": bundle.leaf_weights is not None,
        },
        feature_schema=entries,
        calibration_summary={
            "method": "hybrid_mondrian_scaled_two_sided_cqr_r",
            "bucket_feature": "stat.sd_raw_eb",
            "num_buckets": len(bundle.calibration.buckets),
            "target_coverage": 0.80,
            "dual_regime_gate": "hard_n6_or_smooth_n4_6",
            "non_shrinking_min_users": 15,
            "coldstart_cqr_enabled": False,
        },
        artifacts={
            "weights_file": "weights.piqb",
            "weights_size_bytes": len(piqb_bytes),
            "weights_sha256": sha_hex,
        },
        canary_self_test=CanarySelfTest(
            input_f32=canary_in,
            expected_raw_q=tuple(float(v) for v in canary_out),
            tolerance=1e-12,
        ),
        provenance={
            "clean_room_verified": True,
            "training_sources": ["multimodal_biphasic_sim_v2", "utah_creighton_cc_by_nc"],
            "exported_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )


def finalize_v2(
    tables: dict[str, pd.DataFrame],
    out_dir: Path,
    candidates_dir: Path,
) -> dict[str, Any]:
    shard_files = sorted((out_dir / "shards").glob("*.csv"))
    if not shard_files:
        raise FileNotFoundError(f"No shard CSVs found in {out_dir / 'shards'}")
    runs_df = pd.concat([pd.read_csv(p) for p in shard_files], axis=0, ignore_index=True)
    runs_csv = out_dir / "experiment_runs_v2.csv"
    runs_df.to_csv(runs_csv, index=False)

    agg = (
        runs_df.groupby(["family", "config_id", "gate_mode", "signal_aware_only", "sim_real_weight", "params_json"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            size_kb=("size_kb", "mean"),
            val_m7_mat_pb_mean=("val_m7_mat_pb", "mean"),
            val_m7_mat_pb_std=("val_m7_mat_pb", "std"),
            val_m7_mat_mae_mean=("val_m7_mat_mae", "mean"),
            val_m0_mat_pb_mean=("val_m0_mat_pb", "mean"),
            val_real_pb_mean=("val_real_pb", "mean"),
            val_real_mae_mean=("val_real_mae", "mean"),
            val_m7_cov_mean=("val_m7_cov", "mean"),
            val_m7_crossing_max=("val_m7_crossing", "max"),
        )
        .fillna(0.0)
        .sort_values(["val_m7_mat_pb_mean", "val_m0_mat_pb_mean", "val_real_pb_mean"])
        .reset_index(drop=True)
    )

    tr_mature = tables["train_v2_mature"]
    utah = tables["utah_real_v2_cache"]
    utah_tr = utah[utah["split"] == "train"].reset_index(drop=True)
    cal_full = tables["cal_v2_full"]
    cal_mat = cal_full[cal_full["n_valid_l12"] >= 6].reset_index(drop=True)
    val_real = utah[utah["split"] == "val"].reset_index(drop=True)
    val_m0, val_m7 = _make_val_m0_and_m7(tables["val_v2_full"])

    candidates_dir.mkdir(parents=True, exist_ok=True)
    finalists: list[dict[str, Any]] = []

    # Fit CQR-r for Layer 1+2 baseline on cal_mat
    l12_cal_cfg = CalibrationFitConfig(alpha_lo=0.12, alpha_hi=0.08, shrinkage_prior_users=30.0, non_shrinking_min_users=15)
    cal_l12 = MondrianCqrCalibrator.fit(
        y_true=cal_mat["y_true"].to_numpy(dtype=np.float64),
        q_lo_pre=cal_mat["q12_l12"].to_numpy(dtype=np.float64),
        q_50_pre=cal_mat["q50_l12"].to_numpy(dtype=np.float64),
        q_hi_pre=cal_mat["q92_l12"].to_numpy(dtype=np.float64),
        sd_raw_eb=cal_mat["feat_sd_raw_eb"].to_numpy(dtype=np.float64),
        subject_ids=cal_mat["global_subject_id"].to_numpy(),
        config=l12_cal_cfg,
    )
    l12_dir = candidates_dir / "layer1_plus_layer2_cqr"
    l12_dir.mkdir(parents=True, exist_ok=True)
    cal_l12.save(l12_dir / "calibrator.json")
    finalists.append({"candidate_id": "layer1_plus_layer2_raw", "family": "layer1_plus_layer2"})
    finalists.append({"candidate_id": "layer1_plus_layer2_cqr", "family": "layer1_plus_layer2_cqr", "bucket_stats": cal_l12.bucket_stats})

    for fam in ("catboost_mq", "lgbm_mq", "linear_residual", "mlp_residual"):
        sub = agg[agg["family"] == fam]
        if sub.empty:
            continue
        best = sub.iloc[0]
        cid = str(best["config_id"])
        gate_mode = str(best["gate_mode"])
        sa = bool(best["signal_aware_only"])
        w_tag = str(best["sim_real_weight"])
        params = json.loads(str(best["params_json"]))

        X_tr, y_tr, w_tr = _make_train_arrays(tr_mature, utah_tr, w_tag, gate_mode=gate_mode)
        if fam == "catboost_mq":
            mdl: Any = CatBoostMqModel(CatBoostMqConfig(depth=int(params["depth"]), iterations=int(params["iterations"]), l2_leaf_reg=float(params["l2_leaf_reg"]), learning_rate=float(params["learning_rate"]), quantiles=QUANTILES_SYM, seed=42, thread_count=4))
        elif fam == "lgbm_mq":
            mdl = LgbmMqModel(LgbmMqConfig(max_depth=int(params["max_depth"]), num_leaves=int(params["num_leaves"]), n_estimators=int(params["n_estimators"]), reg_lambda=float(params["reg_lambda"]), min_child_samples=int(params["min_child_samples"]), quantiles=QUANTILES_SYM, seed=42, n_jobs=4))
        elif fam == "linear_residual":
            mdl = LinearResidualModel(LinearResidualConfig(l2_alpha=float(params["l2_alpha"]), quantiles=QUANTILES_SYM, seed=42))
        else:
            mdl = MlpResidualModel(MlpResidualConfig(hidden_sizes=tuple(params["hidden_sizes"]), weight_decay=float(params["weight_decay"]), epochs=int(params["epochs"]), quantiles=QUANTILES_SYM, seed=42))
        mdl.fit(X_tr, y_tr, sample_weight=w_tr, feature_names=FEATURE_KEYS_V2)

        # Fit Mondrian CQR-r strictly on cal_v2_full mature rows (asym 0.12/0.08 + sym 0.10/0.10)
        pred_pre = V2DualRegimePredictor(model=mdl, calibrator=None, config=V2DualRegimeConfig(gate_mode=gate_mode, alpha_mode="asymmetric", signal_aware_only=sa))
        lo_p, mid_p, hi_p, g_p = pred_pre.run_pre_cqr_mature_batch(
            q_lo_l12=cal_mat["q12_l12"].to_numpy(dtype=np.float64),
            q_50_l12=cal_mat["q50_l12"].to_numpy(dtype=np.float64),
            q_hi_l12=cal_mat["q92_l12"].to_numpy(dtype=np.float64),
            sigma_l12=cal_mat["sigma_l12"].to_numpy(dtype=np.float64),
            n_valid=cal_mat["n_valid_l12"].to_numpy(dtype=np.int64),
            n_eff=cal_mat["n_eff_l12"].to_numpy(dtype=np.float64),
            sd_raw_eb=cal_mat["feat_sd_raw_eb"].to_numpy(dtype=np.float64),
            X_v2=cal_mat[list(SNAPSHOT_FEAT_COLS)].to_numpy(dtype=np.float32),
        )
        act = g_p > 0.0
        cal_asym = MondrianCqrCalibrator.fit(
            y_true=cal_mat["y_true"].to_numpy(dtype=np.float64)[act],
            q_lo_pre=lo_p[act],
            q_50_pre=mid_p[act],
            q_hi_pre=hi_p[act],
            sd_raw_eb=cal_mat["feat_sd_raw_eb"].to_numpy(dtype=np.float64)[act],
            subject_ids=cal_mat["global_subject_id"].to_numpy()[act],
            config=CalibrationFitConfig(alpha_lo=0.12, alpha_hi=0.08, shrinkage_prior_users=30.0, non_shrinking_min_users=15),
        )
        cal_sym = MondrianCqrCalibrator.fit(
            y_true=cal_mat["y_true"].to_numpy(dtype=np.float64)[act],
            q_lo_pre=lo_p[act],
            q_50_pre=mid_p[act],
            q_hi_pre=hi_p[act],
            sd_raw_eb=cal_mat["feat_sd_raw_eb"].to_numpy(dtype=np.float64)[act],
            subject_ids=cal_mat["global_subject_id"].to_numpy()[act],
            config=CalibrationFitConfig(alpha_lo=0.10, alpha_hi=0.10, shrinkage_prior_users=30.0, non_shrinking_min_users=15),
        )

        # Post-CQR validation check across val_real / val_m0 / val_m7
        pred_post = V2DualRegimePredictor(model=mdl, calibrator=cal_asym, config=V2DualRegimeConfig(gate_mode=gate_mode, alpha_mode="asymmetric", signal_aware_only=sa))
        ev_post = _eval_predictor_on_all_val(pred_post, val_real, val_m0, val_m7, alpha_mode="asymmetric")

        c_dir = candidates_dir / f"{fam}_v2"
        c_dir.mkdir(parents=True, exist_ok=True)
        mdl.save(c_dir)
        cal_asym.save(c_dir / "calibrator.json")
        cal_sym.save(c_dir / "calibrator_sym.json")

        extra: dict[str, Any] = {}
        if fam == "catboost_mq":
            fm_v2 = build_default_feature_meta_v2()
            bundle = mdl.to_piqb_bundle(cal_asym.calibration, feature_meta=fm_v2, leaf_dtype=LEAF_DTYPE_FP32, include_leaf_weights=True)
            piqb_bytes = serialize_piqb_v1(bundle)
            (c_dir / "weights.piqb").write_bytes(piqb_bytes)
            manifest = _build_manifest_v2(f"hybrid_v2_{cid}", piqb_bytes, bundle)
            (c_dir / "manifest.json").write_text(manifest.to_json(), encoding="utf-8")
            parity = mdl.verify_piqb_parity(val_m7[list(SNAPSHOT_FEAT_COLS)].iloc[:200].to_numpy(dtype=np.float32), bundle, tol=1e-5)
            extra = {"piqb_bytes": len(piqb_bytes), "piqb_sha256": manifest.artifacts["weights_sha256"], "piqb_parity": parity}

        meta = {
            "candidate_id": f"{fam}_v2",
            "family": fam,
            "selected_config_id": cid,
            "gate_mode": gate_mode,
            "signal_aware_only": sa,
            "sim_real_weight": w_tag,
            "feature_cols": list(FEATURE_KEYS_V2),
            "snapshot_cols": list(SNAPSHOT_FEAT_COLS),
            "params": params,
            "val_multiseed_summary": best.to_dict(),
            "val_post_cqr_asym": ev_post,
            "bucket_stats": cal_asym.bucket_stats,
            **extra,
        }
        (c_dir / "candidate_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        finalists.append(meta)
        print(
            f"[finalize-v2] Froze {fam}_v2 ({cid}): m7_mat_pb={ev_post['val_m7_mat']['pb']:.4f} "
            f"m7_cov={ev_post['val_m7_all']['cov']:.3f} utah_mae={ev_post['val_real_all']['mae']:.4f}",
            flush=True,
        )

    summary = {
        "schema_version": "2.0.0",
        "selection_splits": ["val_m7_partial", "val_m0_skeleton", "val_real"],
        "calibration_split": "cal_v2_full_mature",
        "test_accessed": False,
        "total_runs": int(len(runs_df)),
        "total_configs": int(len(agg)),
        "leaderboard_top15": agg.head(15).to_dict(orient="records"),
        "finalists": finalists,
    }
    sum_path = out_dir / "val_summary_v2.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[finalize-v2] Wrote {runs_csv} ({len(runs_df)} runs) and {sum_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="PeriodIQ ML v2.0.0 Dual-Regime Multi-Modal Trainer")
    parser.add_argument("--sim-dir", type=Path, default=_CODING_ROOT / "data" / "multimodal_sim")
    parser.add_argument("--real-data-dir", type=Path, default=_CODING_ROOT / "data" / "processed")
    parser.add_argument("--cache-dir", type=Path, default=_CODING_ROOT / "data" / "multimodal_sim" / "features_cache_v2")
    parser.add_argument("--out-dir", type=Path, default=_CODING_ROOT / "reports" / "experiments_v2")
    parser.add_argument("--candidates-dir", type=Path, default=_CODING_ROOT / "artifacts" / "candidates_v2")
    parser.add_argument("--build-cache", action="store_true", help="Build compact train/val/cal causal cache")
    parser.add_argument("--shard", choices=("baselines", "catboost", "lgbm", "linear_mlp", "all"), default="all")
    parser.add_argument("--seeds", type=str, default="42,101,202,303,404")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--threads", type=int, default=max(2, min(8, os.cpu_count() or 4)))
    args = parser.parse_args()

    req_files = [args.cache_dir / f"{n}.parquet" for n in ("train_v2_mature", "val_v2_full", "cal_v2_full", "utah_real_v2_cache")]
    if args.build_cache or not all(p.exists() for p in req_files):
        tables = build_v2_feature_cache(args.sim_dir, args.real_data_dir, args.cache_dir)
        if args.build_cache and not (args.smoke or args.full or args.finalize):
            return
    else:
        tables = load_v2_cache(args.cache_dir)

    seeds = (42,) if args.smoke else tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.finalize and not args.smoke:
        finalize_v2(tables, args.out_dir, args.candidates_dir)
        return

    if args.smoke or args.shard in ("baselines", "all"):
        run_baselines_shard(tables, args.out_dir)
    if args.smoke or args.shard in ("catboost", "all"):
        _fit_and_eval_family(shard="catboost", family="catboost_mq", cfgs=_catboost_v2_cfgs(args.smoke), tables=tables, seeds=seeds, out_dir=args.out_dir, n_threads=args.threads)
    if args.smoke or args.shard in ("lgbm", "all"):
        _fit_and_eval_family(shard="lgbm", family="lgbm_mq", cfgs=_lgbm_v2_cfgs(args.smoke), tables=tables, seeds=seeds, out_dir=args.out_dir, n_threads=args.threads)
    if args.smoke or args.shard in ("linear_mlp", "all"):
        _fit_and_eval_family(shard="linear", family="linear_residual", cfgs=_linear_v2_cfgs(args.smoke), tables=tables, seeds=seeds, out_dir=args.out_dir, n_threads=args.threads)
        _fit_and_eval_family(shard="mlp", family="mlp_residual", cfgs=_mlp_v2_cfgs(args.smoke), tables=tables, seeds=seeds, out_dir=args.out_dir, n_threads=args.threads)

    if args.smoke or args.shard == "all":
        finalize_v2(tables, args.out_dir, args.candidates_dir)


if __name__ == "__main__":
    main()
