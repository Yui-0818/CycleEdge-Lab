# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Reproducible multi-family & multi-seed Phase 2 experiment orchestrator (Local & Colab).

STRICT ZERO-LEAKAGE GUARANTEES:
- NEVER reads `test_real.parquet` or `data/quarantine_eval/`.
- Trains strictly on `train_real.parquet` + `train_synthetic.parquet`.
- Tunes, compares, ablates, and selects finalists STRICTLY on `val_real.parquet` (87 subjects).
- Fits Mondrian CQR-r calibration STRICTLY on `cal_real.parquet` (86 subjects) ONLY inside `--finalize`.

CLI usage:
  # Fast 1-seed local smoke test
  python scripts/train_experiments.py --smoke

  # Parallel Colab Pro CPU Highmem shards
  python scripts/train_experiments.py --full --shard baselines --out-dir reports/experiments
  python scripts/train_experiments.py --full --shard catboost --seeds 42,101,202,303,404 --out-dir reports/experiments
  python scripts/train_experiments.py --full --shard lgbm --seeds 42,101,202,303,404 --out-dir reports/experiments
  python scripts/train_experiments.py --full --shard linear_mlp --seeds 42,101,202,303,404 --out-dir reports/experiments

  # Aggregate all shards, select Val-real finalists, calibrate on cal_real, freeze artifacts
  python scripts/train_experiments.py --finalize --out-dir reports/experiments --candidates-dir artifacts/candidates
"""

from __future__ import annotations

import argparse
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

# Ensure local `src/` is importable on both Windows and Colab Linux
_SCRIPT_DIR = Path(__file__).resolve().parent
_CODING_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = _CODING_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from periodiq_ml.adaptive_v2 import (
    FEATURE_KEYS_V1,
    AdaptiveEngine,
    AdaptiveModelState,
    StatisticalPredictionEngine,
    extract_features_v1,
    round_half_even,
)
from periodiq_ml.contracts.manifest import BundleManifest, CanarySelfTest, FeatureSchemaEntry
from periodiq_ml.contracts.piqb_v1 import (
    LEAF_DTYPE_FP32,
    eval_oblivious_tree_f32,
    serialize_piqb_v1,
)
from periodiq_ml.models.catboost_mq import CatBoostMqConfig, CatBoostMqModel
from periodiq_ml.models.cqr_mondrian import CalibrationFitConfig, MondrianCqrCalibrator
from periodiq_ml.models.fusion_guardrail import (
    FusionConfig,
    HybridGuardrailPipeline,
    stage1_from_values,
)
from periodiq_ml.models.lgbm_mq import LgbmMqConfig, LgbmMqModel
from periodiq_ml.models.linear_residual import LinearResidualConfig, LinearResidualModel
from periodiq_ml.models.mlp_residual import MlpResidualConfig, MlpResidualModel
from periodiq_ml.models.treeshap_cube import DEFAULT_FEATURE_FAMILIES

# Feature sets for Iter 2 ablations
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "core7": FEATURE_KEYS_V1,
    "core7_plus_lag2": FEATURE_KEYS_V1 + ("stat.lag2_dev",),
    "pruned5_no_age": (
        "stat.lag1_dev",
        "stat.sd_raw_eb",
        "stat.cld_med",
        "stat.n_eff",
        "stat.anom_rate",
    ),
    "pruned4_core": (
        "stat.lag1_dev",
        "stat.sd_raw_eb",
        "stat.cld_med",
        "stat.n_eff",
    ),
}

DEFAULT_SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)
QUANTILES_SYM: tuple[float, float, float] = (0.10, 0.50, 0.90)


def _assert_no_test_or_quarantine_path(path: Path) -> None:
    s = str(path).lower().replace("\\", "/")
    if "test_real" in s or "quarantine_eval" in s:
        raise RuntimeError(f"LEAKAGE GUARD VIOLATION: forbidden path referenced in training: {path}")


def build_causal_split_table(
    parquet_path: Path,
    *,
    compute_stat_v1: bool = False,
    max_subjects: int | None = None,
) -> pd.DataFrame:
    """Strictly causal replay of a cleanroom parquet split into model-ready Day-1 rows.

    Only uses `cycles[:t]` when predicting cycle `t`. Never accesses `test_real` or `quarantine_eval`.
    """
    _assert_no_test_or_quarantine_path(parquet_path)
    df = pd.read_parquet(parquet_path)
    df = df.sort_values(["global_subject_id", "run_id", "cycle_idx_in_run"]).reset_index(drop=True)

    if max_subjects is not None:
        keep_subjs = sorted(df["global_subject_id"].unique().tolist())[:max_subjects]
        df = df[df["global_subject_id"].isin(keep_subjs)].reset_index(drop=True)

    adaptive = AdaptiveEngine()
    stat_v1 = StatisticalPredictionEngine() if compute_stat_v1 else None

    rows: list[dict[str, Any]] = []
    for (subj_id, run_id), grp in df.groupby(["global_subject_id", "run_id"], sort=False):
        age_entry_vals = grp["age_at_entry"].to_numpy(dtype=np.float64)
        age_miss_vals = grp["age_missing"].to_numpy(dtype=np.int64)
        base_age = None if (len(age_entry_vals) == 0 or age_miss_vals[0] == 1 or not math.isfinite(age_entry_vals[0])) else float(age_entry_vals[0])

        starts = pd.to_datetime(grp["period_start"]).dt.date.tolist()
        lens = grp["cycle_length"].to_numpy(dtype=np.float64)
        anoms = grp["is_anomalous_causal"].to_numpy(dtype=bool)
        cens = grp["right_censored"].to_numpy(dtype=bool) if "right_censored" in grp.columns else np.zeros(len(grp), dtype=bool)
        is_syn = bool(grp["is_synthetic"].iloc[0]) if "is_synthetic" in grp.columns else False

        state = AdaptiveModelState.initial(base_age)
        past_legal: list[float] = []
        t0 = starts[0]

        for i in range(len(grp)):
            cur_start = starts[i]
            cur_age = None if base_age is None else base_age + (cur_start - t0).days / 365.2425
            y_target = float(lens[i])
            is_cens = bool(cens[i])

            # Emit strictly causal row using ONLY state & past_legal from cycles[:i]
            if not is_cens and math.isfinite(y_target) and 7.0 <= y_target <= 90.0:
                snap = adaptive.predict_as_of_day(state, current_cycle_day=1)
                feats = extract_features_v1(past_legal, state, age_years=cur_age)
                mu_stat = math.exp(state.mu_n)
                lag2_dev = (
                    float(np.clip(past_legal[-2] - mu_stat, -15.0, 20.0))
                    if len(past_legal) >= 2
                    else math.nan
                )

                rec: dict[str, Any] = {
                    "global_subject_id": str(subj_id),
                    "run_id": str(run_id),
                    "cycle_idx": int(i),
                    "is_synthetic": is_syn,
                    "y_true": y_target,
                    "q10_stat": float(snap.q10),
                    "q12_stat": float(snap.q12),
                    "q50_stat": float(snap.q50),
                    "q85_stat": float(snap.q85),
                    "q90_stat": float(snap.q90),
                    "q92_stat": float(snap.q92),
                    "sigma_post": float(snap.sigma_post),
                    "n_eff": float(snap.n_eff),
                    "ml_gate_g": float(snap.ml_gate_g),
                    "delta_y": float(y_target - snap.q50),
                    "stat.lag2_dev": lag2_dev,
                }
                for k in FEATURE_KEYS_V1:
                    rec[k] = float(feats[k])

                if stat_v1 is not None:
                    v1_res = stat_v1.predict_from_lengths(cur_start, past_legal)
                    if v1_res.predicted_date is not None:
                        rec["v1_pred"] = float((v1_res.predicted_date - cur_start).days)
                        rec["v1_lower"] = float((v1_res.predicted_start_lower - cur_start).days) if v1_res.predicted_start_lower else rec["v1_pred"] - 7.0
                        rec["v1_upper"] = float((v1_res.predicted_start_upper - cur_start).days) if v1_res.predicted_start_upper else rec["v1_pred"] + 7.0
                    else:
                        rec["v1_pred"] = 28.0
                        rec["v1_lower"] = 21.0
                        rec["v1_upper"] = 35.0
                rows.append(rec)

            # Advance state strictly AFTER emitting prediction for cycle i
            if not is_cens and math.isfinite(y_target) and 7.0 <= y_target <= 90.0:
                is_anom_causal = bool(anoms[i])
                state = adaptive.ingest_cycle(
                    state,
                    y_target,
                    is_anomalous=is_anom_causal,
                    cycle_start_iso=cur_start.isoformat(),
                ).state
                if not is_anom_causal:
                    past_legal.append(y_target)

    return pd.DataFrame(rows)


def load_or_build_feature_cache(data_dir: Path, cache_dir: Path) -> dict[str, pd.DataFrame]:
    """Load cached causal feature tables or build them once cleanly (never touches test_real)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "train_real": (data_dir / "train_real.parquet", False),
        "val_real": (data_dir / "val_real.parquet", True),
        "cal_real": (data_dir / "cal_real.parquet", False),
        "train_synthetic": (data_dir / "train_synthetic.parquet", False),
    }
    tables: dict[str, pd.DataFrame] = {}
    for name, (src_path, need_v1) in specs.items():
        _assert_no_test_or_quarantine_path(src_path)
        c_path = cache_dir / f"{name}_causal.parquet"
        if c_path.exists():
            tables[name] = pd.read_parquet(c_path)
        else:
            t0 = time.perf_counter()
            print(f"[cache] Building causal table for {name} from {src_path.name} ...", flush=True)
            tbl = build_causal_split_table(src_path, compute_stat_v1=need_v1)
            tbl.to_parquet(c_path, index=False)
            dt_s = time.perf_counter() - t0
            print(f"[cache] Saved {c_path.name}: {tbl.shape} ({tbl['global_subject_id'].nunique()} subjs) in {dt_s:.1f}s", flush=True)
            tables[name] = tbl
    return tables


def pinball_loss(y: np.ndarray, q_pred: np.ndarray, tau: float) -> np.ndarray:
    diff = y - q_pred
    return np.maximum(tau * diff, (tau - 1.0) * diff)


def subject_equal_mean(values: np.ndarray, subject_ids: np.ndarray) -> float:
    df_tmp = pd.DataFrame({"s": subject_ids, "v": values})
    return float(df_tmp.groupby("s")["v"].mean().mean())


def evaluate_predictions(
    df: pd.DataFrame,
    q_lo: np.ndarray,
    q_50: np.ndarray,
    q_hi: np.ndarray,
    *,
    alpha_lo: float = 0.10,
    alpha_hi: float = 0.10,
) -> dict[str, float]:
    """Compute subject-equal-weight metrics (MAE, Pinball, Tail Pinball, integer coverage, width, crossing)."""
    y = df["y_true"].to_numpy(dtype=np.float64)
    subjs = df["global_subject_id"].to_numpy()
    ae = np.abs(y - q_50)
    pb_lo = pinball_loss(y, q_lo, alpha_lo)
    pb_50 = pinball_loss(y, q_50, 0.50)
    pb_hi = pinball_loss(y, q_hi, 1.0 - alpha_hi)
    pb_avg = (pb_lo + pb_50 + pb_hi) / 3.0
    pb_tail = 0.5 * (pb_lo + pb_hi)

    lo_i = np.rint(q_lo).astype(np.int64)
    hi_i = np.rint(q_hi).astype(np.int64)
    mid_i = np.rint(q_50).astype(np.int64)
    y_i = np.rint(y).astype(np.int64)
    # Match IEEE round_half_even on exact halves for fairness
    lo_i = np.array([round_half_even(float(v)) for v in q_lo], dtype=np.int64)
    hi_i = np.array([round_half_even(float(v)) for v in q_hi], dtype=np.int64)
    mid_i = np.array([round_half_even(float(v)) for v in q_50], dtype=np.int64)
    y_i = np.array([round_half_even(float(v)) for v in y], dtype=np.int64)

    cov_int = ((y_i >= lo_i) & (y_i <= hi_i)).astype(np.float64)
    early_miss = (y_i < lo_i).astype(np.float64)
    late_miss = (y_i > hi_i).astype(np.float64)
    width = np.maximum(0.0, q_hi - q_lo)
    crossing = ((q_lo > q_50) | (q_50 > q_hi) | (lo_i > mid_i) | (mid_i > hi_i)).astype(np.float64)
    # Match integer CalendarDate semantics (fixes continuous-vs-integer hit3 paradox at n=0,1!)
    hit3 = (np.abs(y_i - mid_i) <= 3).astype(np.float64)
    hit3_float = (ae <= 3.0).astype(np.float64)

    # Active-gate subset (n_eff > 2.0, where ML residual model actually participates)
    g_pos = (df["ml_gate_g"].to_numpy(dtype=np.float64) > 0.0)
    if np.any(g_pos):
        mae_active = subject_equal_mean(ae[g_pos], subjs[g_pos])
        pb_active = subject_equal_mean(pb_avg[g_pos], subjs[g_pos])
        cov_active = subject_equal_mean(cov_int[g_pos], subjs[g_pos])
        width_active = float(np.mean(width[g_pos]))
    else:
        mae_active = float("nan")
        pb_active = float("nan")
        cov_active = float("nan")
        width_active = float("nan")

    return {
        "mae_subj_eq": subject_equal_mean(ae, subjs),
        "pinball_subj_eq": subject_equal_mean(pb_avg, subjs),
        "pinball_tail_subj_eq": subject_equal_mean(pb_tail, subjs),
        "hit3_subj_eq": subject_equal_mean(hit3, subjs),
        "hit3_float_subj_eq": subject_equal_mean(hit3_float, subjs),
        "cov_int_subj_eq": subject_equal_mean(cov_int, subjs),
        "cov_int_cycle": float(np.mean(cov_int)),
        "early_miss_subj_eq": subject_equal_mean(early_miss, subjs),
        "late_miss_subj_eq": subject_equal_mean(late_miss, subjs),
        "avg_width": float(np.mean(width)),
        "crossing_rate": float(np.mean(crossing)),
        "mae_active_g": mae_active,
        "pinball_active_g": pb_active,
        "cov_int_active_g": cov_active,
        "width_active_g": width_active,
    }


def make_training_arrays(
    train_real: pd.DataFrame,
    train_synth: pd.DataFrame,
    feature_cols: Sequence[str],
    sim_real_weight: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble `(X, y_delta, sample_weight)` strictly from cleanroom training splits."""
    cols = list(feature_cols)
    if sim_real_weight == "real_only":
        df = train_real
        w = np.ones(len(df), dtype=np.float64)
    elif sim_real_weight == "synth_only":
        df = train_synth
        w = np.ones(len(df), dtype=np.float64)
    else:
        real_w = float(sim_real_weight)
        df = pd.concat([train_synth, train_real], axis=0, ignore_index=True)
        w = np.where(df["is_synthetic"].to_numpy(dtype=bool), 1.0, real_w).astype(np.float64)
    X = df[cols].to_numpy(dtype=np.float32)
    y = df["delta_y"].to_numpy(dtype=np.float64)
    return X, y, w


def _eval_model_with_pipeline(
    model: Any,
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    calibrator: MondrianCqrCalibrator | None = None,
    alpha_mode: str = "symmetric",
    residual_mode: str = "relative_to_q50",
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Run model through the locked 6-step guardrail pipeline (Steps 1..6)."""
    cfg = FusionConfig(alpha_mode=alpha_mode, residual_mode=residual_mode)
    pipe = HybridGuardrailPipeline(calibrator=calibrator, config=cfg)
    X = df[list(feature_cols)].to_numpy(dtype=np.float32)
    raw_d = model.predict(X)
    q_lo_s = df["q12_stat" if alpha_mode == "asymmetric" else "q10_stat"].to_numpy(dtype=np.float64)
    q_50_s = df["q50_stat"].to_numpy(dtype=np.float64)
    q_hi_s = df["q92_stat" if alpha_mode == "asymmetric" else "q90_stat"].to_numpy(dtype=np.float64)
    sig = df["sigma_post"].to_numpy(dtype=np.float64)
    neff = df["n_eff"].to_numpy(dtype=np.float64)
    sd_eb = df["stat.sd_raw_eb"].to_numpy(dtype=np.float64)

    n = len(df)
    lo_out = np.empty(n, dtype=np.float64)
    mid_out = np.empty(n, dtype=np.float64)
    hi_out = np.empty(n, dtype=np.float64)
    n_ood = 0
    n_clip = 0
    w_ml_sum = 0.0
    n_active = 0
    for i in range(n):
        s1 = stage1_from_values(
            q_lo_stat=float(q_lo_s[i]),
            q_50_stat=float(q_50_s[i]),
            q_hi_stat=float(q_hi_s[i]),
            sigma_post=float(sig[i]),
            n_eff=float(neff[i]),
            sd_raw_eb=float(sd_eb[i]),
            config=cfg,
        )
        res = pipe.run_single(s1, raw_d[i])
        lo_out[i] = res.lower_continuous
        mid_out[i] = res.pred_continuous
        hi_out[i] = res.upper_continuous
        if s1.g_gate > 0.0:
            n_active += 1
            w_ml_sum += res.w_ml
            if res.clip_applied:
                n_clip += 1
            if res.degradation_level.value == "adaptive-v2-fallback":
                n_ood += 1

    a_lo = 0.12 if alpha_mode == "asymmetric" else 0.10
    a_hi = 0.08 if alpha_mode == "asymmetric" else 0.10
    metrics = evaluate_predictions(df, lo_out, mid_out, hi_out, alpha_lo=a_lo, alpha_hi=a_hi)
    metrics["ood_count"] = float(n_ood)
    metrics["clip_count"] = float(n_clip)
    metrics["w_ml_mean"] = (w_ml_sum / n_active) if n_active > 0 else 0.0
    return metrics, lo_out, mid_out, hi_out


def _fit_calibrator_on_cal_real(
    model: Any,
    cal_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    alpha_lo: float,
    alpha_hi: float,
    alpha_mode: str,
    residual_mode: str = "relative_to_q50",
    fit_coldstart_slot: bool = True,
    seed: int = 42,
) -> MondrianCqrCalibrator:
    """Fit Mondrian CQR-r STRICTLY on `cal_real` after Steps 1..4 (Pre-CQR clipping + sort #1)."""
    cfg = FusionConfig(alpha_mode=alpha_mode, residual_mode=residual_mode)
    pipe = HybridGuardrailPipeline(calibrator=None, config=cfg)
    lo_col = "q12_stat" if alpha_mode == "asymmetric" else "q10_stat"
    hi_col = "q92_stat" if alpha_mode == "asymmetric" else "q90_stat"
    # Calibrate active buckets on rows with g > 0 (where residual model participates)
    active_df = cal_df[cal_df["ml_gate_g"] > 0.0].reset_index(drop=True)
    if len(active_df) < 30:
        active_df = cal_df.reset_index(drop=True)
    X = active_df[list(feature_cols)].to_numpy(dtype=np.float32)
    raw_d = model.predict(X)
    q_lo_p, q_50_p, q_hi_p, _ = pipe.run_pre_cqr_batch(
        q_lo_stat=active_df[lo_col].to_numpy(dtype=np.float64),
        q_50_stat=active_df["q50_stat"].to_numpy(dtype=np.float64),
        q_hi_stat=active_df[hi_col].to_numpy(dtype=np.float64),
        sigma_post=active_df["sigma_post"].to_numpy(dtype=np.float64),
        n_eff=active_df["n_eff"].to_numpy(dtype=np.float64),
        sd_raw_eb=active_df["stat.sd_raw_eb"].to_numpy(dtype=np.float64),
        raw_deltas=raw_d,
    )
    fit_cfg = CalibrationFitConfig(
        alpha_lo=alpha_lo,
        alpha_hi=alpha_hi,
        shrinkage_prior_users=30.0,
        seed=seed,
    )
    cal_obj = MondrianCqrCalibrator.fit(
        y_true=active_df["y_true"].to_numpy(dtype=np.float64),
        q_lo_pre=q_lo_p,
        q_50_pre=q_50_p,
        q_hi_pre=q_hi_p,
        sd_raw_eb=active_df["stat.sd_raw_eb"].to_numpy(dtype=np.float64),
        subject_ids=active_df["global_subject_id"].to_numpy(),
        config=fit_cfg,
    )
    if fit_coldstart_slot:
        cold_df = cal_df[cal_df["ml_gate_g"] <= 0.0].reset_index(drop=True)
        if len(cold_df) >= 20:
            cal_obj.fit_coldstart(
                y_true=cold_df["y_true"].to_numpy(dtype=np.float64),
                q_lo_stat=cold_df[lo_col].to_numpy(dtype=np.float64),
                q_hi_stat=cold_df[hi_col].to_numpy(dtype=np.float64),
                subject_ids=cold_df["global_subject_id"].to_numpy(),
            )
    return cal_obj


def _record_run(
    *,
    shard: str,
    family: str,
    config_id: str,
    feature_set: str,
    sim_real_weight: str,
    seed: int,
    params: dict[str, Any],
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    size_bytes: int,
    fit_seconds: float,
) -> dict[str, Any]:
    return {
        "shard": shard,
        "family": family,
        "config_id": config_id,
        "feature_set": feature_set,
        "sim_real_weight": sim_real_weight,
        "seed": seed,
        "params_json": json.dumps(params, sort_keys=True),
        "size_bytes": int(size_bytes),
        "size_kb": round(size_bytes / 1024.0, 3),
        "fit_seconds": round(fit_seconds, 3),
        "train_mae": train_metrics["mae_subj_eq"],
        "val_mae": val_metrics["mae_subj_eq"],
        "gen_gap_mae": val_metrics["mae_subj_eq"] - train_metrics["mae_subj_eq"],
        "train_pinball": train_metrics["pinball_subj_eq"],
        "val_pinball": val_metrics["pinball_subj_eq"],
        "gen_gap_pinball": val_metrics["pinball_subj_eq"] - train_metrics["pinball_subj_eq"],
        "val_pinball_tail": val_metrics["pinball_tail_subj_eq"],
        "val_hit3": val_metrics["hit3_subj_eq"],
        "val_cov_int_subj": val_metrics["cov_int_subj_eq"],
        "val_cov_int_cycle": val_metrics["cov_int_cycle"],
        "val_early_miss": val_metrics["early_miss_subj_eq"],
        "val_late_miss": val_metrics["late_miss_subj_eq"],
        "val_avg_width": val_metrics["avg_width"],
        "val_crossing_rate": val_metrics["crossing_rate"],
        "val_mae_active_g": val_metrics["mae_active_g"],
        "val_pinball_active_g": val_metrics["pinball_active_g"],
        "val_cov_int_active_g": val_metrics["cov_int_active_g"],
        "val_width_active_g": val_metrics["width_active_g"],
        "val_ood_count": val_metrics.get("ood_count", 0.0),
        "val_clip_count": val_metrics.get("clip_count", 0.0),
        "val_w_ml_mean": val_metrics.get("w_ml_mean", 0.0),
    }


def run_baselines_shard(tables: dict[str, pd.DataFrame], out_dir: Path) -> Path:
    val_df = tables["val_real"]
    tr_df = tables["train_real"]
    records: list[dict[str, Any]] = []

    # 1. stat-v1 baseline
    m_v1 = evaluate_predictions(
        val_df,
        val_df["v1_lower"].to_numpy(dtype=np.float64),
        val_df["v1_pred"].to_numpy(dtype=np.float64),
        val_df["v1_upper"].to_numpy(dtype=np.float64),
        alpha_lo=0.10,
        alpha_hi=0.10,
    )
    records.append(
        _record_run(
            shard="baselines",
            family="stat_v1",
            config_id="stat_v1_frozen",
            feature_set="none",
            sim_real_weight="none",
            seed=0,
            params={},
            train_metrics=m_v1,
            val_metrics=m_v1,
            size_bytes=0,
            fit_seconds=0.0,
        )
    )

    # 2. adaptive_v2 raw (symmetric 0.10/0.90 & asymmetric 0.12/0.92)
    for mode, lo_c, hi_c, alo, ahi in [
        ("sym", "q10_stat", "q90_stat", 0.10, 0.10),
        ("asym", "q12_stat", "q92_stat", 0.12, 0.08),
    ]:
        mt = evaluate_predictions(
            tr_df,
            tr_df[lo_c].to_numpy(dtype=np.float64),
            tr_df["q50_stat"].to_numpy(dtype=np.float64),
            tr_df[hi_c].to_numpy(dtype=np.float64),
            alpha_lo=alo,
            alpha_hi=ahi,
        )
        mv = evaluate_predictions(
            val_df,
            val_df[lo_c].to_numpy(dtype=np.float64),
            val_df["q50_stat"].to_numpy(dtype=np.float64),
            val_df[hi_c].to_numpy(dtype=np.float64),
            alpha_lo=alo,
            alpha_hi=ahi,
        )
        records.append(
            _record_run(
                shard="baselines",
                family="adaptive_v2",
                config_id=f"adaptive_v2_raw_{mode}",
                feature_set="none",
                sim_real_weight="none",
                seed=0,
                params={"alpha_mode": mode},
                train_metrics=mt,
                val_metrics=mv,
                size_bytes=748,
                fit_seconds=0.0,
            )
        )

    out_path = out_dir / "shards" / "baselines.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out_path, index=False)
    print(f"[baselines] Saved {len(records)} rows -> {out_path}", flush=True)
    return out_path


def _catboost_configs(smoke: bool, *, domain_safe_simreal: bool = False) -> list[tuple[str, str, str, dict[str, Any]]]:
    """Return list of `(config_id, feature_set, sim_real_weight, params)`."""
    if smoke:
        return [
            ("cb_d4_t40_l2_15_w16_core7", "core7", "16.0", {"depth": 4, "iterations": 40, "l2_leaf_reg": 15.0, "learning_rate": 0.06}),
            ("cb_d3_t40_l2_15_real_core7", "core7", "real_only", {"depth": 3, "iterations": 40, "l2_leaf_reg": 15.0, "learning_rate": 0.06}),
        ]
    cfgs: list[tuple[str, str, str, dict[str, Any]]] = []
    if domain_safe_simreal:
        # Iter 3: strictly core7 + joint Sim+Real (w in {4, 8, 16}) for general-pop & PCOS safety
        combos = [
            (3, 40, 15.0),
            (3, 80, 15.0),
            (3, 100, 30.0),
            (4, 80, 15.0),
            (4, 100, 15.0),
            (4, 100, 30.0),
        ]
        for d, t, l2 in combos:
            for w in ("4.0", "8.0", "16.0"):
                cfgs.append((f"cb_sr_d{d}_t{t}_l2_{int(l2)}_w{int(float(w))}", "core7", w, {"depth": d, "iterations": t, "l2_leaf_reg": l2, "learning_rate": 0.06}))
        return cfgs
    # Iter 1a: (D, T) capacity grid at l2=15, sim_real_weight=16.0
    for d in (3, 4, 5):
        for t in (40, 80, 100, 150):
            cfgs.append((f"cb_d{d}_t{t}_l2_15_w16", "core7", "16.0", {"depth": d, "iterations": t, "l2_leaf_reg": 15.0, "learning_rate": 0.06}))
    # Iter 1b: l2_leaf_reg sweep at D=4, T=100, w=16.0
    for l2 in (5.0, 30.0):
        cfgs.append((f"cb_d4_t100_l2_{int(l2)}_w16", "core7", "16.0", {"depth": 4, "iterations": 100, "l2_leaf_reg": l2, "learning_rate": 0.06}))
    # Iter 1c: sim_real_weight sweep at D=4, T=100, l2=15
    for w in ("real_only", "4.0", "8.0", "64.0", "synth_only"):
        cfgs.append((f"cb_d4_t100_l2_15_w_{w}", "core7", w, {"depth": 4, "iterations": 100, "l2_leaf_reg": 15.0, "learning_rate": 0.06}))
    # Iter 2: feature ablations at D=4, T=80, l2=15, w=16.0 and real_only
    for fs in ("core7_plus_lag2", "pruned5_no_age", "pruned4_core"):
        cfgs.append((f"cb_ablate_{fs}_d4_t80_w16", fs, "16.0", {"depth": 4, "iterations": 80, "l2_leaf_reg": 15.0, "learning_rate": 0.06}))
        cfgs.append((f"cb_ablate_{fs}_d4_t80_real", fs, "real_only", {"depth": 4, "iterations": 80, "l2_leaf_reg": 15.0, "learning_rate": 0.06}))
    return cfgs


def run_catboost_shard(
    tables: dict[str, pd.DataFrame],
    seeds: Sequence[int],
    out_dir: Path,
    *,
    smoke: bool = False,
    domain_safe_simreal: bool = False,
    n_threads: int = 4,
) -> Path:
    train_real, train_synth, val_real = tables["train_real"], tables["train_synthetic"], tables["val_real"]
    records: list[dict[str, Any]] = []
    cfgs = _catboost_configs(smoke, domain_safe_simreal=domain_safe_simreal)
    print(f"[catboost] Running {len(cfgs)} configs x {len(seeds)} seeds = {len(cfgs)*len(seeds)} fits ...", flush=True)

    for ci, (cid, fs, w_tag, params) in enumerate(cfgs, 1):
        cols = FEATURE_SETS[fs]
        X_tr, y_tr, w_tr = make_training_arrays(train_real, train_synth, cols, w_tag)
        for seed in seeds:
            t0 = time.perf_counter()
            mdl = CatBoostMqModel(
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
            mdl.fit(X_tr, y_tr, sample_weight=w_tr, feature_names=cols)
            fit_s = time.perf_counter() - t0
            mt, _, _, _ = _eval_model_with_pipeline(mdl, train_real, cols, alpha_mode="symmetric")
            mv, _, _, _ = _eval_model_with_pipeline(mdl, val_real, cols, alpha_mode="symmetric")
            sz = mdl.estimate_piqb_size_bytes()
            records.append(
                _record_run(
                    shard="catboost",
                    family="catboost_mq",
                    config_id=cid,
                    feature_set=fs,
                    sim_real_weight=w_tag,
                    seed=int(seed),
                    params=params,
                    train_metrics=mt,
                    val_metrics=mv,
                    size_bytes=sz,
                    fit_seconds=fit_s,
                )
            )
        print(f"  [{ci}/{len(cfgs)}] {cid} last_val_pinball={records[-1]['val_pinball']:.4f} val_mae={records[-1]['val_mae']:.4f} size={records[-1]['size_kb']:.1f}KB", flush=True)

    out_path = out_dir / "shards" / "catboost.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out_path, index=False)
    print(f"[catboost] Saved {len(records)} rows -> {out_path}", flush=True)
    return out_path


def _lgbm_configs(smoke: bool, *, domain_safe_simreal: bool = False) -> list[tuple[str, str, str, dict[str, Any]]]:
    if smoke:
        return [
            ("lgbm_d3_t40_l15_mc40_w16", "core7", "16.0", {"max_depth": 3, "num_leaves": 7, "n_estimators": 40, "reg_lambda": 15.0, "min_child_samples": 40}),
        ]
    cfgs: list[tuple[str, str, str, dict[str, Any]]] = []
    if domain_safe_simreal:
        for d, leaves, t, mc in ((3, 7, 40, 40), (3, 7, 80, 40), (3, 7, 80, 60), (4, 15, 80, 60)):
            for w in ("4.0", "8.0", "16.0"):
                cfgs.append((f"lgbm_sr_d{d}_t{t}_mc{mc}_w{int(float(w))}", "core7", w, {"max_depth": d, "num_leaves": leaves, "n_estimators": t, "reg_lambda": 15.0, "min_child_samples": mc}))
        return cfgs
    for d, leaves in ((3, 7), (4, 15)):
        for t in (40, 80, 100):
            cfgs.append((f"lgbm_d{d}_t{t}_l15_mc40_w16", "core7", "16.0", {"max_depth": d, "num_leaves": leaves, "n_estimators": t, "reg_lambda": 15.0, "min_child_samples": 40}))
    for reg in (5.0, 15.0):
        for mc in (30, 60):
            cfgs.append((f"lgbm_d3_t80_l{int(reg)}_mc{mc}_w16", "core7", "16.0", {"max_depth": 3, "num_leaves": 7, "n_estimators": 80, "reg_lambda": reg, "min_child_samples": mc}))
    for w in ("real_only", "64.0"):
        cfgs.append((f"lgbm_d3_t80_l15_mc40_w_{w}", "core7", w, {"max_depth": 3, "num_leaves": 7, "n_estimators": 80, "reg_lambda": 15.0, "min_child_samples": 40}))
    return cfgs


def run_lgbm_shard(
    tables: dict[str, pd.DataFrame],
    seeds: Sequence[int],
    out_dir: Path,
    *,
    smoke: bool = False,
    domain_safe_simreal: bool = False,
    n_jobs: int = 4,
) -> Path:
    train_real, train_synth, val_real = tables["train_real"], tables["train_synthetic"], tables["val_real"]
    records: list[dict[str, Any]] = []
    cfgs = _lgbm_configs(smoke, domain_safe_simreal=domain_safe_simreal)
    print(f"[lgbm] Running {len(cfgs)} configs x {len(seeds)} seeds = {len(cfgs)*len(seeds)} fits ...", flush=True)

    for ci, (cid, fs, w_tag, params) in enumerate(cfgs, 1):
        cols = FEATURE_SETS[fs]
        X_tr, y_tr, w_tr = make_training_arrays(train_real, train_synth, cols, w_tag)
        for seed in seeds:
            t0 = time.perf_counter()
            mdl = LgbmMqModel(
                LgbmMqConfig(
                    max_depth=int(params["max_depth"]),
                    num_leaves=int(params["num_leaves"]),
                    n_estimators=int(params["n_estimators"]),
                    reg_lambda=float(params["reg_lambda"]),
                    min_child_samples=int(params["min_child_samples"]),
                    quantiles=QUANTILES_SYM,
                    seed=int(seed),
                    n_jobs=n_jobs,
                )
            )
            mdl.fit(X_tr, y_tr, sample_weight=w_tr, feature_names=cols)
            fit_s = time.perf_counter() - t0
            mt, _, _, _ = _eval_model_with_pipeline(mdl, train_real, cols, alpha_mode="symmetric")
            mv, _, _, _ = _eval_model_with_pipeline(mdl, val_real, cols, alpha_mode="symmetric")
            sz = mdl.estimate_compact_size_bytes()
            records.append(
                _record_run(
                    shard="lgbm",
                    family="lgbm_mq",
                    config_id=cid,
                    feature_set=fs,
                    sim_real_weight=w_tag,
                    seed=int(seed),
                    params=params,
                    train_metrics=mt,
                    val_metrics=mv,
                    size_bytes=sz,
                    fit_seconds=fit_s,
                )
            )
        print(f"  [{ci}/{len(cfgs)}] {cid} last_val_pinball={records[-1]['val_pinball']:.4f} val_mae={records[-1]['val_mae']:.4f} size={records[-1]['size_kb']:.1f}KB", flush=True)

    out_path = out_dir / "shards" / "lgbm.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out_path, index=False)
    print(f"[lgbm] Saved {len(records)} rows -> {out_path}", flush=True)
    return out_path


def run_linear_mlp_shard(
    tables: dict[str, pd.DataFrame],
    seeds: Sequence[int],
    out_dir: Path,
    *,
    smoke: bool = False,
    domain_safe_simreal: bool = False,
) -> Path:
    train_real, train_synth, val_real = tables["train_real"], tables["train_synthetic"], tables["val_real"]
    records: list[dict[str, Any]] = []
    cols = FEATURE_SETS["core7"]

    lin_alphas = (0.1,) if smoke else (0.01, 0.1, 1.0, 10.0)
    lin_weights = ("16.0",) if smoke else (("4.0", "8.0", "16.0") if domain_safe_simreal else ("real_only", "16.0"))
    for w_tag in lin_weights:
        X_tr, y_tr, w_tr = make_training_arrays(train_real, train_synth, cols, w_tag)
        for alpha in lin_alphas:
            cid = f"lin_a{alpha}_w_{w_tag}"
            for seed in seeds:
                t0 = time.perf_counter()
                mdl = LinearResidualModel(LinearResidualConfig(l2_alpha=alpha, quantiles=QUANTILES_SYM, seed=int(seed)))
                mdl.fit(X_tr, y_tr, sample_weight=w_tr, feature_names=cols)
                fit_s = time.perf_counter() - t0
                mt, _, _, _ = _eval_model_with_pipeline(mdl, train_real, cols, alpha_mode="symmetric")
                mv, _, _, _ = _eval_model_with_pipeline(mdl, val_real, cols, alpha_mode="symmetric")
                records.append(
                    _record_run(
                        shard="linear_mlp",
                        family="linear_residual",
                        config_id=cid,
                        feature_set="core7",
                        sim_real_weight=w_tag,
                        seed=int(seed),
                        params={"l2_alpha": alpha},
                        train_metrics=mt,
                        val_metrics=mv,
                        size_bytes=mdl.estimate_compact_size_bytes(),
                        fit_seconds=fit_s,
                    )
                )

    mlp_shapes = ((16, 8),) if smoke else ((32, 16), (16, 8))
    mlp_wds = (1e-2,) if smoke else ((1e-2, 5e-2) if domain_safe_simreal else (1e-3, 1e-2, 5e-2))
    mlp_weights = ("real_only",) if smoke else (("4.0", "8.0", "16.0") if domain_safe_simreal else ("real_only", "16.0"))
    mlp_epochs = 12 if smoke else (35 if domain_safe_simreal else 50)
    for w_tag in mlp_weights:
        X_tr, y_tr, w_tr = make_training_arrays(train_real, train_synth, cols, w_tag)
        for hs in mlp_shapes:
            for wd in mlp_wds:
                cid = f"mlp_{hs[0]}x{hs[1]}_wd{wd}_w_{w_tag}"
                for seed in seeds:
                    t0 = time.perf_counter()
                    mdl = MlpResidualModel(
                        MlpResidualConfig(
                            hidden_sizes=hs,
                            weight_decay=wd,
                            epochs=mlp_epochs,
                            quantiles=QUANTILES_SYM,
                            seed=int(seed),
                        )
                    )
                    mdl.fit(X_tr, y_tr, sample_weight=w_tr, feature_names=cols)
                    fit_s = time.perf_counter() - t0
                    mt, _, _, _ = _eval_model_with_pipeline(mdl, train_real, cols, alpha_mode="symmetric")
                    mv, _, _, _ = _eval_model_with_pipeline(mdl, val_real, cols, alpha_mode="symmetric")
                    records.append(
                        _record_run(
                            shard="linear_mlp",
                            family="mlp_residual",
                            config_id=cid,
                            feature_set="core7",
                            sim_real_weight=w_tag,
                            seed=int(seed),
                            params={"hidden_sizes": list(hs), "weight_decay": wd, "epochs": mlp_epochs},
                            train_metrics=mt,
                            val_metrics=mv,
                            size_bytes=mdl.estimate_compact_size_bytes(),
                            fit_seconds=fit_s,
                        )
                    )

    out_path = out_dir / "shards" / "linear_mlp.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out_path, index=False)
    print(f"[linear_mlp] Saved {len(records)} rows -> {out_path}", flush=True)
    return out_path


def _build_manifest_for_catboost(
    model_id: str,
    bundle_bytes: bytes,
    bundle: Any,
    feature_cols: Sequence[str],
) -> BundleManifest:
    sha_hex = hashlib.sha256(bundle_bytes).hexdigest()
    entries = tuple(
        FeatureSchemaEntry(
            slot=i,
            key=key,
            source="profile" if key.startswith("profile.") else "statistical_state",
            signal_kind="flag" if key == "profile.age_is_missing" else "numeric",
            required=(key != "profile.age_years"),
            nan_treatment="AsFalse",
            missing_encoding="zero_one" if key == "profile.age_is_missing" else "nan",
            family=DEFAULT_FEATURE_FAMILIES.get(key, "recent_rhythm"),
            fallback_value=1.0 if key == "profile.age_is_missing" else None,
        )
        for i, key in enumerate(feature_cols)
    )
    canary_base = [-1.5, 2.8, 2.0, 6.0, 0.05, 29.0, 0.0]
    if len(feature_cols) <= 7:
        canary_in = tuple(canary_base[: len(feature_cols)])
    else:
        canary_in = tuple(canary_base + [0.5] * (len(feature_cols) - 7))
    canary_out = eval_oblivious_tree_f32(bundle, canary_in)
    return BundleManifest(
        bundle_schema_version="1.0.0",
        model_id=model_id,
        model_version="1.0.0",
        engine_id="hybrid_edge_ai_v1",
        base_engine_id="statistical_adaptive_v2",
        min_host_domain_semver="4.0.1",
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
            "gating_type": "cubic_hermite_n_eff",
            "clamp_sigma_mult": bundle.calibration.clamp_sigma_mult,
            "sigma_ml_floor_ratio": bundle.calibration.sigma_floor_ratio,
            "lambda_var": bundle.calibration.lambda_var,
        },
        artifacts={
            "weights_file": "weights.piqb",
            "weights_size_bytes": len(bundle_bytes),
            "weights_sha256": sha_hex,
        },
        canary_self_test=CanarySelfTest(
            input_f32=canary_in,
            expected_raw_q=tuple(float(v) for v in canary_out),
            tolerance=1e-12,
        ),
        provenance={
            "clean_room_verified": True,
            "training_sources": ["synthetic_biphasic_v1", "utah_creighton_cc_by_nc"],
            "exported_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )


def finalize_and_freeze(
    tables: dict[str, pd.DataFrame],
    out_dir: Path,
    candidates_dir: Path,
    *,
    fit_coldstart_slot: bool = True,
) -> dict[str, Any]:
    """Aggregate all shard CSVs, select top Val-real finalists, calibrate on cal_real, freeze artifacts."""
    shard_files = sorted((out_dir / "shards").glob("*.csv"))
    if not shard_files:
        raise FileNotFoundError(f"No shard CSVs found in {out_dir / 'shards'}")
    runs_df = pd.concat([pd.read_csv(p) for p in shard_files], axis=0, ignore_index=True)
    runs_csv = out_dir / "experiment_runs.csv"
    runs_df.to_csv(runs_csv, index=False)

    # Multi-seed aggregation grouped by config_id
    agg = (
        runs_df.groupby(["family", "config_id", "feature_set", "sim_real_weight", "params_json"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            size_kb=("size_kb", "mean"),
            val_pinball_mean=("val_pinball", "mean"),
            val_pinball_std=("val_pinball", "std"),
            val_pinball_worst=("val_pinball", "max"),
            val_mae_mean=("val_mae", "mean"),
            val_mae_std=("val_mae", "std"),
            val_mae_worst=("val_mae", "max"),
            gen_gap_pinball_mean=("gen_gap_pinball", "mean"),
            gen_gap_mae_mean=("gen_gap_mae", "mean"),
            val_cov_int_subj_mean=("val_cov_int_subj", "mean"),
            val_crossing_max=("val_crossing_rate", "max"),
        )
        .fillna(0.0)
        .sort_values(["val_pinball_mean", "val_mae_mean"])
        .reset_index(drop=True)
    )

    candidates_dir.mkdir(parents=True, exist_ok=True)
    train_real = tables["train_real"]
    train_synth = tables["train_synthetic"]
    val_real = tables["val_real"]
    cal_real = tables["cal_real"]

    finalists_summary: list[dict[str, Any]] = []

    # Always include stat-v1 & adaptive_v2 baselines
    class _ZeroModel:
        family = "adaptive_v2_only"

        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.zeros((X.shape[0], 3), dtype=np.float64)

    zero_mdl = _ZeroModel()
    # Fit CQR-r for adaptive_v2 baseline (asym vs sym lattice check on val_real)
    ada_cqr_check: dict[str, Any] = {}
    for label, alo, ahi, mode in [
        ("asym_012_008", 0.12, 0.08, "asymmetric"),
        ("sym_010_010", 0.10, 0.10, "symmetric"),
    ]:
        cal_ada = _fit_calibrator_on_cal_real(
            zero_mdl,
            cal_real,
            FEATURE_SETS["core7"],
            alpha_lo=alo,
            alpha_hi=ahi,
            alpha_mode=mode,
            residual_mode="relative_to_each_quantile",
            fit_coldstart_slot=fit_coldstart_slot,
        )
        mv_ada, _, _, _ = _eval_model_with_pipeline(
            zero_mdl,
            val_real,
            FEATURE_SETS["core7"],
            calibrator=cal_ada,
            alpha_mode=mode,
            residual_mode="relative_to_each_quantile",
        )
        ada_cqr_check[label] = mv_ada
        if label == "asym_012_008":
            ada_dir = candidates_dir / "adaptive_v2_cqr"
            ada_dir.mkdir(parents=True, exist_ok=True)
            cal_ada.save(ada_dir / "calibrator.json")
            (ada_dir / "candidate_meta.json").write_text(
                json.dumps(
                    {
                        "candidate_id": "adaptive_v2_cqr",
                        "family": "adaptive_v2",
                        "feature_set": "none",
                        "alpha_mode": mode,
                        "residual_mode": "relative_to_each_quantile",
                        "alphas": [alo, ahi],
                        "val_metrics_post_cqr": mv_ada,
                        "coldstart_cqr": cal_ada.cold_stats,
                        "bucket_stats": cal_ada.bucket_stats,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    finalists_summary.append({"candidate_id": "stat_v1", "family": "stat_v1", "note": "Built-in frozen v1 baseline"})
    finalists_summary.append({"candidate_id": "adaptive_v2_raw", "family": "adaptive_v2", "note": "Pure adaptive_v2 without CQR-r"})
    finalists_summary.append(
        {
            "candidate_id": "adaptive_v2_cqr",
            "family": "adaptive_v2_cqr",
            "cqr_mode_comparison_val": ada_cqr_check,
        }
    )

    # Pick best Val-real config per ML family (STRICTLY on val_real multi-seed mean Pinball!)
    for fam in ("catboost_mq", "lgbm_mq", "linear_residual", "mlp_residual"):
        sub = agg[agg["family"] == fam]
        if sub.empty:
            continue
        best = sub.iloc[0]
        cid = str(best["config_id"])
        fs = str(best["feature_set"])
        w_tag = str(best["sim_real_weight"])
        params = json.loads(str(best["params_json"]))
        cols = FEATURE_SETS[fs]
        X_tr, y_tr, w_tr = make_training_arrays(train_real, train_synth, cols, w_tag)

        # Canonical freeze seed 42 (multi-seed stability already recorded in agg)
        if fam == "catboost_mq":
            mdl: Any = CatBoostMqModel(
                CatBoostMqConfig(
                    depth=int(params["depth"]),
                    iterations=int(params["iterations"]),
                    l2_leaf_reg=float(params["l2_leaf_reg"]),
                    learning_rate=float(params["learning_rate"]),
                    quantiles=QUANTILES_SYM,
                    seed=42,
                    thread_count=4,
                )
            )
        elif fam == "lgbm_mq":
            mdl = LgbmMqModel(
                LgbmMqConfig(
                    max_depth=int(params["max_depth"]),
                    num_leaves=int(params["num_leaves"]),
                    n_estimators=int(params["n_estimators"]),
                    reg_lambda=float(params["reg_lambda"]),
                    min_child_samples=int(params["min_child_samples"]),
                    quantiles=QUANTILES_SYM,
                    seed=42,
                    n_jobs=4,
                )
            )
        elif fam == "linear_residual":
            mdl = LinearResidualModel(
                LinearResidualConfig(l2_alpha=float(params["l2_alpha"]), quantiles=QUANTILES_SYM, seed=42)
            )
        else:
            mdl = MlpResidualModel(
                MlpResidualConfig(
                    hidden_sizes=tuple(params["hidden_sizes"]),
                    weight_decay=float(params["weight_decay"]),
                    epochs=int(params["epochs"]),
                    quantiles=QUANTILES_SYM,
                    seed=42,
                )
            )
        mdl.fit(X_tr, y_tr, sample_weight=w_tr, feature_names=cols)

        # Compare asymmetric 0.12/0.08 vs symmetric 0.10/0.10 Mondrian CQR-r fitted on cal_real, checked on val_real
        cqr_cmp: dict[str, Any] = {}
        cal_objs: dict[str, MondrianCqrCalibrator] = {}
        for label, alo, ahi, mode in [
            ("asym_012_008", 0.12, 0.08, "asymmetric"),
            ("sym_010_010", 0.10, 0.10, "symmetric"),
        ]:
            cal_obj = _fit_calibrator_on_cal_real(
                mdl, cal_real, cols, alpha_lo=alo, alpha_hi=ahi, alpha_mode=mode, residual_mode="relative_to_q50", fit_coldstart_slot=fit_coldstart_slot
            )
            mv_cal, _, _, _ = _eval_model_with_pipeline(
                mdl, val_real, cols, calibrator=cal_obj, alpha_mode=mode, residual_mode="relative_to_q50"
            )
            cqr_cmp[label] = mv_cal
            cal_objs[label] = cal_obj

        # Default per Blueprint Conflict #4: asymmetric 0.12/0.08
        chosen_cal_label = "asym_012_008"
        chosen_cal = cal_objs[chosen_cal_label]
        c_dir = candidates_dir / fam
        c_dir.mkdir(parents=True, exist_ok=True)
        mdl.save(c_dir)
        chosen_cal.save(c_dir / "calibrator.json")
        cal_objs["sym_010_010"].save(c_dir / "calibrator_sym.json")

        extra: dict[str, Any] = {}
        if fam == "catboost_mq":
            bundle = mdl.to_piqb_bundle(chosen_cal.calibration, leaf_dtype=LEAF_DTYPE_FP32, include_leaf_weights=True)
            piqb_bytes = serialize_piqb_v1(bundle)
            (c_dir / "weights.piqb").write_bytes(piqb_bytes)
            manifest = _build_manifest_for_catboost(f"hybrid_mq_{cid}", piqb_bytes, bundle, cols)
            (c_dir / "manifest.json").write_text(manifest.to_json(), encoding="utf-8")
            parity = mdl.verify_piqb_parity(val_real[list(cols)].to_numpy(dtype=np.float32), bundle, tol=1e-5)
            extra["piqb_bytes"] = len(piqb_bytes)
            extra["piqb_sha256"] = manifest.artifacts["weights_sha256"]
            extra["piqb_parity"] = parity

        meta_payload = {
            "candidate_id": fam,
            "family": fam,
            "selected_config_id": cid,
            "feature_set": fs,
            "feature_cols": list(cols),
            "sim_real_weight": w_tag,
            "params": params,
            "val_multiseed_summary": best.to_dict(),
            "chosen_cqr_mode": chosen_cal_label,
            "residual_mode": "relative_to_q50",
            "coldstart_cqr": chosen_cal.cold_stats,
            "cqr_mode_comparison_val": cqr_cmp,
            "bucket_stats": chosen_cal.bucket_stats,
            **extra,
        }
        (c_dir / "candidate_meta.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        finalists_summary.append(meta_payload)
        print(
            f"[finalize] Froze {fam} ({cid}): val_pb_mean={best['val_pinball_mean']:.4f}±{best['val_pinball_std']:.4f}, "
            f"val_mae_mean={best['val_mae_mean']:.4f}, gen_gap_pb={best['gen_gap_pinball_mean']:+.4f}, "
            f"asym_cov={cqr_cmp['asym_012_008']['cov_int_subj_eq']:.3f}, sym_cov={cqr_cmp['sym_010_010']['cov_int_subj_eq']:.3f}",
            flush=True,
        )

    summary = {
        "selection_split": "val_real_only",
        "calibration_split": "cal_real_only",
        "test_real_accessed": False,
        "total_runs": int(len(runs_df)),
        "total_configs": int(len(agg)),
        "leaderboard_top15": agg.head(15).to_dict(orient="records"),
        "family_best": agg.groupby("family", as_index=False).first().to_dict(orient="records"),
        "finalists": finalists_summary,
    }
    summary_path = out_dir / "val_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[finalize] Wrote {runs_csv} ({len(runs_df)} runs) and {summary_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="PeriodIQ ML Phase 2 Experiment Runner (Zero-Leakage)")
    parser.add_argument("--data-dir", type=Path, default=_CODING_ROOT / "data" / "processed")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional reusable causal feature cache dir")
    parser.add_argument("--out-dir", type=Path, default=_CODING_ROOT / "reports" / "experiments")
    parser.add_argument("--candidates-dir", type=Path, default=_CODING_ROOT / "artifacts" / "candidates")
    parser.add_argument("--shard", choices=("baselines", "catboost", "lgbm", "linear_mlp", "all"), default="all")
    parser.add_argument("--seeds", type=str, default="42,101,202,303,404")
    parser.add_argument("--smoke", action="store_true", help="Fast 1-seed local smoke test")
    parser.add_argument("--full", action="store_true", help="Full multi-seed sweep")
    parser.add_argument("--domain-safe-simreal", action="store_true", help="Iter 3: strictly core7 + Sim+Real w in {4,8,16}")
    parser.add_argument("--no-coldstart-cqr", action="store_true", help="Keep Blueprint-strict Level 0-B uncalibrated coldstart")
    parser.add_argument("--finalize", action="store_true", help="Aggregate shards, calibrate on cal_real, freeze")
    parser.add_argument("--threads", type=int, default=max(2, min(8, os.cpu_count() or 4)))
    args = parser.parse_args()

    seeds = (42,) if args.smoke else tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir if args.cache_dir is not None else (args.out_dir / "feature_cache")
    tables = load_or_build_feature_cache(args.data_dir, cache_dir)
    fit_cs = not args.no_coldstart_cqr

    if args.finalize and not args.smoke:
        finalize_and_freeze(tables, args.out_dir, args.candidates_dir, fit_coldstart_slot=fit_cs)
        return

    if args.smoke or args.shard in ("baselines", "all"):
        run_baselines_shard(tables, args.out_dir)
    if args.smoke or args.shard in ("catboost", "all"):
        run_catboost_shard(tables, seeds, args.out_dir, smoke=args.smoke, domain_safe_simreal=args.domain_safe_simreal, n_threads=args.threads)
    if args.smoke or args.shard in ("lgbm", "all"):
        run_lgbm_shard(tables, seeds, args.out_dir, smoke=args.smoke, domain_safe_simreal=args.domain_safe_simreal, n_jobs=args.threads)
    if args.smoke or args.shard in ("linear_mlp", "all"):
        run_linear_mlp_shard(tables, seeds, args.out_dir, smoke=args.smoke, domain_safe_simreal=args.domain_safe_simreal)

    if args.smoke or args.shard == "all":
        finalize_and_freeze(tables, args.out_dir, args.candidates_dir, fit_coldstart_slot=fit_cs)


if __name__ == "__main__":
    main()
