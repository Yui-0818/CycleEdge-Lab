# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""v2.0.0 / App v4.1.0 Dual-Track Evaluation Engine.

Strictly separates:
- **Track 1 — Real Clean-Room Zero-Regression Audit** (`Utah Creighton`, all optional signals = None):
  Compares `stat_v1`, `v1_adaptive_v2`, `v2_layer12`, and all frozen v2.0 Dual-Regime ML finalists
  (`hard_n6` & `smooth_n4_6`) overall, at `n < 6`, and at `n >= 6`.
- **Track 2 — Multi-Modal 8-Suite Missingness Benchmark** (`M0_skeleton_only` .. `M7_random_partial`,
  physically isolated under `coding/data/multimodal_sim/`):
  Compares all models overall, `n < 6` vs `n >= 6`, and Regular vs Irregular/PCOS.

Leaves all v1.0.0 evaluation modules completely untouched.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from periodiq_ml.adaptive_v2.engine import AdaptiveEngine, AdaptiveModelState
from periodiq_ml.adaptive_v2.multimodal_fusion import (
    DualRegimePredictor,
    MucusObservation,
    OnboardingPriorInput,
    PpgRhrObservation,
    dual_regime_gate,
    extract_features_v2,
)
from periodiq_ml.adaptive_v2.special_math import norm_cdf, round_half_even
from periodiq_ml.adaptive_v2.stat_v1_baseline import AlgoStats
from periodiq_ml.contracts.schema_v2 import (
    FEATURE_KEYS_V2,
    MODALITY_BIT_DISRUPTOR,
    MODALITY_BIT_MUCUS,
    MODALITY_BIT_PPG_RHR,
    MODALITY_BIT_S1_ONBOARDING,
    MODALITY_BIT_TIMEZONE,
    MODALITY_BIT_WEIGHT_DELTA,
    REGULARITY_CODES,
)
from periodiq_ml.evaluation.metrics import (
    DEFAULT_BOOTSTRAP_B,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_CRPS_HI,
    DEFAULT_CRPS_LO,
    discrete_crps_from_cdf,
    evaluate_coverage_gate,
    paired_cluster_bootstrap_delta,
    point_metrics_array,
    quantile_vector_to_discrete_cdf,
    subject_equal_weights,
    weighted_mean,
)

BENCHMARK_SUITES: tuple[str, ...] = (
    "M0_skeleton_only",
    "M1_onboarding_only",
    "M2_disruptor_only",
    "M3_weight_delta_only",
    "M4_timezone_only",
    "M5_mucus_optin",
    "M6_ppg_rhr_optin",
    "M7_random_partial",
)

_INV_REG_MAP: dict[int, str] = {int(v): k for k, v in REGULARITY_CODES.items()}

# Duck-typed callable: `(x_f32_14dim) -> (q12_or_q10, q50, q92_or_q90)` relative to q50_stat
ResidualPredictFn = Callable[[np.ndarray], Sequence[float]]
BatchResidualPredictFn = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class V2CandidateSpec:
    """Plug-and-play descriptor for a v2.0 evaluation arm."""

    name: str
    kind: str  # "stat_v1" | "v1_adaptive_v2" | "v2_layer12" | "v2_dual_regime_ml"
    regime_gate_mode: str = "hard_n6"  # "hard_n6" | "smooth_n4_6"
    residual_fn: ResidualPredictFn | None = None
    batch_residual_fn: BatchResidualPredictFn | None = None
    residual_mode: str = "from_median"  # "from_median" | "direct_offset"
    asymmetric_80: bool = True
    signal_aware_only: bool = False  # If True, apply Layer 3 ML only when optional signal present
    cqr_centers: tuple[float, ...] = (2.5, 4.5, 8.0)
    cqr_d_lo: tuple[float, ...] = (0.0, 0.0, 0.0)
    cqr_d_hi: tuple[float, ...] = (0.0, 0.0, 0.0)
    cqr_c_scales: tuple[float, ...] = (1.0, 1.0, 1.0)
    lambda_var: float = 0.20
    clip_mult: float = 1.5
    ood_abort_mult: float = 4.0
    ood_abort_abs_days: float = 25.0
    bundle_bytes: int = 0
    feature_keys: tuple[str, ...] = FEATURE_KEYS_V2
    meta: dict[str, Any] = field(default_factory=dict)

    def interp_cqr(self, sd_raw_eb: float) -> tuple[float, float, float]:
        if not math.isfinite(sd_raw_eb):
            mid = len(self.cqr_centers) // 2
            return self.cqr_d_lo[mid], self.cqr_d_hi[mid], self.cqr_c_scales[mid]
        c = np.asarray(self.cqr_centers, dtype=np.float64)
        return (
            float(np.interp(sd_raw_eb, c, np.asarray(self.cqr_d_lo, dtype=np.float64))),
            float(np.interp(sd_raw_eb, c, np.asarray(self.cqr_d_hi, dtype=np.float64))),
            float(np.interp(sd_raw_eb, c, np.asarray(self.cqr_c_scales, dtype=np.float64))),
        )


def _safe_sort3(a: float, b: float, c: float) -> tuple[float, float, float]:
    xs = sorted((a, b, c))
    return xs[0], xs[1], xs[2]


def _apply_layer3_residual(
    spec: V2CandidateSpec,
    *,
    base_lo: float,
    base_med: float,
    base_hi: float,
    sigma_post: float,
    g_gate: float,
    x_f32: np.ndarray,
    sd_raw_eb: float,
    active_modality_mask: int,
) -> tuple[float, float, float, bool]:
    """Execute locked 6-step Layer 3 residual fusion matching `v2_mature_hybrid.py`."""
    if spec.residual_fn is None or g_gate <= 0.0:
        return base_lo, base_med, base_hi, False
    if spec.signal_aware_only and active_modality_mask == 0:
        return base_lo, base_med, base_hi, False

    raw = spec.residual_fn(x_f32)
    r0, r1, r2 = float(raw[0]), float(raw[1]), float(raw[2])
    if not (math.isfinite(r0) and math.isfinite(r1) and math.isfinite(r2)):
        return base_lo, base_med, base_hi, False

    if spec.residual_mode == "from_median":
        dl_ml = r0 - (base_lo - base_med)
        dm_ml = r1
        dh_ml = r2 - (base_hi - base_med)
    else:
        dl_ml, dm_ml, dh_ml = r0, r1, r2

    ood_lim = min(spec.ood_abort_mult * sigma_post, spec.ood_abort_abs_days)
    if max(abs(dl_ml), abs(dm_ml), abs(dh_ml)) > ood_lim:
        return base_lo, base_med, base_hi, False

    # Pre-CQR clipping strictly inside ±1.5 * sigma_post
    clip_b = spec.clip_mult * sigma_post
    dl = g_gate * dl_ml
    dm = g_gate * dm_ml
    dh = g_gate * dh_ml
    dl_c = min(max(dl, -clip_b), clip_b)
    dm_c = min(max(dm, -clip_b), clip_b)
    dh_c = min(max(dh, -clip_b), clip_b)
    clip_applied = (abs(dl_c - dl) > 1e-12) or (abs(dm_c - dm) > 1e-12) or (abs(dh_c - dh) > 1e-12)

    # Sort #1
    pre_lo, pre_med, pre_hi = _safe_sort3(base_lo + dl_c, base_med + dm_c, base_hi + dh_c)

    # Mondrian CQR-r (scaled by gate) + Sort #2
    s_lo, s_hi, c_scale = spec.interp_cqr(sd_raw_eb)
    w_scale = max(pre_hi - pre_lo, 1.0)
    q_lo_c, q_med_c, q_hi_c = _safe_sort3(
        pre_lo - g_gate * s_lo * w_scale,
        pre_med,
        pre_hi + g_gate * s_hi * w_scale,
    )

    # Inverse-variance point fusion
    h_lo = max(q_med_c - q_lo_c, 0.5)
    h_hi = max(q_hi_c - q_med_c, 0.5)
    s_asym = math.sqrt(0.5 * (h_lo * h_lo + h_hi * h_hi))
    sig_raw = c_scale * s_asym
    sig_shrunk = math.sqrt(
        max(0.0, (1.0 - spec.lambda_var) * sig_raw * sig_raw + spec.lambda_var * sigma_post * sigma_post)
    )
    sig_ml = max(max(1.2, 0.55 * sigma_post), sig_shrunk)
    p_stat = 1.0 / max(sigma_post * sigma_post, 1e-6)
    p_ml = g_gate / max(sig_ml * sig_ml, 1e-6)
    w_ml = p_ml / (p_stat + p_ml)
    q_med = base_med + w_ml * (q_med_c - base_med)
    q_lo = min(q_lo_c, q_med)
    q_hi = max(q_hi_c, q_med)
    return q_lo, q_med, q_hi, clip_applied


_CRPS_GRID = np.arange(DEFAULT_CRPS_LO, DEFAULT_CRPS_HI + 1, dtype=np.float64)


def _batch_crps_from_quantiles(
    a_lo: np.ndarray,
    a_hi: np.ndarray,
    q_lo: np.ndarray,
    q_med: np.ndarray,
    q_hi: np.ndarray,
    y_true: np.ndarray,
) -> np.ndarray:
    """Exact vectorized discrete CRPS over integers 7..90 matching `quantile_vector_to_discrete_cdf`."""
    n = int(y_true.size)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    qs = np.sort(np.stack([q_lo, q_med, q_hi], axis=1), axis=1)
    q0, q1, q2 = qs[:, 0], qs[:, 1], qs[:, 2]
    t0 = a_lo
    t1 = np.full(n, 0.50, dtype=np.float64)
    t2 = 1.0 - a_hi

    span = np.maximum(q2 - q0, 1.0)
    t_span = np.maximum(t2 - t0, 0.1)
    base_s = 0.35 * span / t_span
    slope_lo = np.maximum((q1 - q0) / np.maximum(t1 - t0, 1e-6), base_s)
    slope_hi = np.maximum((q2 - q1) / np.maximum(t2 - t1, 1e-6), base_s)

    x0 = q0 - t0 * slope_lo
    x1 = np.maximum(q0, x0 + 1e-6)
    x2 = np.maximum(q1, x1 + 1e-6)
    x3 = np.maximum(q2, x2 + 1e-6)
    x4 = np.maximum(q2 + (1.0 - t2) * slope_hi, x3 + 1e-6)

    out = np.empty(n, dtype=np.float64)
    g = _CRPS_GRID[None, :]
    chunk = 4096
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        c0, c1, c2, c3, c4 = x0[s:e, None], x1[s:e, None], x2[s:e, None], x3[s:e, None], x4[s:e, None]
        p0, p2 = t0[s:e, None], t2[s:e, None]
        cdf = np.where(
            g <= c0, 0.0,
            np.where(
                g <= c1, p0 * (g - c0) / (c1 - c0),
                np.where(
                    g <= c2, p0 + (0.50 - p0) * (g - c1) / (c2 - c1),
                    np.where(
                        g <= c3, 0.50 + (p2 - 0.50) * (g - c2) / (c3 - c2),
                        np.where(g <= c4, p2 + (1.0 - p2) * (g - c3) / (c4 - c3), 1.0),
                    ),
                ),
            ),
        )
        ind = (g >= y_true[s:e, None]).astype(np.float64)
        out[s:e] = np.sum((np.clip(cdf, 0.0, 1.0) - ind) ** 2, axis=1)
    return out


def _batch_normal_crps(mu: np.ndarray, sigma: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Fast vectorized continuity-corrected Normal discrete CRPS over integers 7..90."""
    from scipy.special import erf

    n = int(y_true.size)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    inv_sqrt2 = 0.7071067811865475
    s_arr = np.maximum(sigma, 1e-6)
    g = (_CRPS_GRID + 0.5)[None, :]
    g_raw = _CRPS_GRID[None, :]
    out = np.empty(n, dtype=np.float64)
    chunk = 4096
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        z = (g - mu[s:e, None]) / s_arr[s:e, None]
        cdf = 0.5 * (1.0 + erf(z * inv_sqrt2))
        ind = (g_raw >= y_true[s:e, None]).astype(np.float64)
        out[s:e] = np.sum((cdf - ind) ** 2, axis=1)
    return out


def _populate_crps_column(df_all: pd.DataFrame) -> pd.DataFrame:
    if df_all.empty:
        return df_all
    is_norm = (df_all["model_kind"] == "stat_v1").to_numpy()
    crps_arr = np.empty(len(df_all), dtype=np.float64)
    if np.any(is_norm):
        sn = df_all.loc[is_norm]
        crps_arr[is_norm] = _batch_normal_crps(
            sn["q_med"].to_numpy(dtype=np.float64),
            sn["sig_eff"].to_numpy(dtype=np.float64),
            sn["y_true"].to_numpy(dtype=np.float64),
        )
    if np.any(~is_norm):
        sq = df_all.loc[~is_norm]
        crps_arr[~is_norm] = _batch_crps_from_quantiles(
            sq["a_lo"].to_numpy(dtype=np.float64),
            sq["a_hi"].to_numpy(dtype=np.float64),
            sq["q_lo"].to_numpy(dtype=np.float64),
            sq["q_med"].to_numpy(dtype=np.float64),
            sq["q_hi"].to_numpy(dtype=np.float64),
            sq["y_true"].to_numpy(dtype=np.float64),
        )
    df_all["crps_disc"] = crps_arr
    return df_all


def _summarize_pred_df(
    df: pd.DataFrame,
    ref_v1_df: pd.DataFrame | None,
    ref_stat_df: pd.DataFrame | None,
    *,
    key_cols: Sequence[str],
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    include_cov_gate: bool = True,
) -> dict[str, Any]:
    if df.empty:
        return {"n_subjects": 0, "n_cycles": 0}
    sids = df["global_subject_id"].tolist()
    w = subject_equal_weights(sids)
    y = df["y_true"].to_numpy(dtype=np.float64)
    p_int = df["y_pred_int"].to_numpy(dtype=np.float64)
    lo_i = df["lower_int"].to_numpy(dtype=np.float64)
    hi_i = df["upper_int"].to_numpy(dtype=np.float64)

    pm = point_metrics_array(y, p_int, sids)
    cov_arr = ((y >= lo_i) & (y <= hi_i)).astype(np.float64)
    hw_arr = 0.5 * (hi_i - lo_i)
    crps = float(weighted_mean(df["crps_disc"].to_numpy(dtype=np.float64), w))
    cross = float(df["crossed"].mean())

    out: dict[str, Any] = {
        **pm,
        "crps_disc": crps,
        "cov80": float(weighted_mean(cov_arr, w)),
        "mean_half_width": float(weighted_mean(hw_arr, w)),
        "crossing_rate": cross,
        "clip_rate": float(df["clip_applied"].mean()) if "clip_applied" in df.columns else 0.0,
    }
    if include_cov_gate:
        cg = evaluate_coverage_gate(
            "slice", sids, y, lo_i, hi_i, n_boot=n_boot, seed=seed
        )
        out["coverage_gate"] = cg.to_dict()

    if ref_v1_df is not None and not ref_v1_df.empty:
        j = df.set_index(list(key_cols)).join(
            ref_v1_df[["y_pred_int", "crps_disc"]], suffixes=("", "_ref"), how="inner"
        )
        if not j.empty:
            js = j.index.get_level_values(0).tolist()
            jy = j["y_true"].to_numpy(dtype=np.float64)
            out["delta_mae_vs_v1_adaptive_v2"] = paired_cluster_bootstrap_delta(
                js,
                np.abs(jy - j["y_pred_int"].to_numpy(dtype=np.float64)),
                np.abs(jy - j["y_pred_int_ref"].to_numpy(dtype=np.float64)),
                n_boot=n_boot,
                seed=seed,
            ).to_dict()
            out["delta_crps_vs_v1_adaptive_v2"] = paired_cluster_bootstrap_delta(
                js,
                j["crps_disc"].to_numpy(dtype=np.float64),
                j["crps_disc_ref"].to_numpy(dtype=np.float64),
                n_boot=n_boot,
                seed=seed,
            ).to_dict()

    if ref_stat_df is not None and not ref_stat_df.empty:
        j = df.set_index(list(key_cols)).join(
            ref_stat_df[["y_pred_int"]], suffixes=("", "_stat"), how="inner"
        )
        if not j.empty:
            js = j.index.get_level_values(0).tolist()
            jy = j["y_true"].to_numpy(dtype=np.float64)
            out["delta_mae_vs_stat_v1"] = paired_cluster_bootstrap_delta(
                js,
                np.abs(jy - j["y_pred_int"].to_numpy(dtype=np.float64)),
                np.abs(jy - j["y_pred_int_stat"].to_numpy(dtype=np.float64)),
                n_boot=n_boot,
                seed=seed,
            ).to_dict()

    return out


# ---------------------------------------------------------------------------
# Track 1: Real Clean-Room Zero-Regression Audit (Utah Creighton, signals=None)
# ---------------------------------------------------------------------------


def evaluate_track1_real_utah(
    real_df: pd.DataFrame,
    specs: Sequence[V2CandidateSpec],
    *,
    split_label: str,
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Evaluate all v2.0 arms on pure real Utah data with ALL optional signals = None."""
    base_engine = AdaptiveEngine()
    dual_engine = DualRegimePredictor(base_engine)
    sorted_df = real_df.sort_values(["global_subject_id", "run_id", "cycle_idx_in_run"])

    rows: list[dict[str, Any]] = []
    for (sid, run_id), grp in sorted_df.groupby(["global_subject_id", "run_id"], sort=False):
        sid_s = str(sid)
        run_s = str(run_id)
        age_raw = grp["age_at_entry"].iloc[0] if "age_at_entry" in grp.columns else np.nan
        age_entry = float(age_raw) if pd.notna(age_raw) else None
        p_starts = pd.to_datetime(grp["period_start"]).dt.date.tolist()
        t0 = p_starts[0]
        lens = grp["cycle_length"].to_numpy(dtype=np.float64)
        anoms = (
            grp["is_anomalous_raw"].to_numpy(dtype=bool)
            if "is_anomalous_raw" in grp.columns
            else np.zeros(len(grp), dtype=bool)
        )

        st_v1 = AdaptiveModelState.initial(age_entry)
        st_v2 = dual_engine.initial_state(age_entry, onboarding=None)
        past_legal: list[float] = []

        for t in range(len(grp)):
            y_true = float(lens[t])
            if not math.isfinite(y_true) or y_true < 7.0 or y_true > 90.0:
                continue
            age_now = None if age_entry is None else age_entry + (p_starts[t] - t0).days / 365.2425
            n_hist = len(past_legal)
            snap_v1 = base_engine.predict_as_of_day(st_v1, current_cycle_day=1)
            mm_res = dual_engine.predict(st_v2, current_cycle_day=1)
            feats_14 = extract_features_v2(past_legal, st_v2, age_years=age_now)
            sd_raw_eb = feats_14["stat.sd_raw_eb"]
            x_f32_14 = np.array([feats_14[k] for k in FEATURE_KEYS_V2], dtype=np.float32)

            for sp in specs:
                a_lo = 0.12 if sp.asymmetric_80 else 0.10
                a_hi = 0.08 if sp.asymmetric_80 else 0.10
                clip_app = False

                if sp.kind == "stat_v1":
                    core = AlgoStats.predict_core(
                        past_legal, prev_ema=AlgoStats.replay_ema(past_legal, exclude_last=True)
                    )
                    q_med = float(core.predicted_cycle)
                    hw = float(core.interval_days)
                    q_lo, q_hi = q_med - hw, q_med + hw
                    sig_eff = max(hw / 1.2815515655446004, 1.0)
                elif sp.kind == "v1_adaptive_v2":
                    sn = snap_v1
                    q_lo, q_med, q_hi = (sn.q12, sn.q50, sn.q92) if sp.asymmetric_80 else (sn.q10, sn.q50, sn.q90)
                    sig_eff = 0.0
                elif sp.kind == "v2_layer12":
                    sn = mm_res.snapshot
                    q_lo, q_med, q_hi = (sn.q12, sn.q50, sn.q92) if sp.asymmetric_80 else (sn.q10, sn.q50, sn.q90)
                    sig_eff = 0.0
                elif sp.kind == "v2_dual_regime_ml":
                    sn = mm_res.snapshot
                    b_lo, b_med, b_hi = (sn.q12, sn.q50, sn.q92) if sp.asymmetric_80 else (sn.q10, sn.q50, sn.q90)
                    g = dual_regime_gate(st_v2.valid_count, st_v2.n_eff, mode=sp.regime_gate_mode)
                    x_in = x_f32_14 if len(sp.feature_keys) == 14 else np.array([feats_14[k] for k in sp.feature_keys], dtype=np.float32)
                    q_lo, q_med, q_hi, clip_app = _apply_layer3_residual(
                        sp,
                        base_lo=b_lo,
                        base_med=b_med,
                        base_hi=b_hi,
                        sigma_post=sn.sigma_post,
                        g_gate=g,
                        x_f32=x_in,
                        sd_raw_eb=sd_raw_eb,
                        active_modality_mask=0,
                    )
                    sig_eff = 0.0
                else:
                    raise ValueError(f"Unsupported spec kind: {sp.kind!r}")

                crossed = (q_med < q_lo - 1e-12) or (q_hi < q_med - 1e-12)
                lo_i, mid_i, hi_i = _safe_sort3(round_half_even(q_lo), round_half_even(q_med), round_half_even(q_hi))
                rows.append({
                    "global_subject_id": sid_s,
                    "run_id": run_s,
                    "cycle_idx_in_run": t,
                    "model_name": sp.name,
                    "model_kind": sp.kind,
                    "n_hist": n_hist,
                    "y_true": y_true,
                    "a_lo": a_lo,
                    "a_hi": a_hi,
                    "q_lo": q_lo,
                    "q_med": q_med,
                    "q_hi": q_hi,
                    "sig_eff": sig_eff,
                    "lower_int": int(lo_i),
                    "y_pred_int": int(mid_i),
                    "upper_int": int(hi_i),
                    "crps_disc": 0.0,
                    "crossed": bool(crossed),
                    "clip_applied": bool(clip_app),
                })

            is_anom = bool(anoms[t])
            st_v1 = base_engine.ingest_cycle(st_v1, y_true, is_anomalous=is_anom).state
            st_v2 = dual_engine.ingest_cycle(st_v2, y_true, is_anomalous=is_anom).state
            if not is_anom:
                past_legal.append(y_true)

    df_all = _populate_crps_column(pd.DataFrame(rows))
    key_cols = ["global_subject_id", "run_id", "cycle_idx_in_run"]
    v1_ref = df_all[df_all["model_name"] == "v1_adaptive_v2"].set_index(key_cols) if "v1_adaptive_v2" in df_all["model_name"].values else None
    stat_ref = df_all[df_all["model_name"] == "stat_v1"].set_index(key_cols) if "stat_v1" in df_all["model_name"].values else None

    # Exact identity proof: v2_layer12 vs v1_adaptive_v2 when all signals=None
    identity_max_diff: float | None = None
    if v1_ref is not None and "v2_layer12" in df_all["model_name"].values:
        l12 = df_all[df_all["model_name"] == "v2_layer12"].set_index(key_cols)
        j = l12.join(v1_ref[["q_lo", "q_med", "q_hi"]], suffixes=("", "_v1"), how="inner")
        identity_max_diff = float(max(
            np.max(np.abs(j["q_lo"] - j["q_lo_v1"])),
            np.max(np.abs(j["q_med"] - j["q_med_v1"])),
            np.max(np.abs(j["q_hi"] - j["q_hi_v1"])),
        ))

    by_model: dict[str, Any] = {}
    for sp in specs:
        sub = df_all[df_all["model_name"] == sp.name]
        by_model[sp.name] = {
            "overall": _summarize_pred_df(sub, v1_ref, stat_ref, key_cols=key_cols, n_boot=n_boot, seed=seed),
            "n_lt_6": _summarize_pred_df(sub[sub["n_hist"] < 6], v1_ref, stat_ref, key_cols=key_cols, n_boot=n_boot, seed=seed),
            "n_ge_6": _summarize_pred_df(sub[sub["n_hist"] >= 6], v1_ref, stat_ref, key_cols=key_cols, n_boot=n_boot, seed=seed),
        }

    return {
        "track": "track1_real_utah_zero_regression",
        "split": split_label,
        "n_subjects": int(df_all["global_subject_id"].nunique()) if not df_all.empty else 0,
        "n_cycles": int(len(df_all) // max(1, len(specs))) if not df_all.empty else 0,
        "v2_layer12_vs_v1_identity_max_abs_diff": identity_max_diff,
        "models": by_model,
    }


# ---------------------------------------------------------------------------
# Track 2: Multi-Modal 8-Suite Missingness Benchmark (`M0..M7`)
# ---------------------------------------------------------------------------


def _build_signal_indices(
    sim_root: Path,
    subject_ids: set[str],
    *,
    load_mucus: bool,
    load_ppg: bool,
) -> tuple[
    dict[str, tuple[float | None, float | None, str | None]],
    dict[tuple[str, int], list[MucusObservation]],
    dict[tuple[str, int], list[PpgRhrObservation]],
]:
    prof_df = pd.read_parquet(sim_root / "profiles.parquet")
    prof_df = prof_df[prof_df["global_subject_id"].isin(subject_ids)]
    prof_map: dict[str, tuple[float | None, float | None, str | None]] = {}
    for r in prof_df.itertuples(index=False):
        age = None if (int(r.age_missing) == 1 or pd.isna(r.age_at_entry)) else float(r.age_at_entry)
        typ = None if pd.isna(r.s1_typical_cycle_days) else float(r.s1_typical_cycle_days)
        reg = None if (pd.isna(r.s1_self_regularity) or str(r.s1_self_regularity) == "") else str(r.s1_self_regularity)
        prof_map[str(r.global_subject_id)] = (age, typ, reg)

    mucus_map: dict[tuple[str, int], list[MucusObservation]] = {}
    if load_mucus and (sim_root / "mucus_daily.parquet").exists():
        mdf = pd.read_parquet(sim_root / "mucus_daily.parquet")
        mdf = mdf[mdf["global_subject_id"].isin(subject_ids)]
        for r in mdf.itertuples(index=False):
            key = (str(r.global_subject_id), int(r.cycle_idx_in_run))
            mucus_map.setdefault(key, []).append(MucusObservation(int(r.cycle_day), str(r.tier)))

    ppg_map: dict[tuple[str, int], list[PpgRhrObservation]] = {}
    if load_ppg and (sim_root / "ppg_daily.parquet").exists():
        pdf = pd.read_parquet(sim_root / "ppg_daily.parquet")
        pdf = pdf[pdf["global_subject_id"].isin(subject_ids)]
        for r in pdf.itertuples(index=False):
            key = (str(r.global_subject_id), int(r.cycle_idx_in_run))
            ppg_map.setdefault(key, []).append(PpgRhrObservation(int(r.cycle_day), float(r.bpm), float(r.sqi)))

    return prof_map, mucus_map, ppg_map


def evaluate_multimodal_suite(
    suite_name: str,
    snap_df: pd.DataFrame,
    cycles_df: pd.DataFrame,
    prof_map: Mapping[str, tuple[float | None, float | None, str | None]],
    mucus_map: Mapping[tuple[str, int], Sequence[MucusObservation]],
    ppg_map: Mapping[tuple[str, int], Sequence[PpgRhrObservation]],
    specs: Sequence[V2CandidateSpec],
    *,
    max_subjects: int | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Evaluate all v2.0 arms on a single missingness suite snapshot table."""
    if max_subjects is not None:
        keep = sorted(snap_df["global_subject_id"].unique().tolist())[:max_subjects]
        snap_df = snap_df[snap_df["global_subject_id"].isin(keep)].copy()

    subj_set = set(snap_df["global_subject_id"].astype(str).unique())
    cyc_sub = cycles_df[cycles_df["global_subject_id"].isin(subj_set)].sort_values(
        ["global_subject_id", "cycle_idx_in_run"]
    )

    # Vectorized progress-logged suite scoring (zero dict/join explosion on M=3,000 x 8 suites)
    snap_df = snap_df.reset_index(drop=True)
    snap_df["row_pos"] = np.arange(len(snap_df), dtype=np.int64)
    feat_cols_snap = [
        "feat_lag1_dev", "feat_sd_raw_eb", "feat_cld_med", "feat_n_eff", "feat_anom_rate",
        "feat_age_years", "feat_age_is_missing", "feat_self_regularity_code",
        "feat_recent_disruptor_rate", "feat_weight_delta_90d_pct", "feat_tz_shift_hours",
        "feat_mucus_peak_cd", "feat_ppg_rhr_luteal_delta", "feat_active_modality_mask",
    ]
    X_suite_14 = snap_df[feat_cols_snap].to_numpy(dtype=np.float32, copy=True)
    X_suite_14[:, 6] = np.where(np.isfinite(X_suite_14[:, 6]), X_suite_14[:, 6], 1.0)
    batch_preds: dict[str, np.ndarray] = {}
    for sp in specs:
        if sp.kind == "v2_dual_regime_ml" and sp.batch_residual_fn is not None:
            x_in = X_suite_14 if len(sp.feature_keys) == 14 else X_suite_14[:, : len(sp.feature_keys)]
            batch_preds[sp.name] = np.asarray(sp.batch_residual_fn(x_in), dtype=np.float64)

    # Pre-index snapshots by (subject_id, cycle_idx_in_run)
    snap_lookup: dict[tuple[str, int], list[Any]] = {}
    for row in snap_df.itertuples(index=False):
        key = (str(row.global_subject_id), int(row.cycle_idx_in_run))
        snap_lookup.setdefault(key, []).append(row)

    base_engine = AdaptiveEngine()
    dual_engine = DualRegimePredictor(base_engine)

    # Shared metadata lists (identical across every model -> zero multi-index joins!)
    meta_sid: list[str] = []
    meta_probe: list[str] = []
    meta_nhist: list[int] = []
    meta_tier: list[str] = []
    meta_pcos: list[bool] = []
    meta_dflag: list[int] = []
    meta_y: list[float] = []

    n_models = len(specs)
    m_q_lo: list[list[float]] = [[] for _ in range(n_models)]
    m_q_med: list[list[float]] = [[] for _ in range(n_models)]
    m_q_hi: list[list[float]] = [[] for _ in range(n_models)]
    m_sig_eff: list[list[float]] = [[] for _ in range(n_models)]
    m_lo_i: list[list[int]] = [[] for _ in range(n_models)]
    m_mid_i: list[list[int]] = [[] for _ in range(n_models)]
    m_hi_i: list[list[int]] = [[] for _ in range(n_models)]
    m_cross: list[list[bool]] = [[] for _ in range(n_models)]
    m_clip: list[list[bool]] = [[] for _ in range(n_models)]
    m_a_lo = [0.12 if sp.asymmetric_80 else 0.10 for sp in specs]
    m_a_hi = [0.08 if sp.asymmetric_80 else 0.10 for sp in specs]

    for sid, grp in cyc_sub.groupby("global_subject_id", sort=False):
        sid_s = str(sid)
        age_entry, s1_typ, s1_reg = prof_map.get(sid_s, (None, None, None))
        first_snaps = snap_lookup.get((sid_s, int(grp["cycle_idx_in_run"].iloc[0])), [])
        suite_has_s1 = False
        if first_snaps:
            suite_has_s1 = bool(int(first_snaps[0].feat_active_modality_mask) & MODALITY_BIT_S1_ONBOARDING)
        onb = OnboardingPriorInput(s1_typ, s1_reg) if (suite_has_s1 and (s1_typ is not None or s1_reg is not None)) else None

        st_v1 = AdaptiveModelState.initial(age_entry)
        st_v2 = dual_engine.initial_state(age_entry, onboarding=onb)
        past_legal_v1: list[float] = []
        has_stat = any(sp.kind == "stat_v1" for sp in specs)

        for crow in grp.itertuples(index=False):
            cidx = int(crow.cycle_idx_in_run)
            y_true = float(crow.cycle_length)
            if not math.isfinite(y_true) or y_true < 7.0 or y_true > 90.0:
                continue
            snaps = snap_lookup.get((sid_s, cidx), ())
            suite_dflag = int(snaps[0].cur_disruptor_flags) if snaps else 0
            stat_core = (
                AlgoStats.predict_core(
                    past_legal_v1, prev_ema=AlgoStats.replay_ema(past_legal_v1, exclude_last=True)
                )
                if (has_stat and snaps)
                else None
            )

            for srow in snaps:
                rpos = int(srow.row_pos)
                ref_cd = int(srow.reference_cd)
                n_hist = int(srow.n_hist_completed)
                mask_int = int(srow.feat_active_modality_mask)
                w_delta = float(srow.feat_weight_delta_90d_pct) if pd.notna(srow.feat_weight_delta_90d_pct) else None
                tz_val = float(srow.feat_tz_shift_hours) if pd.notna(srow.feat_tz_shift_hours) else None

                allow_mucus = (suite_name in ("M5_mucus_optin", "M7_random_partial")) and (
                    pd.notna(srow.max_feat_mucus_cd) or bool(mask_int & MODALITY_BIT_MUCUS)
                )
                allow_ppg = (suite_name in ("M6_ppg_rhr_optin", "M7_random_partial")) and (
                    pd.notna(srow.max_feat_ppg_cd) or bool(mask_int & MODALITY_BIT_PPG_RHR)
                )
                muc_obs = mucus_map.get((sid_s, cidx)) if (allow_mucus and ref_cd > 1) else None
                ppg_obs = ppg_map.get((sid_s, cidx)) if (allow_ppg and ref_cd > 1) else None

                snap_v1 = base_engine.predict_as_of_day(st_v1, current_cycle_day=ref_cd)
                mm_res = dual_engine.predict(
                    st_v2,
                    current_cycle_day=ref_cd,
                    current_disruptor_flags=suite_dflag,
                    weight_delta_90d_pct=w_delta,
                    tz_shift_hours=tz_val,
                    mucus_observations=muc_obs,
                    ppg_observations=ppg_obs,
                    has_onboarding=(onb is not None),
                )
                x_f32_14 = X_suite_14[rpos]
                sd_raw_eb = float(x_f32_14[1])
                g_hard = dual_regime_gate(st_v2.valid_count, st_v2.n_eff, mode="hard_n6")

                meta_sid.append(sid_s)
                meta_probe.append(str(srow.probe_kind))
                meta_nhist.append(n_hist)
                meta_tier.append(str(srow.true_regularity_tier))
                meta_pcos.append(bool(srow.eval_is_pcos))
                meta_dflag.append(suite_dflag)
                meta_y.append(y_true)

                for mi, sp in enumerate(specs):
                    clip_app = False
                    if sp.kind == "stat_v1":
                        assert stat_core is not None
                        q_med = float(stat_core.predicted_cycle)
                        hw = float(stat_core.interval_days)
                        q_lo, q_hi = q_med - hw, q_med + hw
                        sig_eff = max(hw / 1.2815515655446004, 1.0)
                    elif sp.kind == "v1_adaptive_v2":
                        sn = snap_v1
                        q_lo, q_med, q_hi = (sn.q12, sn.q50, sn.q92) if sp.asymmetric_80 else (sn.q10, sn.q50, sn.q90)
                        sig_eff = 0.0
                    elif sp.kind == "v2_layer12":
                        sn = mm_res.snapshot
                        q_lo, q_med, q_hi = (sn.q12, sn.q50, sn.q92) if sp.asymmetric_80 else (sn.q10, sn.q50, sn.q90)
                        sig_eff = 0.0
                    elif sp.kind == "v2_dual_regime_ml":
                        sn = mm_res.snapshot
                        b_lo, b_med, b_hi = (sn.q12, sn.q50, sn.q92) if sp.asymmetric_80 else (sn.q10, sn.q50, sn.q90)
                        g = g_hard if sp.regime_gate_mode == "hard_n6" else dual_regime_gate(st_v2.valid_count, st_v2.n_eff, mode=sp.regime_gate_mode)
                        bp = batch_preds.get(sp.name)
                        if bp is not None:
                            row_pred = bp[rpos]
                            sp_eff = V2CandidateSpec(
                                name=sp.name, kind=sp.kind, regime_gate_mode=sp.regime_gate_mode,
                                residual_fn=lambda _x, r=row_pred: r,
                                residual_mode=sp.residual_mode, asymmetric_80=sp.asymmetric_80,
                                signal_aware_only=sp.signal_aware_only,
                                cqr_centers=sp.cqr_centers, cqr_d_lo=sp.cqr_d_lo, cqr_d_hi=sp.cqr_d_hi,
                                cqr_c_scales=sp.cqr_c_scales, lambda_var=sp.lambda_var,
                                clip_mult=sp.clip_mult, ood_abort_mult=sp.ood_abort_mult,
                                ood_abort_abs_days=sp.ood_abort_abs_days,
                            )
                        else:
                            sp_eff = sp
                        x_in = x_f32_14 if len(sp.feature_keys) == 14 else x_f32_14[: len(sp.feature_keys)]
                        q_lo, q_med, q_hi, clip_app = _apply_layer3_residual(
                            sp_eff,
                            base_lo=b_lo, base_med=b_med, base_hi=b_hi,
                            sigma_post=sn.sigma_post, g_gate=g,
                            x_f32=x_in, sd_raw_eb=sd_raw_eb,
                            active_modality_mask=mask_int,
                        )
                        sig_eff = 0.0
                    else:
                        raise ValueError(f"Unsupported spec kind: {sp.kind!r}")

                    crossed = (q_med < q_lo - 1e-12) or (q_hi < q_med - 1e-12)
                    lo_i, mid_i, hi_i = _safe_sort3(round_half_even(q_lo), round_half_even(q_med), round_half_even(q_hi))
                    m_q_lo[mi].append(q_lo)
                    m_q_med[mi].append(q_med)
                    m_q_hi[mi].append(q_hi)
                    m_sig_eff[mi].append(sig_eff)
                    m_lo_i[mi].append(int(lo_i))
                    m_mid_i[mi].append(int(mid_i))
                    m_hi_i[mi].append(int(hi_i))
                    m_cross[mi].append(bool(crossed))
                    m_clip[mi].append(bool(clip_app))

            st_v1 = base_engine.ingest_cycle(st_v1, y_true, is_anomalous=False).state
            st_v2 = dual_engine.ingest_cycle(st_v2, y_true, is_anomalous=False, disruptor_flags=suite_dflag).state
            past_legal_v1.append(y_true)

    n_probes = len(meta_y)
    if n_probes == 0:
        return {"suite_name": suite_name, "n_subjects": 0, "n_probes": 0, "models": {}}

    sid_arr = np.asarray(meta_sid, dtype=object)
    probe_arr = np.asarray(meta_probe, dtype=object)
    nhist_arr = np.asarray(meta_nhist, dtype=np.int32)
    tier_arr = np.asarray(meta_tier, dtype=object)
    pcos_arr = np.asarray(meta_pcos, dtype=bool)
    dflag_arr = np.asarray(meta_dflag, dtype=np.int32)
    y_arr = np.asarray(meta_y, dtype=np.float64)

    crps_by_m: list[np.ndarray] = []
    pred_i_by_m: list[np.ndarray] = []
    lo_i_by_m: list[np.ndarray] = []
    hi_i_by_m: list[np.ndarray] = []
    for mi, sp in enumerate(specs):
        ql = np.asarray(m_q_lo[mi], dtype=np.float64)
        qm = np.asarray(m_q_med[mi], dtype=np.float64)
        qh = np.asarray(m_q_hi[mi], dtype=np.float64)
        if sp.kind == "stat_v1":
            crps_by_m.append(_batch_normal_crps(qm, np.asarray(m_sig_eff[mi], dtype=np.float64), y_arr))
        else:
            crps_by_m.append(_batch_crps_from_quantiles(
                np.full(n_probes, m_a_lo[mi]), np.full(n_probes, m_a_hi[mi]), ql, qm, qh, y_arr
            ))
        pred_i_by_m.append(np.asarray(m_mid_i[mi], dtype=np.float64))
        lo_i_by_m.append(np.asarray(m_lo_i[mi], dtype=np.float64))
        hi_i_by_m.append(np.asarray(m_hi_i[mi], dtype=np.float64))

    name_to_idx = {sp.name: mi for mi, sp in enumerate(specs)}
    v1_idx = name_to_idx.get("v1_adaptive_v2")
    st_idx = name_to_idx.get("stat_v1")

    slice_masks: dict[str, np.ndarray] = {
        "overall": np.ones(n_probes, dtype=bool),
        "day1": probe_arr == "day1",
        "mid_cycle": probe_arr == "mid_cycle",
        "n_lt_6": nhist_arr < 6,
        "n_ge_6": nhist_arr >= 6,
        "regular": tier_arr == "regular",
        "irregular_or_pcos": (tier_arr == "irregular") | pcos_arr,
    }
    if suite_name == "M2_disruptor_only":
        slice_masks["post_disruptor_active"] = dflag_arr != 0

    models_out: dict[str, Any] = {}
    for mi, sp in enumerate(specs):
        p_i = pred_i_by_m[mi]
        l_i = lo_i_by_m[mi]
        h_i = hi_i_by_m[mi]
        cr_a = crps_by_m[mi]
        crs_a = np.asarray(m_cross[mi], dtype=np.float64)
        clp_a = np.asarray(m_clip[mi], dtype=np.float64)
        entry: dict[str, Any] = {}
        for sk, sm in slice_masks.items():
            if not np.any(sm):
                entry[sk] = {"n_subjects": 0, "n_cycles": 0}
                continue
            sids_s = sid_arr[sm].tolist()
            ys = y_arr[sm]
            ps = p_i[sm]
            ls = l_i[sm]
            hs = h_i[sm]
            w = subject_equal_weights(sids_s)
            pm = point_metrics_array(ys, ps, sids_s)
            rec: dict[str, Any] = {
                **pm,
                "crps_disc": float(weighted_mean(cr_a[sm], w)),
                "cov80": float(weighted_mean(((ys >= ls) & (ys <= hs)).astype(np.float64), w)),
                "mean_half_width": float(weighted_mean(0.5 * (hs - ls), w)),
                "crossing_rate": float(np.mean(crs_a[sm])),
                "clip_rate": float(np.mean(clp_a[sm])),
            }
            if v1_idx is not None:
                rec["delta_mae_vs_v1_adaptive_v2"] = paired_cluster_bootstrap_delta(
                    sids_s, np.abs(ys - ps), np.abs(ys - pred_i_by_m[v1_idx][sm]), n_boot=n_boot, seed=seed
                ).to_dict()
                rec["delta_crps_vs_v1_adaptive_v2"] = paired_cluster_bootstrap_delta(
                    sids_s, cr_a[sm], crps_by_m[v1_idx][sm], n_boot=n_boot, seed=seed
                ).to_dict()
            if st_idx is not None:
                rec["delta_mae_vs_stat_v1"] = paired_cluster_bootstrap_delta(
                    sids_s, np.abs(ys - ps), np.abs(ys - pred_i_by_m[st_idx][sm]), n_boot=n_boot, seed=seed
                ).to_dict()
            entry[sk] = rec
        models_out[sp.name] = entry

    return {
        "suite_name": suite_name,
        "n_subjects": int(len(np.unique(sid_arr))),
        "n_probes": int(n_probes),
        "models": models_out,
    }


def evaluate_track2_all_suites(
    sim_root: Path,
    specs: Sequence[V2CandidateSpec],
    *,
    split_mode: str = "val",
    suites: Sequence[str] = BENCHMARK_SUITES,
    max_subjects: int | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run Track 2 evaluation across `val_snapshots.parquet` (dev) or all 8 held-out `M0..M7`."""
    cycles_df = pd.read_parquet(sim_root / "cycles.parquet")
    results: dict[str, Any] = {}

    if split_mode == "val":
        val_snaps = pd.read_parquet(sim_root / "val_snapshots.parquet")
        sids = set(val_snaps["global_subject_id"].astype(str).unique())
        if max_subjects is not None:
            sids = set(sorted(sids)[:max_subjects])
        prof_map, mucus_map, ppg_map = _build_signal_indices(
            sim_root, sids, load_mucus=True, load_ppg=True
        )
        results["val_multimodal"] = evaluate_multimodal_suite(
            "M7_random_partial",
            val_snaps,
            cycles_df,
            prof_map,
            mucus_map,
            ppg_map,
            specs,
            max_subjects=max_subjects,
            n_boot=n_boot,
            seed=seed,
        )
    else:
        bench_dir = sim_root / "benchmarks"
        test_snaps_meta = pd.read_parquet(bench_dir / f"{suites[0]}.parquet", columns=["global_subject_id"])
        sids = set(test_snaps_meta["global_subject_id"].astype(str).unique())
        if max_subjects is not None:
            sids = set(sorted(sids)[:max_subjects])
        need_m = any(s in ("M5_mucus_optin", "M7_random_partial") for s in suites)
        need_p = any(s in ("M6_ppg_rhr_optin", "M7_random_partial") for s in suites)
        prof_map, mucus_map, ppg_map = _build_signal_indices(
            sim_root, sids, load_mucus=need_m, load_ppg=need_p
        )
        for sname in suites:
            import time as _time
            _t0 = _time.perf_counter()
            sdf = pd.read_parquet(bench_dir / f"{sname}.parquet")
            results[sname] = evaluate_multimodal_suite(
                sname, sdf, cycles_df, prof_map, mucus_map, ppg_map, specs,
                max_subjects=max_subjects, n_boot=n_boot, seed=seed,
            )
            print(f"[eval-v2] {sname} done in {_time.perf_counter() - _t0:.1f}s", flush=True)

    return {
        "track": "track2_multimodal_8suite_benchmark",
        "disclaimer": (
            "Synthetic evidence-anchored multi-modal corpus ONLY (coding/data/multimodal_sim/). "
            "Strictly separated from Track 1 real Utah evaluation."
        ),
        "split_mode": split_mode,
        "suites": results,
    }


def select_dual_regime_champion(
    track1: dict[str, Any],
    track2: dict[str, Any],
) -> dict[str, Any]:
    """Honest empirical recommendation comparing Layer 1+2 vs Layer 1+2+3 ML."""
    t1_models = track1.get("models", {})
    # Filter candidates that do NOT significantly regress real Utah overall MAE vs v1_adaptive_v2
    non_regress: list[str] = []
    for name, data in t1_models.items():
        if name == "stat_v1":
            continue
        ov = data.get("overall", {})
        dm = ov.get("delta_mae_vs_v1_adaptive_v2")
        if name in ("v1_adaptive_v2", "v2_layer12") or (dm is not None and dm["ci95_low"] <= 0.005):
            non_regress.append(name)

    suites = track2.get("suites", {})
    primary_suite = suites.get("M7_random_partial") or next(iter(suites.values()), None)
    if not primary_suite or not non_regress:
        return {
            "champion": "v2_layer12",
            "rationale": "Defaulted to v2_layer12 (zero real Utah regression by exact identity).",
        }

    def _score(name: str) -> tuple[float, float]:
        ms = primary_suite["models"].get(name, {}).get("overall", {})
        return (float(ms.get("crps_disc", 1e9)), float(ms.get("mae", 1e9)))

    best = min(non_regress, key=_score)
    l12_score = _score("v2_layer12") if "v2_layer12" in primary_suite["models"] else None
    best_score = _score(best)

    return {
        "champion": best,
        "primary_suite": primary_suite.get("suite_name"),
        "non_regressing_on_real_utah": non_regress,
        "best_m7_crps_mae": {"crps": best_score[0], "mae": best_score[1]},
        "v2_layer12_m7_crps_mae": (
            {"crps": l12_score[0], "mae": l12_score[1]} if l12_score else None
        ),
    }


def _f(x: Any, d: int = 3) -> str:
    if x is None:
        return "n/a"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "n/a" if not math.isfinite(v) else f"{v:.{d}f}"


def _fci(ci: Mapping[str, Any] | None, d: int = 3) -> str:
    if not ci:
        return "n/a"
    return f"{_f(ci.get('estimate'), d)} [{_f(ci.get('ci95_low'), d)}, {_f(ci.get('ci95_high'), d)}]"


def render_v2_dual_track_audit_md(report: Mapping[str, Any]) -> str:
    lines = [
        "# PeriodIQ ML v2.0.0 / App v4.1.0 — Dual-Track Evaluation Audit",
        "",
        f"- **Generated (UTC)**: `{report['generated_at_utc']}`",
        f"- **Split**: `{report['eval_split']}`",
        f"- **Empirical Dual-Regime Champion**: **`{report['recommendation']['champion']}`**",
        f"- **Non-regressing on real Utah (`Track 1`)**: `{report['recommendation'].get('non_regressing_on_real_utah')}`",
        "",
        "## Track 1: Real Clean-Room Zero-Regression Audit (`Utah Creighton`, all optional signals = `None`)",
        "",
        f"- `M_subjects = {report['track1']['n_subjects']}`, `N_cycles = {report['track1']['n_cycles']}`",
        f"- Exact identity `max |v2_layer12 - v1_adaptive_v2|` = **`{report['track1'].get('v2_layer12_vs_v1_identity_max_abs_diff')}`**",
        "",
        "| Model | Overall MAE | ΔMAE vs v1 `adaptive_v2` (95% CI) | ΔMAE vs `stat_v1` | `n<6` MAE | `n>=6` MAE | ±3d Hit | CRPS | Cov80 | HW | Cross |",
        "| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in report["track1"]["models"].items():
        ov = m["overall"]
        lines.append(
            f"| `{name}` | {_f(ov.get('mae'))} | {_fci(ov.get('delta_mae_vs_v1_adaptive_v2'))} | "
            f"{_fci(ov.get('delta_mae_vs_stat_v1'))} | {_f(m['n_lt_6'].get('mae'))} | "
            f"{_f(m['n_ge_6'].get('mae'))} | {_f(ov.get('hit_pm3'))} | {_f(ov.get('crps_disc'))} | "
            f"{_f(ov.get('cov80'))} | {_f(ov.get('mean_half_width'), 2)} | {_f(ov.get('crossing_rate'), 4)} |"
        )

    lines.extend([
        "",
        "## Track 2: Multi-Modal 8-Suite Missingness Benchmark (Synthetic, Strictly Isolated from Track 1)",
        "",
        f"> {report['track2']['disclaimer']}",
        "",
        "| Suite | Model | Overall MAE | ΔMAE vs v1 `adaptive_v2` (95% CI) | `n<6` MAE | `n>=6` MAE | Regular MAE | Irreg/PCOS MAE | CRPS | Cov80 | HW | Cross |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for sname, sdata in report["track2"]["suites"].items():
        for mname, m in sdata["models"].items():
            ov = m["overall"]
            lines.append(
                f"| `{sname}` | `{mname}` | {_f(ov.get('mae'))} | {_fci(ov.get('delta_mae_vs_v1_adaptive_v2'))} | "
                f"{_f(m['n_lt_6'].get('mae'))} | {_f(m['n_ge_6'].get('mae'))} | "
                f"{_f(m['regular'].get('mae'))} | {_f(m['irregular_or_pcos'].get('mae'))} | "
                f"{_f(ov.get('crps_disc'))} | {_f(ov.get('cov80'))} | {_f(ov.get('mean_half_width'), 2)} | "
                f"{_f(ov.get('crossing_rate'), 4)} |"
            )

    return "\n".join(lines) + "\n"
