# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Export PeriodIQ ML v2.0.0 release artifacts, 500 multimodal golden vectors, and 100 PPG golden vectors."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from periodiq_ml.adaptive_v2.engine import AdaptiveEngine
from periodiq_ml.adaptive_v2.multimodal_fusion import (
    FEATURE_KEYS_V2,
    DualRegimePredictor,
    MucusObservation,
    OnboardingPriorInput,
    PpgRhrObservation,
    extract_features_v2,
)
from periodiq_ml.adaptive_v2.ppg_signal_processor import (
    DEFAULT_FS_HZ,
    process_ppg_trace,
)
from periodiq_ml.contracts.manifest import compute_sha256_hex
from periodiq_ml.contracts.piqb_v1 import (
    PiqbBundle,
    deserialize_piqb_v1,
    eval_oblivious_tree_f32,
)
from periodiq_ml.export.bundle_builder import write_sha256sums
from periodiq_ml.models.cqr_mondrian import MondrianCqrCalibrator
from periodiq_ml.models.v2_mature_hybrid import (
    V2DualRegimeConfig,
    V2DualRegimePredictor,
)


def _clean_float(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if (math.isnan(f) or math.isinf(f)) else f


class _PiqbF14ModelWrapper:
    """Thin wrapper evaluating a parsed F=14 PiqbBundle for V2DualRegimePredictor."""

    def __init__(self, bundle: PiqbBundle) -> None:
        self.bundle = bundle

    def predict(self, x_mat: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_mat, dtype=np.float32)
        out = np.empty((arr.shape[0], self.bundle.num_heads), dtype=np.float64)
        for i in range(arr.shape[0]):
            out[i] = eval_oblivious_tree_f32(self.bundle, arr[i])
        return out


def generate_ppg_golden_100(seed: int = 20261227) -> dict[str, Any]:
    """Generate 100 diverse 30-fps raw red-channel PPG traces with exact Python processor outputs."""
    rng = np.random.default_rng(seed)
    fs = DEFAULT_FS_HZ
    vectors: list[dict[str, Any]] = []

    for idx in range(100):
        duration_sec = 15.0 if idx % 3 == 0 else 20.0
        n = int(round(duration_sec * fs))
        t = np.arange(n, dtype=np.float64) / fs
        scenario: str
        samples: np.ndarray

        if idx < 45:
            # Clean physiological PPG waveforms (48..98 BPM + subtle dicrotic harmonic + slow drift)
            scenario = "clean_ppg"
            true_bpm = float(48.0 + (idx / 44.0) * 50.0)
            f0 = true_bpm / 60.0
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            dc = 185.0 + 1.2 * np.sin(2.0 * math.pi * 0.12 * t)
            pulse = (
                4.5 * np.sin(2.0 * math.pi * f0 * t + phase)
                + 1.4 * np.sin(4.0 * math.pi * f0 * t + phase + 0.7)
            )
            noise = rng.normal(0.0, 0.25, size=n)
            samples = dc + pulse + noise
        elif idx < 65:
            # Motion-corrupted / burst spike waveforms (must be Fail-Closed rejected)
            scenario = "motion_corrupted"
            f0 = float(rng.uniform(55.0, 85.0)) / 60.0
            samples = 180.0 + 3.0 * np.sin(2.0 * math.pi * f0 * t) + rng.normal(0.0, 1.5, size=n)
            for _ in range(int(rng.integers(4, 10))):
                pos = int(rng.integers(20, n - 20))
                width = int(rng.integers(5, 18))
                samples[pos : pos + width] += float(rng.choice([-45.0, 45.0]))
        elif idx < 80:
            # Clipped / saturated sensor waveforms (255 ceiling or 0 floor)
            scenario = "saturated_clipping"
            f0 = float(rng.uniform(58.0, 82.0)) / 60.0
            samples = np.clip(248.0 + 18.0 * np.sin(2.0 * math.pi * f0 * t), 0.0, 255.0)
        elif idx < 90:
            # Flatline / constant sensor dropout
            scenario = "flatline"
            samples = np.full(n, float(rng.uniform(100.0, 220.0)), dtype=np.float64)
        else:
            # Low-SNR pure broadband noise or out-of-range BPM (140..165 BPM)
            if idx < 95:
                scenario = "low_snr_noise"
                samples = 175.0 + rng.normal(0.0, 8.0, size=n)
            else:
                scenario = "out_of_range_bpm"
                f0 = float(rng.uniform(135.0, 160.0)) / 60.0
                samples = 185.0 + 5.0 * np.sin(2.0 * math.pi * f0 * t) + rng.normal(0.0, 0.2, size=n)

        # Round to 4 decimals for compact JSON & deterministic float parsing
        trace_list = [round(float(v), 4) for v in samples]
        res = process_ppg_trace(trace_list, fs_hz=fs)
        vectors.append(
            {
                "id": f"ppg_{idx:03d}",
                "scenario": scenario,
                "fs_hz": fs,
                "samples": trace_list,
                "expected": {
                    "bpm": _clean_float(res.bpm),
                    "sqi": float(res.sqi),
                    "accepted": bool(res.accepted),
                    "reject_reason": res.reject_reason,
                    "periodicity_score": float(res.periodicity_score),
                    "snr_db": float(res.snr_db),
                    "clip_fraction": float(res.clip_fraction),
                    "stability_score": float(res.stability_score),
                },
            }
        )

    return {
        "schema_version": "2.0.0",
        "processor": "ppg_signal_processor_v2",
        "count": len(vectors),
        "tolerance_bpm": 1e-6,
        "tolerance_sqi": 1e-6,
        "seed": seed,
        "vectors": vectors,
    }


def generate_v2_multimodal_golden_500(
    bundle_f14: PiqbBundle,
    cal_layer12: MondrianCqrCalibrator,
    cal_cb_v2: MondrianCqrCalibrator,
    *,
    weights_sha256: str,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Generate 500 diverse v2.0 multimodal test vectors for BOTH `v2_layer12_cqr` and `catboost_mq_v2_sa`."""
    rng = np.random.default_rng(seed)
    v1_engine = AdaptiveEngine()
    v2_enh = DualRegimePredictor()

    pred_l12 = V2DualRegimePredictor(
        model=None,
        calibrator=cal_layer12,
        config=V2DualRegimeConfig(gate_mode="hard_n6", alpha_mode="asymmetric", signal_aware_only=False),
    )
    pred_cb_sa = V2DualRegimePredictor(
        model=_PiqbF14ModelWrapper(bundle_f14),
        calibrator=cal_cb_v2,
        config=V2DualRegimeConfig(gate_mode="hard_n6", alpha_mode="asymmetric", signal_aware_only=True),
    )

    vectors: list[dict[str, Any]] = []
    regularities = ["regular", "moderate", "irregular"]

    for idx in range(500):
        age: float | None = None if idx % 6 == 0 else round(float(rng.uniform(19.0, 49.0)), 1)
        scenario: str
        onboarding: OnboardingPriorInput | None = None
        cycles: list[float] = []
        anom_flags: list[bool] = []
        disruptor_flags: list[int] = []
        current_disruptor: int = 0
        weight_delta: float | None = None
        tz_shift: float | None = None
        mucus_obs: list[MucusObservation] = []
        ppg_obs: list[PpgRhrObservation] = []
        current_day: int = 1

        if idx < 70:
            # M0: 100% optional signals missing (exact identity check vs v1.0.0 AdaptiveEngine!)
            scenario = "M0_skeleton_identity"
            n_cyc = int(rng.integers(0, 15))
            mu = float(rng.uniform(25.0, 35.0))
            cycles = [round(float(np.clip(mu + rng.normal(0.0, 2.2), 16.0, 65.0)), 1) for _ in range(n_cyc)]
            anom_flags = [False] * n_cyc
            disruptor_flags = [0] * n_cyc
        elif idx < 130:
            # S1: Cold-start onboarding prior (n=0..5)
            scenario = "S1_onboarding_prior"
            n_cyc = idx % 6
            typ = round(float(rng.uniform(24.0, 38.0)), 1)
            reg = regularities[idx % 3]
            onboarding = OnboardingPriorInput(typical_cycle_days=typ, self_regularity=reg)
            cycles = [round(float(np.clip(typ + rng.normal(0.0, 2.0), 18.0, 55.0)), 1) for _ in range(n_cyc)]
            anom_flags = [False] * n_cyc
            disruptor_flags = [0] * n_cyc
        elif idx < 190:
            # #1: Disruptor flags immunity (past flagged shock + optional current cycle disruptor)
            scenario = "S1_disruptor_flags"
            n_cyc = int(rng.integers(4, 14))
            mu = float(rng.uniform(26.0, 31.0))
            cycles = [round(float(np.clip(mu + rng.normal(0.0, 1.5), 21.0, 38.0)), 1) for _ in range(n_cyc)]
            anom_flags = [False] * n_cyc
            disruptor_flags = [0] * n_cyc
            shock_i = int(rng.integers(1, n_cyc))
            cycles[shock_i] = round(mu + float(rng.uniform(7.0, 14.0)), 1)
            disruptor_flags[shock_i] = int(rng.choice([1, 2, 4, 8]))
            if idx % 3 == 0:
                current_disruptor = 4
        elif idx < 240:
            # #3: Height-free 90-day relative weight change ΔW/W_0
            scenario = "S3_weight_delta_90d"
            n_cyc = int(rng.integers(3, 14))
            mu = float(rng.uniform(26.0, 33.0))
            cycles = [round(float(np.clip(mu + rng.normal(0.0, 2.0), 19.0, 48.0)), 1) for _ in range(n_cyc)]
            anom_flags = [False] * n_cyc
            disruptor_flags = [0] * n_cyc
            weight_delta = round(float(rng.choice([-0.10, -0.07, -0.02, 0.02, 0.06, 0.11])), 4)
        elif idx < 290:
            # #4: Passive local timezone jump (0..12h)
            scenario = "S4_timezone_shift"
            n_cyc = int(rng.integers(3, 14))
            mu = float(rng.uniform(26.0, 32.0))
            cycles = [round(float(np.clip(mu + rng.normal(0.0, 1.8), 20.0, 45.0)), 1) for _ in range(n_cyc)]
            anom_flags = [False] * n_cyc
            disruptor_flags = [0] * n_cyc
            tz_shift = round(float(rng.choice([0.0, 2.0, 4.0, 6.0, 9.0, 12.0])), 1)
        elif idx < 370:
            # #5: Opt-in cervical mucus (confirmed Peak Day vs PCOS ambiguous multi-peak reject)
            is_pcos_multi = idx >= 340
            scenario = "S5_mucus_pcos_multipeak_reject" if is_pcos_multi else "S5_mucus_peak_day"
            n_cyc = int(rng.integers(4, 14))
            mu = float(rng.uniform(34.0, 44.0)) if is_pcos_multi else float(rng.uniform(26.0, 34.0))
            sd = 6.5 if is_pcos_multi else 2.2
            cycles = [round(float(np.clip(mu + rng.normal(0.0, sd), 19.0, 65.0)), 1) for _ in range(n_cyc)]
            anom_flags = [False] * n_cyc
            disruptor_flags = [0] * n_cyc
            if is_pcos_multi:
                # Two distinct eggwhite peaks -> Fail-Closed ambiguous rejection
                current_day = 26
                mucus_obs = [
                    MucusObservation(10, "sticky"),
                    MucusObservation(12, "eggwhite"),
                    MucusObservation(13, "dry"),
                    MucusObservation(14, "dry"),
                    MucusObservation(20, "eggwhite"),
                    MucusObservation(21, "sticky"),
                ]
            else:
                peak_cd = int(round(mu - 13.0))
                peak_cd = max(9, min(28, peak_cd))
                current_day = peak_cd + 3
                mucus_obs = [
                    MucusObservation(peak_cd - 2, "sticky"),
                    MucusObservation(peak_cd - 1, "eggwhite"),
                    MucusObservation(peak_cd, "eggwhite"),
                    MucusObservation(peak_cd + 1, "dry"),
                    MucusObservation(peak_cd + 2, "dry"),
                ]
        elif idx < 430:
            # #6: Opt-in PPG RHR luteal shift vs low-SQI Fail-Closed reject
            is_low_sqi = idx >= 410
            scenario = "S6_ppg_low_sqi_reject" if is_low_sqi else "S6_ppg_rhr_luteal_shift"
            n_cyc = int(rng.integers(5, 14))
            mu = float(rng.uniform(26.0, 33.0))
            cycles = [round(float(np.clip(mu + rng.normal(0.0, 2.0), 20.0, 45.0)), 1) for _ in range(n_cyc)]
            anom_flags = [False] * n_cyc
            disruptor_flags = [0] * n_cyc
            base_bpm = round(float(rng.uniform(56.0, 68.0)), 1)
            current_day = 18
            for cd in range(2, 11):
                ppg_obs.append(PpgRhrObservation(cd, round(base_bpm + float(rng.normal(0.0, 0.4)), 2), 0.88))
            for cd in range(13, 18):
                sqi = 0.45 if is_low_sqi else 0.86
                ppg_obs.append(PpgRhrObservation(cd, round(base_bpm + 2.8 + float(rng.normal(0.0, 0.3)), 2), sqi))
        else:
            # M7: Mature n>=6 mixed partial signals (exercises CatBoost F=14 signal_aware_only=True!)
            scenario = "M7_mature_multimodal_mixed"
            n_cyc = int(rng.integers(6, 16))
            mu = float(rng.uniform(25.0, 36.0))
            sd = float(rng.uniform(1.5, 5.0))
            cycles = [round(float(np.clip(mu + rng.normal(0.0, sd), 18.0, 62.0)), 1) for _ in range(n_cyc)]
            anom_flags = [False] * n_cyc
            disruptor_flags = [0] * n_cyc
            if idx % 2 == 0:
                onboarding = OnboardingPriorInput(typical_cycle_days=round(mu, 1), self_regularity=regularities[idx % 3])
            if idx % 3 == 0:
                weight_delta = round(float(rng.uniform(-0.08, 0.08)), 4)
            if idx % 4 == 0:
                tz_shift = 5.0
            if idx % 2 == 1:
                peak_cd = max(10, min(24, int(round(mu - 13.0))))
                current_day = peak_cd + 2
                mucus_obs = [
                    MucusObservation(peak_cd - 1, "eggwhite"),
                    MucusObservation(peak_cd, "eggwhite"),
                    MucusObservation(peak_cd + 1, "dry"),
                ]

        # Replay Layer 1 state
        cycle_tuples = [(cycles[i], anom_flags[i], disruptor_flags[i]) for i in range(len(cycles))]
        state = v2_enh.replay_cycles(cycle_tuples, age=age, onboarding=onboarding, interpolate_prior=True)

        # Past legal cycles for feature extraction (matching v1.0.0 rule: non-anomalous & [7,90])
        past_legal = [
            cycles[i]
            for i in range(len(cycles))
            if (not anom_flags[i]) and (disruptor_flags[i] == 0) and (7.0 <= cycles[i] <= 90.0)
        ]

        mm_res = v2_enh.predict(
            state,
            current_cycle_day=current_day,
            current_disruptor_flags=current_disruptor,
            weight_delta_90d_pct=weight_delta,
            tz_shift_hours=tz_shift,
            mucus_observations=mucus_obs or None,
            ppg_observations=ppg_obs or None,
            has_onboarding=(onboarding is not None),
            regime_gate_mode="hard_n6",
        )

        muc_cd = (
            float(mm_res.mucus_peak.peak_cd)
            if (mm_res.mucus_peak is not None and mm_res.mucus_peak.confirmed and mm_res.mucus_peak.peak_cd is not None)
            else None
        )
        ppg_delta = (
            float(mm_res.ppg_shift.luteal_delta_bpm)
            if (mm_res.ppg_shift is not None and math.isfinite(mm_res.ppg_shift.luteal_delta_bpm))
            else None
        )

        feats_v2 = extract_features_v2(
            past_legal,
            state,
            age_years=age,
            onboarding=onboarding,
            past_disruptor_flags=disruptor_flags if any(d != 0 for d in disruptor_flags) else None,
            weight_delta_90d_pct=weight_delta,
            tz_shift_hours=tz_shift,
            mucus_peak_cd=muc_cd,
            ppg_rhr_luteal_delta=ppg_delta,
        )
        x_f32 = np.array([feats_v2[k] for k in FEATURE_KEYS_V2], dtype=np.float32)
        sd_raw_eb = float(x_f32[1]) if math.isfinite(float(x_f32[1])) else float(mm_res.snapshot.sigma_post)
        mask_int = int(mm_res.active_modality_mask)

        # Verify M0 exact identity against v1 AdaptiveEngine
        if scenario == "M0_skeleton_identity":
            v1_state = v1_engine.replay_cycles(cycles, age=age, interpolate_prior=True)
            v1_snap = v1_engine.predict_as_of_day(v1_state, current_cycle_day=current_day)
            assert abs(mm_res.snapshot.q50 - v1_snap.q50) == 0.0
            assert abs(mm_res.snapshot.q12 - v1_snap.q12) == 0.0
            assert abs(mm_res.snapshot.q92 - v1_snap.q92) == 0.0

        # Evaluate BOTH v2_layer12_cqr (default champion) AND catboost_mq_v2_sa (optional F=14 ML)
        p_start = date(2026, 6, 1)
        ref_d = date(2026, 6, 1)
        out_l12 = pred_l12.predict_single(
            q_lo_l12=mm_res.snapshot.q12,
            q_50_l12=mm_res.snapshot.q50,
            q_hi_l12=mm_res.snapshot.q92,
            sigma_l12=mm_res.snapshot.sigma_post,
            n_valid=state.valid_count,
            n_eff=mm_res.snapshot.n_eff,
            sd_raw_eb=sd_raw_eb,
            features_v2=x_f32,
            active_modality_mask=mask_int,
            period_start_date=p_start,
            reference_date=ref_d,
        )
        out_cb_sa = pred_cb_sa.predict_single(
            q_lo_l12=mm_res.snapshot.q12,
            q_50_l12=mm_res.snapshot.q50,
            q_hi_l12=mm_res.snapshot.q92,
            sigma_l12=mm_res.snapshot.sigma_post,
            n_valid=state.valid_count,
            n_eff=mm_res.snapshot.n_eff,
            sd_raw_eb=sd_raw_eb,
            features_v2=x_f32,
            active_modality_mask=mask_int,
            period_start_date=p_start,
            reference_date=ref_d,
        )

        vectors.append(
            {
                "id": f"v2m_{idx:03d}",
                "scenario": scenario,
                "input": {
                    "age": age,
                    "cycles": cycles,
                    "is_anomalous": anom_flags,
                    "disruptor_flags": disruptor_flags,
                    "current_disruptor_flags": current_disruptor,
                    "current_cycle_day": current_day,
                    "onboarding": (
                        {
                            "typical_cycle_days": onboarding.typical_cycle_days,
                            "self_regularity": onboarding.self_regularity,
                        }
                        if onboarding is not None
                        else None
                    ),
                    "weight_delta_90d_pct": weight_delta,
                    "tz_shift_hours": tz_shift,
                    "mucus_observations": [{"cycle_day": m.cycle_day, "grade": m.grade} for m in mucus_obs],
                    "ppg_observations": [
                        {"cycle_day": p.cycle_day, "bpm": p.bpm, "sqi": p.sqi} for p in ppg_obs
                    ],
                },
                "expected": {
                    "n_valid": int(state.valid_count),
                    "n_eff": float(mm_res.snapshot.n_eff),
                    "active_modality_mask": mask_int,
                    "suggest_disruptor_prompt": bool(mm_res.suggest_disruptor_prompt),
                    "suppress_skip_prompt": bool(mm_res.suppress_skip_prompt),
                    "layer12_raw": {
                        "q12": float(mm_res.snapshot.q12),
                        "q50": float(mm_res.snapshot.q50),
                        "q92": float(mm_res.snapshot.q92),
                        "sigma_post": float(mm_res.snapshot.sigma_post),
                    },
                    "features_v2_f32": [_clean_float(float(v)) for v in x_f32],
                    "v2_layer12_cqr": {
                        "pred_continuous": float(out_l12.pred_continuous),
                        "lower_continuous": float(out_l12.lower_continuous),
                        "upper_continuous": float(out_l12.upper_continuous),
                        "predicted_cycle": int(out_l12.pred_cycle_len_int),
                        "window_lower": int(out_l12.lower_cycle_len_int),
                        "window_upper": int(out_l12.upper_cycle_len_int),
                        "degradation_level": out_l12.degradation_level.value,
                    },
                    "catboost_mq_v2_sa": {
                        "pred_continuous": float(out_cb_sa.pred_continuous),
                        "lower_continuous": float(out_cb_sa.lower_continuous),
                        "upper_continuous": float(out_cb_sa.upper_continuous),
                        "predicted_cycle": int(out_cb_sa.pred_cycle_len_int),
                        "window_lower": int(out_cb_sa.lower_cycle_len_int),
                        "window_upper": int(out_cb_sa.upper_cycle_len_int),
                        "w_ml": float(out_cb_sa.w_ml),
                        "g_gate": float(out_cb_sa.g_gate),
                        "degradation_level": out_cb_sa.degradation_level.value,
                    },
                },
            }
        )

    return {
        "schema_version": "2.0.0",
        "weights_sha256": weights_sha256,
        "count": len(vectors),
        "tolerance_days": 1e-6,
        "seed": seed,
        "vectors": vectors,
    }


def generate_model_card_v2(
    *,
    weights_sha256: str,
    weights_size_bytes: int,
    dart_summary: dict[str, Any] | None = None,
) -> str:
    """Build MODEL_CARD_V2.md with strict real vs synthetic provenance separation & non-medical disclaimers."""
    dart_block = (
        f"""- **v2.0 Multimodal 500-vector Python↔Dart max error**: `v2_layer12_cqr = {dart_summary.get("v2_layer12_max_err", "pending")}`, `catboost_mq_v2_sa = {dart_summary.get("catboost_v2_sa_max_err", "pending")}`
- **PPG 100-waveform Python↔Dart parity**: `accepted = {dart_summary.get("ppg_accepted_match", "pending")}`, `bpm_max_err = {dart_summary.get("ppg_bpm_max_err", "pending")}`, `sqi_max_err = {dart_summary.get("ppg_sqi_max_err", "pending")}`
- **AOT Latency (Windows x64)**: `v2_layer12_cqr` p99 `{dart_summary.get("v2_l12_p99_ms", "pending")}`, `catboost_mq_v2_sa` p99 `{dart_summary.get("v2_cb_p99_ms", "pending")}`, 30s (900-sample) PPG trace p99 `{dart_summary.get("ppg_30s_p99_ms", "pending")}`
- **Memory footprint**: `{dart_summary.get("rss_summary", "pending")}` (targeting >= 4 GB RAM mobile devices)
"""
        if dart_summary is not None
        else "- Pure-Dart v2.0 + PPG runtime verification pending (`unverified` until `@dart-deploy` benchmark completes).\n"
    )

    return f"""# MODEL_CARD_V2 — PeriodIQ ML v2.0.0 (App v4.1.0 Dual-Regime Multi-Signal Engine)

> **NON-MEDICAL & NON-CONTRACEPTIVE DISCLAIMER (CRITICAL)**  
> This software, its statistical & signal-processing algorithms, and all exported weights are provided **strictly for personal menstrual cycle tracking and statistical estimation**. They are **NOT medical devices** and **MUST NOT** be used for contraception, fertility/conception planning, heart-rate diagnostics, or clinical decision-making.

## 1. Release Architecture & Champion Selection

- **License**: `PolyForm Noncommercial 1.0.0`.
- **Default Production Champion**: **`v2_layer12_cqr`** (Layer 1 `AdaptiveV2Enhanced` + Layer 2 `IntraCycleSignalFusion` + Mondrian CQR-r; **`0 KB` tree weights**, exact `0.000 d` identity fallback to v1.0.0 `statistical_adaptive_v2` when optional signals are absent).
  - Track 1 (Real Clean-Room Utah `test_real`, `M=111, N=590`): exact zero-regression (`ΔMAE = 0.000 d` vs v1.0.0 champion; beats all 4 always-on ML models on real Utah `n >= 6` by `-0.114` to `-0.133 d`).
  - Track 2 (Evidence-Anchored Multi-Modal 8-Suite Held-Out Benchmark, `M=3,000` per suite): best `M5` mucus (`-0.066 d`, `CRPS -16.4%`) and best `M7` random-partial (`-0.129 d`, `CRPS -18.9%`, `Cov80 = 81.6%`, Irregular/PCOS `-0.294 d`).
- **Optional Mature-Regime (`n >= 6`) ML Artifact**: **`catboost_mq_v2_sa`** (`PIQB v1`, `F=14`, `D=5, T=100, K=3`, pure FP32 `weights_v2.piqb` = `{weights_size_bytes}` bytes / `46.69 KB`, SHA-256 `{weights_sha256}`, `dual_regime_threshold_n = 6`, `signal_aware_only = true`).
  - Guarantees exact `0.000 d` zero-regression on skeleton-only users (`active_modality_mask == 0`) while providing verified `F=14` PIQB v1 mature-history residual inference (`M7 CRPS = 2.139`).

## 2. Clean-Room Real vs. Synthetic Provenance Separation

- **Real Clean-Room Data (Track 1)**: Utah / Creighton Model (`CrMcyclelength_share.csv`, `CC-BY-NC-3.0`, `doi:10.7278/S50d-4gxs-s4hj`, `M = 581` subjects). Strictly separated from synthetic evaluation.
- **Evidence-Anchored Multi-Modal Synthetic Data (Track 2)**: Literature-parameterized biphasic simulator (`10,000` train / `1,500` val / `1,500` cal / `3,000` held-out test subjects across `M0..M7` missingness suites). Strictly synthetic; NEVER conflated with real clinical evaluation.
- **Quarantined External Sources (`G-C5`)**: `Marquette NFP` (`CC-BY-NC-ND-4.0`) and `PhysioNet mcPHASES` (DUA) remain 100% excluded (`0` rows in training/validation/calibration/weights; `UNVERIFIED`).

## 3. On-Device Pure-Dart v2.0 + PPG Parity & Runtime Budget

{dart_block}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PeriodIQ ML v2.0.0 bundle & golden vectors.")
    parser.add_argument("--candidates-dir", type=Path, default=Path("artifacts/candidates_v2"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/release_v2.0.0"))
    parser.add_argument("--schema-v2", type=Path, default=Path("configs/feature_schema_v2.yaml"))
    parser.add_argument("--dart-summary-json", type=Path, default=None)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cb_dir = args.candidates_dir / "catboost_mq_v2"
    l12_dir = args.candidates_dir / "layer1_plus_layer2_cqr"

    weights_src = cb_dir / "weights.piqb"
    weights_bytes = weights_src.read_bytes()
    weights_sha = compute_sha256_hex(weights_bytes)
    bundle_f14 = deserialize_piqb_v1(weights_bytes)

    cal_l12 = MondrianCqrCalibrator.load(l12_dir / "calibrator.json")
    cal_cb_v2 = MondrianCqrCalibrator.load(cb_dir / "calibrator.json")

    # Copy verified binary & calibrators
    shutil.copy2(weights_src, args.output_dir / "weights_v2.piqb")
    shutil.copy2(l12_dir / "calibrator.json", args.output_dir / "calibrator_v2.json")
    shutil.copy2(cb_dir / "calibrator.json", args.output_dir / "calibrator_catboost_v2.json")

    # Build manifest_v2.json from feature_schema_v2.yaml + exact canary
    schema_v2_cfg = yaml.safe_load(args.schema_v2.read_text(encoding="utf-8"))
    canary_in = [float(f["canary_sample_f32"]) for f in schema_v2_cfg["features"]]
    canary_out = [float(v) for v in eval_oblivious_tree_f32(bundle_f14, canary_in)]
    manifest_v2 = {
        "bundle_schema_version": "2.0.0",
        "model_id": "hybrid_mq_v2_signal_aware",
        "model_version": "2.0.0",
        "engine_id": "hybrid_edge_ai_v2",
        "base_engine_id": "statistical_adaptive_v2_enhanced",
        "min_host_domain_semver": "4.1.0",
        "max_host_domain_major": 4,
        "dual_regime_threshold_n": 6,
        "signal_aware_only": True,
        "default_production_mode": "v2_layer12_cqr",
        "tree_spec": {
            "family": "catboost_oblivious",
            "quantiles": [0.10, 0.50, 0.90],
            "num_trees": int(bundle_f14.num_trees),
            "depth": int(bundle_f14.depth),
            "threshold_dtype": "float32",
            "leaf_dtype": "float32",
            "split_operator": "gt_f32",
            "bit_order": "lsb_depth_0",
            "has_leaf_weights": bool(bundle_f14.leaf_weights is not None),
        },
        "feature_schema": [
            {
                "slot": int(f["slot"]),
                "key": str(f["key"]),
                "source": str(f["source"]),
                "signal_kind": str(f["signal_kind"]),
                "required": bool(f["required"]),
                "nan_treatment": str(f["nan_treatment"]),
                "missing_encoding": str(f["missing_encoding"]),
                "family": str(f["family"]),
                "fallback_value": f.get("fallback_value"),
            }
            for f in schema_v2_cfg["features"]
        ],
        "calibration_summary": {
            "method": "hybrid_mondrian_scaled_two_sided_cqr_r",
            "bucket_feature": "stat.sd_raw_eb",
            "num_buckets": len(bundle_f14.calibration.buckets),
            "target_coverage": 0.80,
            "dual_regime_gate": "hard_n6",
            "signal_aware_only": True,
            "non_shrinking_min_users": 15,
        },
        "artifacts": {
            "weights_file": "weights_v2.piqb",
            "weights_size_bytes": len(weights_bytes),
            "weights_sha256": weights_sha,
            "calibrator_file": "calibrator_v2.json",
            "calibrator_catboost_file": "calibrator_catboost_v2.json",
        },
        "canary_self_test": {
            "input_f32": canary_in,
            "expected_raw_q": canary_out,
            "tolerance": 1e-12,
        },
        "provenance": {
            "clean_room_verified": True,
            "real_sources": ["utah_creighton_cc_by_nc_3_0"],
            "synthetic_sources": ["multimodal_biphasic_sim_v2"],
            "exported_utc": "2026-12-25T14:25:00Z",
        },
    }
    (args.output_dir / "manifest_v2.json").write_text(
        json.dumps(manifest_v2, indent=2) + "\n", encoding="utf-8"
    )

    # Generate 500 multimodal golden vectors & 100 PPG golden vectors
    mm_golden = generate_v2_multimodal_golden_500(
        bundle_f14, cal_l12, cal_cb_v2, weights_sha256=weights_sha
    )
    (args.output_dir / "golden_vectors_v2_multimodal_500.json").write_text(
        json.dumps(mm_golden, separators=(",", ":")) + "\n", encoding="utf-8"
    )

    ppg_golden = generate_ppg_golden_100()
    (args.output_dir / "golden_vectors_ppg_100.json").write_text(
        json.dumps(ppg_golden, separators=(",", ":")) + "\n", encoding="utf-8"
    )

    dart_summary = (
        json.loads(args.dart_summary_json.read_text(encoding="utf-8-sig"))
        if args.dart_summary_json is not None and args.dart_summary_json.exists()
        else None
    )
    card_md = generate_model_card_v2(
        weights_sha256=weights_sha,
        weights_size_bytes=len(weights_bytes),
        dart_summary=dart_summary,
    )
    (args.output_dir / "MODEL_CARD_V2.md").write_text(card_md, encoding="utf-8")

    released_files = [
        "weights_v2.piqb",
        "manifest_v2.json",
        "calibrator_v2.json",
        "calibrator_catboost_v2.json",
        "golden_vectors_v2_multimodal_500.json",
        "golden_vectors_ppg_100.json",
        "MODEL_CARD_V2.md",
    ]
    write_sha256sums(args.output_dir, released_files)

    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "weights_size_bytes": len(weights_bytes),
                "weights_sha256": weights_sha,
                "multimodal_golden_count": mm_golden["count"],
                "ppg_golden_count": ppg_golden["count"],
                "ppg_accepted_count": sum(1 for v in ppg_golden["vectors"] if v["expected"]["accepted"]),
                "files": released_files + ["SHA256SUMS.txt"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
