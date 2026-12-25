# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Export frozen PIQB v1 bundle, 500-vector cross-language golden suites, and v4.1 compat manifest."""

from __future__ import annotations

import json
import math
import shutil
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from periodiq_ml.adaptive_v2.engine import (
    FEATURE_KEYS_V1,
    AdaptiveEngine,
    AdaptiveModelState,
    OvulationAnchor,
    extract_features_v1,
)
from periodiq_ml.contracts.manifest import (
    BundleManifest,
    compute_sha256_hex,
    verify_bundle_fail_closed,
)
from periodiq_ml.contracts.piqb_v1 import (
    PiqbBundle,
    eval_oblivious_tree_f32,
)
from periodiq_ml.models.cqr_mondrian import MondrianCqrCalibrator
from periodiq_ml.models.fusion_guardrail import (
    FusionConfig,
    HybridGuardrailPipeline,
    stage1_from_adaptive,
    stage2_forward_and_ood,
    stage3_pre_cqr_clip,
    stage4_sort_pre_cqr,
    stage5_apply_cqr_and_sort,
    stage6_fuse_and_finalize,
)
from periodiq_ml.models.treeshap_cube import (
    cube_fold_treeshap,
    dual_channel_shap_decomposition,
)


def _clean_float(val: float) -> float | None:
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    return float(val)


def generate_adaptive_v2_golden_500(seed: int = 20261225) -> dict[str, Any]:
    """Generate 500 diverse deterministic test vectors for `statistical_adaptive_v2`."""
    rng = np.random.default_rng(seed)
    engine = AdaptiveEngine()
    vectors: list[dict[str, Any]] = []

    age_grid: list[float | None] = [None, 16.5, 19.0, 22.0, 27.5, 32.0, 37.5, 42.0, 47.5, 53.0]

    for idx in range(500):
        age = age_grid[idx % len(age_grid)]
        scenario: str
        cycles: list[float] = []
        anom_flags: list[bool] = []
        luteal_obs: list[list[float | None]] = []  # [obs_luteal, anchor_weight]
        current_day = 1
        anchor_cfg: dict[str, Any] | None = None

        if idx < 50:
            # Cold-start n=0..2 across all 9 age strata + null
            scenario = "coldstart"
            n_cyc = idx % 3
            base = float(rng.uniform(25.0, 34.0))
            cycles = [round(float(np.clip(base + rng.normal(0.0, 2.0), 18.0, 45.0)), 1) for _ in range(n_cyc)]
            anom_flags = [False] * n_cyc
        elif idx < 170:
            # Typical regular & moderate users (n=3..60)
            scenario = "regular_moderate"
            n_cyc = int(rng.integers(3, 61))
            mu = float(rng.uniform(24.0, 34.0))
            sd = float(rng.uniform(1.0, 4.5))
            cycles = [round(float(np.clip(mu + rng.normal(0.0, sd), 15.0, 60.0)), 1) for _ in range(n_cyc)]
            anom_flags = [False] * n_cyc
        elif idx < 250:
            # PCOS / high variability long cycles (n=4..30)
            scenario = "pcos_high_var"
            n_cyc = int(rng.integers(4, 31))
            mu = float(rng.uniform(35.0, 50.0))
            sd = float(rng.uniform(5.5, 11.0))
            cycles = [round(float(np.clip(mu + rng.normal(0.0, sd), 18.0, 85.0)), 1) for _ in range(n_cyc)]
            anom_flags = [False] * n_cyc
        elif idx < 320:
            # SkipTrack missed cycles (50..88d injected into regular history)
            scenario = "skiptrack_missed"
            n_cyc = int(rng.integers(6, 20))
            mu = float(rng.uniform(26.0, 31.0))
            cycles = [round(float(np.clip(mu + rng.normal(0.0, 1.5), 21.0, 36.0)), 1) for _ in range(n_cyc)]
            skip_pos = int(rng.integers(3, n_cyc))
            mult = 2 if idx % 3 != 0 else 3
            cycles[skip_pos] = round(float(np.clip(mult * mu + rng.normal(0.0, 2.0), 48.0, 88.0)), 1)
            anom_flags = [False] * n_cyc
        elif idx < 390:
            # CUSUM regime changepoint (+8..+14d or -6..-9d shift)
            scenario = "cusum_changepoint"
            n_pre = int(rng.integers(7, 14))
            n_post = int(rng.integers(2, 8))
            mu = float(rng.uniform(27.0, 31.0))
            shift = float(rng.choice([-7.0, 9.0, 11.0, 13.0]))
            pre = [round(float(np.clip(mu + rng.normal(0.0, 1.2), 22.0, 36.0)), 1) for _ in range(n_pre)]
            post = [round(float(np.clip(mu + shift + rng.normal(0.0, 1.4), 18.0, 55.0)), 1) for _ in range(n_post)]
            cycles = pre + post
            anom_flags = [False] * len(cycles)
        elif idx < 450:
            # Overdue conditional survival (current_cycle_day in 15..120, incl. +5/+7d)
            scenario = "overdue_conditional"
            n_cyc = int(rng.integers(4, 18))
            mu = float(rng.uniform(26.0, 32.0))
            cycles = [round(float(np.clip(mu + rng.normal(0.0, 1.8), 20.0, 42.0)), 1) for _ in range(n_cyc)]
            anom_flags = [False] * n_cyc
            day_choices = [15, 28, int(round(mu)) + 5, int(round(mu)) + 7, 45, 65, 95, 120]
            current_day = int(day_choices[idx % len(day_choices)])
        elif idx < 480:
            # Anomalous cycle immunity (is_anomalous=True & out-of-range [7,90])
            scenario = "anomalous_immunity"
            n_cyc = int(rng.integers(4, 15))
            mu = float(rng.uniform(27.0, 31.0))
            cycles = [round(float(np.clip(mu + rng.normal(0.0, 1.5), 22.0, 36.0)), 1) for _ in range(n_cyc)]
            anom_flags = [False] * n_cyc
            anom_idx = int(rng.integers(1, n_cyc))
            anom_flags[anom_idx] = True
            cycles[anom_idx] = round(float(rng.choice([5.0, 48.0, 75.0, 110.0])), 1)
        else:
            # extra_signals luteal-phase learning & optional ovulation anchor
            scenario = "luteal_extra_signals"
            n_cyc = int(rng.integers(4, 12))
            mu = float(rng.uniform(27.0, 31.0))
            cycles = [round(float(np.clip(mu + rng.normal(0.0, 1.5), 23.0, 35.0)), 1) for _ in range(n_cyc)]
            anom_flags = [False] * n_cyc
            luteal_obs = [
                [round(float(rng.uniform(10.5, 14.5)), 2), 0.9] if i >= n_cyc - 3 else [None, 0.0]
                for i in range(n_cyc)
            ]
            if idx % 2 == 0:
                anchor_cfg = {
                    "ovulation_day_offset": round(float(mu - 13.0), 1),
                    "error_sd": 1.0,
                    "source_tag": "lh_peak",
                }

        state = AdaptiveModelState.initial(age, interpolate_prior=True)
        past_legal: list[float] = []
        for i, y in enumerate(cycles):
            obs_lut = luteal_obs[i][0] if luteal_obs else None
            a_wt = float(luteal_obs[i][1]) if luteal_obs else 0.0
            state = engine.ingest_cycle(
                state,
                y,
                is_anomalous=anom_flags[i],
                observed_luteal_days=obs_lut,
                anchor_weight=a_wt,
            ).state
            if not anom_flags[i] and 7.0 <= y <= 90.0:
                past_legal.append(y)

        anchor = (
            OvulationAnchor(
                ovulation_day_offset=float(anchor_cfg["ovulation_day_offset"]),
                error_sd=float(anchor_cfg["error_sd"]),
                source_tag=str(anchor_cfg["source_tag"]),
            )
            if anchor_cfg is not None
            else None
        )
        snap = engine.predict_as_of_day(state, current_cycle_day=current_day, anchor=anchor)
        feats = extract_features_v1(past_legal, state, age_years=age)
        state_json = state.to_json()

        vectors.append(
            {
                "id": f"av2_{idx:03d}",
                "scenario": scenario,
                "input": {
                    "age": age,
                    "cycles": cycles,
                    "is_anomalous": anom_flags,
                    "luteal_obs": luteal_obs,
                    "current_cycle_day": current_day,
                    "anchor": anchor_cfg,
                },
                "expected": {
                    "q10": snap.q10,
                    "q12": snap.q12,
                    "q15": snap.q15,
                    "q50": snap.q50,
                    "q85": snap.q85,
                    "q90": snap.q90,
                    "q92": snap.q92,
                    "sigma_post": snap.sigma_post,
                    "s_pred_log": snap.s_pred_log,
                    "n_eff": snap.n_eff,
                    "ml_gate_g": snap.ml_gate_g,
                    "p_single_cycle": snap.p_single_cycle,
                    "p_missed_cycle": snap.p_missed_cycle,
                    "should_prompt_skip_check": snap.should_prompt_skip_check,
                    "cp_state": state.cp_state,
                    "cp_reset_count": state.cp_reset_count,
                    "luteal_mu": state.luteal_mu,
                    "luteal_predictive_sd": state.luteal_predictive_sd,
                    "state_json_bytes": len(state_json.encode("utf-8")),
                    "features_v1": [_clean_float(feats[k]) for k in FEATURE_KEYS_V1],
                },
            }
        )

    return {
        "schema_version": "1.0.0",
        "engine_id": "statistical_adaptive_v2",
        "count": len(vectors),
        "tolerance_days": 1e-6,
        "seed": seed,
        "vectors": vectors,
    }


def generate_hybrid_golden_500(
    bundle: PiqbBundle,
    calibrator: MondrianCqrCalibrator,
    *,
    weights_sha256: str,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Generate 500 diverse cross-language parity vectors for the PIQB v1 hybrid pipeline + TreeSHAP."""
    rng = np.random.default_rng(seed)
    engine = AdaptiveEngine()
    cfg = FusionConfig(alpha_mode="asymmetric", residual_mode="relative_to_q50")
    vectors: list[dict[str, Any]] = []

    # Collect finite real split thresholds (excluding sentinel ±FLT_MAX) for cliff testing
    flat_thrs_raw = bundle.split_thresholds.reshape(-1)
    flat_feats_raw = bundle.split_features.reshape(-1)
    valid_thr_mask = np.isfinite(flat_thrs_raw) & (np.abs(flat_thrs_raw) < 1e30)
    flat_thrs = flat_thrs_raw[valid_thr_mask]
    flat_feats = flat_feats_raw[valid_thr_mask]

    for idx in range(500):
        age: float | None = None if idx % 7 == 0 else round(float(rng.uniform(18.0, 50.0)), 1)
        scenario: str
        force_ood = False
        force_phys_violation = False

        if idx < 75:
            # Level 0-B coldstart (n=0..2 -> g == 0.0)
            scenario = "coldstart_level0b"
            n_cyc = idx % 3
            mu = float(rng.uniform(26.0, 33.0))
            cycles = [round(float(np.clip(mu + rng.normal(0.0, 2.0), 18.0, 45.0)), 1) for _ in range(n_cyc)]
        elif idx < 325:
            # Typical active users spanning all 3 CQR-r buckets (<3.2, 3.2-6.0, >=6.0)
            scenario = "active_hybrid_level0"
            n_cyc = int(rng.integers(3, 45))
            bucket_pick = idx % 3
            if bucket_pick == 0:
                mu, sd = float(rng.uniform(26.0, 31.0)), float(rng.uniform(1.0, 2.6))
            elif bucket_pick == 1:
                mu, sd = float(rng.uniform(27.0, 35.0)), float(rng.uniform(3.3, 5.5))
            else:
                mu, sd = float(rng.uniform(32.0, 46.0)), float(rng.uniform(6.5, 11.0))
            cycles = [round(float(np.clip(mu + rng.normal(0.0, sd), 14.0, 80.0)), 1) for _ in range(n_cyc)]
        elif idx < 400:
            # Threshold cliff cases (exact thr - 1 ULP_f32, thr, thr + 1 ULP_f32)
            scenario = "threshold_cliff"
            n_cyc = int(rng.integers(5, 20))
            mu = float(rng.uniform(27.0, 32.0))
            cycles = [round(float(np.clip(mu + rng.normal(0.0, 2.5), 18.0, 50.0)), 1) for _ in range(n_cyc)]
        elif idx < 450:
            # Missing age / NaN routing & high anomaly rate
            scenario = "missing_and_anomalies"
            age = None
            n_cyc = int(rng.integers(4, 18))
            mu = float(rng.uniform(26.0, 32.0))
            cycles = [round(float(np.clip(mu + rng.normal(0.0, 2.2), 18.0, 48.0)), 1) for _ in range(n_cyc)]
            if n_cyc >= 4:
                cycles[2] = round(mu + 18.0, 1)
        elif idx < 475:
            # Extreme OOD circuit breaker (Level 1 fallback)
            scenario = "ood_level1_fallback"
            force_ood = True
            n_cyc = int(rng.integers(6, 15))
            cycles = [28.0 + float((i % 3) - 1) for i in range(n_cyc)]
        else:
            # Physiological invariant violation (Level 2 emergency fallback)
            scenario = "physiological_level2_fallback"
            force_phys_violation = True
            n_cyc = int(rng.integers(6, 15))
            cycles = [28.0 for _ in range(n_cyc)]

        state = engine.replay_cycles(cycles, age=age, interpolate_prior=True)
        snap = engine.predict_as_of_day(state, current_cycle_day=1)
        feats_dict = extract_features_v1(cycles, state, age_years=age)
        x_f32 = np.array([feats_dict[k] for k in FEATURE_KEYS_V1], dtype=np.float32)

        if scenario == "threshold_cliff":
            k_thr = idx % len(flat_thrs)
            f_slot = int(flat_feats[k_thr])
            thr_val = np.float32(flat_thrs[k_thr])
            step_mode = idx % 3
            if step_mode == 0:
                x_f32[f_slot] = np.nextafter(thr_val, np.float32(-np.inf))
            elif step_mode == 1:
                x_f32[f_slot] = thr_val
            else:
                x_f32[f_slot] = np.nextafter(thr_val, np.float32(np.inf))

        sd_raw_eb = float(x_f32[1]) if math.isfinite(float(x_f32[1])) else float(snap.sigma_post)
        period_start = date(2026, 6, 1)
        ref_date = date(2026, 6, 1) if not force_phys_violation else date(2026, 8, 1)

        s1 = stage1_from_adaptive(
            snap,
            sd_raw_eb=sd_raw_eb,
            config=cfg,
            period_start_date=period_start,
            reference_date=ref_date,
        )

        raw_tree_delta = eval_oblivious_tree_f32(bundle, x_f32)
        if force_ood:
            raw_for_pipe = np.array([-40.0, 35.0, 50.0], dtype=np.float64)
        else:
            raw_for_pipe = raw_tree_delta

        s2 = stage2_forward_and_ood(s1, raw_for_pipe, cfg)
        s3 = stage3_pre_cqr_clip(s2, cfg)
        s4 = stage4_sort_pre_cqr(s3)
        s5 = stage5_apply_cqr_and_sort(s4, calibrator, cfg)
        s6 = stage6_fuse_and_finalize(
            s5,
            cfg,
            stat_v1_fallback=lambda: (22.0, 28.0, 34.0),
        )

        # Compute exact Cube-Fold TreeSHAP for first 60 vectors (and every 10th thereafter) to keep JSON crisp
        shap_payload: dict[str, Any] | None = None
        if idx < 60 or idx % 10 == 0:
            sh = cube_fold_treeshap(bundle, x_f32)
            w_pre_width = max(s4.q_pre_sorted[2] - s4.q_pre_sorted[0], 1.0)
            dc = dual_channel_shap_decomposition(
                sh,
                g_gate=s1.g_gate,
                w_ml=s6.w_ml,
                rho_clamp_50=s3.rho_clamp_50,
                w_stat=s1.q_hi_stat - s1.q_lo_stat,
                c_scale=s5.c_scale,
                q_lo_cqr_factor=s5.q_lo_factor,
                q_hi_cqr_factor=s5.q_hi_factor,
                w_pre_width=w_pre_width,
                perm_raw=s4.perm_raw,
            )
            shap_payload = {
                "base_value": [float(v) for v in sh.base_value],
                "prediction": [float(v) for v in sh.prediction],
                "additivity_error": float(sh.additivity_error),
                "treeshap_point": [float(v) for v in dc.point_phi],
                "treeshap_width": [float(v) for v in dc.width_phi],
                "point_base": float(dc.point_base),
                "point_total": float(dc.point_total),
                "point_closure_err": float(dc.point_closure_err),
                "width_total": float(dc.width_total),
                "width_closure_err": float(dc.width_closure_err),
            }

        vectors.append(
            {
                "id": f"hyb_{idx:03d}",
                "scenario": scenario,
                "input": {
                    "age": age,
                    "cycles": cycles,
                    "features_f32": [_clean_float(float(v)) for v in x_f32],
                    "q_lo_stat": s1.q_lo_stat,
                    "q_50_stat": s1.q_50_stat,
                    "q_hi_stat": s1.q_hi_stat,
                    "sigma_post": s1.sigma_post,
                    "n_eff": s1.n_eff,
                    "sd_raw_eb": s1.sd_raw_eb,
                    "period_start": period_start.isoformat(),
                    "reference_date": ref_date.isoformat(),
                    "override_raw_delta": [float(v) for v in raw_for_pipe] if force_ood else None,
                },
                "expected": {
                    "raw_tree_delta": [float(v) for v in raw_tree_delta],
                    "clipped_delta": [float(v) for v in s3.clipped_delta],
                    "q_pre_sorted": [float(v) for v in s4.q_pre_sorted],
                    "cqr_calibrated": [float(v) for v in s5.q_cal_sorted],
                    "fused_pred": float(s6.pred_continuous),
                    "lower_continuous": float(s6.lower_continuous),
                    "upper_continuous": float(s6.upper_continuous),
                    "predicted_cycle": int(s6.pred_cycle_len_int),
                    "window_lower": int(s6.lower_cycle_len_int),
                    "window_upper": int(s6.upper_cycle_len_int),
                    "w_ml": float(s6.w_ml),
                    "sigma_ml": float(s6.sigma_ml),
                    "g_gate": float(s6.g_gate),
                    "cqr_bucket": int(s6.cqr_bucket),
                    "clip_applied": bool(s6.clip_applied),
                    "crossed_raw": bool(s6.crossed_raw),
                    "crossed_cal": bool(s6.crossed_cal),
                    "fallback_level": s6.degradation_level.value,
                    "fallback_reason": s6.fallback_reason,
                    "shap": shap_payload,
                },
            }
        )

    return {
        "schema_version": "1.0.0",
        "engine_id": "hybrid_edge_ai_v1",
        "weights_sha256": weights_sha256,
        "count": len(vectors),
        "tolerance_days": 1e-6,
        "shap_tolerance": 1e-12,
        "seed": seed,
        "vectors": vectors,
    }


def build_v4_1_forward_compat_manifest(base_manifest: BundleManifest) -> dict[str, Any]:
    """Create a synthetic v4.1 forward-compatibility manifest (`bundle_schema_version = 1.1.0`).

    Adds optional v4.1 features (`cycle.disruptor_flags`, `profile.lifecycle_state`) marked
    `required: false` so v4.0.1 engines can verify safe forward-compatible loading.
    """
    data = json.loads(base_manifest.to_json())
    data["bundle_schema_version"] = "1.1.0"
    data["model_version"] = "1.1.0-compat-test"
    data["optional_v4_1_signals"] = [
        {
            "key": "cycle.disruptor_flags",
            "source": "extra_signals",
            "signal_kind": "flag",
            "required": False,
            "nan_treatment": "AsFalse",
            "missing_encoding": "zero_bitmask",
            "fallback_value": 0.0,
            "family": "disruptors",
        },
        {
            "key": "profile.lifecycle_state",
            "source": "profile",
            "signal_kind": "category",
            "required": False,
            "nan_treatment": "AsFalse",
            "missing_encoding": "category_default_regular",
            "fallback_value": 0.0,
            "family": "lifecycle",
        },
    ]
    return data


def write_sha256sums(release_dir: Path, filenames: list[str]) -> Path:
    """Write standard `SHA256SUMS.txt` covering all released files in `release_dir`."""
    lines: list[str] = []
    for name in sorted(filenames):
        p = release_dir / name
        digest = compute_sha256_hex(p.read_bytes())
        lines.append(f"{digest}  {name}")
    out = release_dir / "SHA256SUMS.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_release_v1(
    candidate_dir: Path,
    output_dir: Path,
    *,
    model_card_text: str | None = None,
) -> dict[str, Any]:
    """Verify candidate PIQB v1 bundle and export complete release artifacts + 500 golden vectors."""
    output_dir.mkdir(parents=True, exist_ok=True)

    weights_src = candidate_dir / "weights.piqb"
    manifest_src = candidate_dir / "manifest.json"
    calibrator_src = candidate_dir / "calibrator.json"

    weights_bytes = weights_src.read_bytes()
    manifest = BundleManifest.from_json(manifest_src.read_text(encoding="utf-8"))
    bundle = verify_bundle_fail_closed(manifest, weights_bytes)
    calibrator = MondrianCqrCalibrator.load(calibrator_src)

    # Copy verified binary & manifest
    shutil.copy2(weights_src, output_dir / "weights.piqb")
    (output_dir / "manifest.json").write_text(manifest.to_json(indent=2) + "\n", encoding="utf-8")
    shutil.copy2(calibrator_src, output_dir / "calibrator.json")

    # Write v4.1 forward-compatibility manifest
    compat_manifest = build_v4_1_forward_compat_manifest(manifest)
    (output_dir / "manifest_v4_1_compat.json").write_text(
        json.dumps(compat_manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    # Write adaptive_v2 production champion spec
    champion_spec = {
        "schema_version": "1.0.0",
        "release_status": "PRODUCTION_CHAMPION",
        "engine_id": "statistical_adaptive_v2",
        "state_class_name": "AdaptiveModelState",
        "state_schema_version": 2,
        "tree_weights_bytes": 0,
        "state_json_max_bytes": 1024,
        "alpha_mode": "asymmetric_q12_q50_q92",
        "hermite_gate": {"n_low": 2.0, "n_high": 7.0},
        "experimental_hybrid_bundle": {
            "engine_id": manifest.engine_id,
            "model_id": manifest.model_id,
            "weights_file": "weights.piqb",
            "weights_size_bytes": len(weights_bytes),
            "weights_sha256": compute_sha256_hex(weights_bytes),
            "status": "EXPERIMENTAL_FUTURE_READY",
            "reason": "Utah clean-room cohort (M=581) too small for GBDT residual to beat closed-form adaptive_v2 on blind test_real; retained as verified PIQB v1 infrastructure for larger future clean-room cohorts.",
        },
    }
    (output_dir / "adaptive_v2_champion_spec.json").write_text(
        json.dumps(champion_spec, indent=2) + "\n",
        encoding="utf-8",
    )

    # Generate 500-vector golden suites
    av2_golden = generate_adaptive_v2_golden_500()
    (output_dir / "golden_vectors_adaptive_v2_500.json").write_text(
        json.dumps(av2_golden, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    hyb_golden = generate_hybrid_golden_500(
        bundle,
        calibrator,
        weights_sha256=compute_sha256_hex(weights_bytes),
    )
    (output_dir / "golden_vectors_hybrid_500.json").write_text(
        json.dumps(hyb_golden, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    released_files = [
        "weights.piqb",
        "manifest.json",
        "calibrator.json",
        "manifest_v4_1_compat.json",
        "adaptive_v2_champion_spec.json",
        "golden_vectors_adaptive_v2_500.json",
        "golden_vectors_hybrid_500.json",
    ]
    if model_card_text is not None:
        (output_dir / "MODEL_CARD.md").write_text(model_card_text, encoding="utf-8")
        released_files.append("MODEL_CARD.md")

    write_sha256sums(output_dir, released_files)
    return {
        "output_dir": str(output_dir),
        "weights_size_bytes": len(weights_bytes),
        "weights_sha256": compute_sha256_hex(weights_bytes),
        "adaptive_v2_golden_count": av2_golden["count"],
        "hybrid_golden_count": hyb_golden["count"],
        "files": released_files + ["SHA256SUMS.txt"],
    }
