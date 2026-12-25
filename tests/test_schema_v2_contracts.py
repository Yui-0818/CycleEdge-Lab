# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Tests for v2.0.0 / App v4.1.0 14-dim feature schema, PIQB v1 F=14 parity, and causal truncation."""

from __future__ import annotations

import math
import pathlib
import struct
from datetime import date

import numpy as np
import pytest
import yaml

from periodiq_ml.contracts import (
    DISRUPTOR_ILLNESS,
    DISRUPTOR_NONE,
    DISRUPTOR_TRAVEL_JETLAG,
    FEATURE_KEYS_V2,
    LEAF_DTYPE_FP32,
    MODALITY_BIT_MUCUS,
    MODALITY_BIT_S1_ONBOARDING,
    NAN_MODE_AS_FALSE,
    TREE_TYPE_CATBOOST_OBLIVIOUS,
    BundleManifest,
    CalibrationBucket,
    CalibrationCQR,
    CanarySelfTest,
    CervicalMucusLog,
    CycleV2,
    DailyRecord,
    FeatureMeta,
    FeatureSchemaEntry,
    FeatureVectorV2,
    MultiModalPredictionContext,
    OnboardingPrior,
    PiqbBundle,
    PpgRhrReading,
    Profile,
    TimedSignal,
    TimezoneObservation,
    WeightLog,
    compute_sha256_hex,
    deserialize_piqb_v1,
    eval_oblivious_tree_f32,
    serialize_piqb_v1,
    verify_bundle_fail_closed,
)


def test_feature_schema_v2_yaml_matches_v1_core7_and_optional_v2_slots() -> None:
    cfg_dir = pathlib.Path(__file__).resolve().parents[1] / "configs"
    v1 = yaml.safe_load((cfg_dir / "feature_schema_v1.yaml").read_text(encoding="utf-8"))
    v2 = yaml.safe_load((cfg_dir / "feature_schema_v2.yaml").read_text(encoding="utf-8"))

    assert v2["schema_version"] == "2.0.0"
    assert v2["num_features"] == 14
    assert len(v2["features"]) == 14

    # Slots 0..6 must be 100% identical to v1 core7
    for idx in range(7):
        f1 = v1["features"][idx]
        f2 = v2["features"][idx]
        assert f2["slot"] == idx
        assert f2["key"] == f1["key"] == FEATURE_KEYS_V2[idx]
        assert f2["family"] == f1["family"]
        assert f2["required"] == f1["required"]
        assert f2["nan_treatment"] == f1["nan_treatment"]

    # Slots 7..13 must all be optional (required: false) and match FEATURE_KEYS_V2
    for idx in range(7, 14):
        f2 = v2["features"][idx]
        assert f2["slot"] == idx
        assert f2["key"] == FEATURE_KEYS_V2[idx]
        assert f2["required"] is False

    # Forbidden list must block raw weight, height/BMI, and deferred lifecycle_state
    forbidden = set(v2["forbidden_features_v2"])
    assert "profile.height_cm" in forbidden
    assert "profile.bmi" in forbidden
    assert "profile.lifecycle_state" in forbidden


def test_piqb_v1_f14_alignment_roundtrip_and_manifest_verification() -> None:
    rng = np.random.default_rng(2026)
    T, D, K, F, B = 100, 4, 3, 14, 3
    leaves_per_tree = 1 << D

    feature_meta = tuple(
        FeatureMeta(
            feat_slot=i,
            nan_mode=NAN_MODE_AS_FALSE,
            signal_kind=1 if i in (6, 13) else 0,
            flags=1 if i >= 5 else 0,
            valid_min=-15.0,
            valid_max=63.0,
            fallback_val=0.0 if i in (6, 13) else float("nan"),
        )
        for i in range(F)
    )
    calibration = CalibrationCQR(
        buckets=(
            CalibrationBucket(2.4, 0.74, -0.10, 0.02),
            CalibrationBucket(4.0, 0.72, -0.05, 0.12),
            CalibrationBucket(8.5, 0.76, 0.00, 0.00),
        ),
        lambda_var=0.20,
    )
    bundle = PiqbBundle(
        num_trees=T,
        depth=D,
        num_heads=K,
        num_features=F,
        tree_type=TREE_TYPE_CATBOOST_OBLIVIOUS,
        leaf_dtype=LEAF_DTYPE_FP32,
        scale=1.0,
        biases=np.array([-0.1, 0.0, 0.1], dtype=np.float64),
        base_expectation=np.zeros(K, dtype=np.float64),
        feature_meta=feature_meta,
        calibration=calibration,
        split_thresholds=rng.normal(0.0, 4.0, size=(T, D)).astype(np.float32),
        leaf_values=rng.normal(0.0, 0.2, size=(T, leaves_per_tree, K)).astype(np.float32),
        split_features=rng.integers(0, F, size=(T, D), dtype=np.uint8),
        leaf_weights=rng.integers(0, 65535, size=(T, leaves_per_tree), dtype=np.uint16),
    )

    raw = serialize_piqb_v1(bundle)
    # F=14 adds 7 * 16 = 112 B to FeatureMeta vs F=7 (24792 + 112 = 24904 B), still 8-byte aligned!
    assert len(raw) == 24904
    assert len(raw) % 8 == 0

    off1, off2, off3, off4, off5, off6, off7, total_bytes = struct.unpack_from("<7II", raw, 16)
    assert (off1, off2, off3, off4, off5, off6, off7, total_bytes) == (
        64,
        120,
        344,
        504,
        2104,
        21304,
        24504,
        24904,
    )
    assert off1 % 8 == 0 and off2 % 4 == 0 and off3 % 8 == 0 and off4 % 4 == 0 and off5 % 8 == 0

    parsed = deserialize_piqb_v1(raw)
    fv = FeatureVectorV2(
        lag1_dev=-1.5,
        sd_raw_eb=2.8,
        cld_med=2.0,
        n_eff=8.0,
        anom_rate=0.05,
        age_years=29.0,
        age_is_missing=0.0,
        self_regularity_code=0.0,
        mucus_peak_cd=14.0,
        active_modality_mask=float(MODALITY_BIT_S1_ONBOARDING | MODALITY_BIT_MUCUS),
    )
    x_f32 = fv.to_float32_array()
    assert x_f32.shape == (14,) and x_f32.dtype == np.float32
    assert fv.to_core7_float32_array().shape == (7,)

    y_orig = eval_oblivious_tree_f32(bundle, x_f32)
    y_parsed = eval_oblivious_tree_f32(parsed, x_f32)
    assert float(np.max(np.abs(y_orig - y_parsed))) == 0.0

    # Verify 5-gate Fail-Closed manifest with F=14 and NaN-free canary
    canary_in = tuple(0.0 if math.isnan(float(v)) else float(v) for v in x_f32)
    expected_q = tuple(float(v) for v in eval_oblivious_tree_f32(parsed, canary_in))
    manifest = BundleManifest(
        bundle_schema_version="1.1.0",
        model_id="hybrid_mq_v2_f14",
        model_version="2.0.0",
        engine_id="hybrid_edge_ai_v2",
        base_engine_id="statistical_adaptive_v2_enhanced",
        min_host_domain_semver="4.1.0",
        max_host_domain_major=4,
        tree_spec={
            "family": "catboost_oblivious",
            "quantiles": [0.10, 0.50, 0.90],
            "num_trees": T,
            "depth": D,
            "threshold_dtype": "float32",
            "leaf_dtype": "float32",
            "has_leaf_weights": True,
        },
        feature_schema=tuple(
            FeatureSchemaEntry(
                slot=i,
                key=FEATURE_KEYS_V2[i],
                source="statistical_state" if i < 5 else "optional_v2",
                signal_kind="flag" if i in (6, 13) else "numeric",
                required=(i < 7 and i != 5),
                nan_treatment="AsFalse",
                missing_encoding="zero_one" if i == 6 else "nan",
                family="core" if i < 7 else "v2_optional",
            )
            for i in range(F)
        ),
        calibration_summary={"num_buckets": B, "target_coverage": 0.80},
        artifacts={
            "weights_file": "weights.piqb",
            "weights_size_bytes": len(raw),
            "weights_sha256": compute_sha256_hex(raw),
        },
        canary_self_test=CanarySelfTest(input_f32=canary_in, expected_raw_q=expected_q, tolerance=1e-12),
        provenance={"clean_room_verified": True},
    )
    verified = verify_bundle_fail_closed(manifest, raw, registered_feature_keys=FEATURE_KEYS_V2[:7])
    assert verified.num_features == 14


def test_multimodal_context_strict_point_in_time_truncation_all_6_signals() -> None:
    ref = date(2026, 6, 15)
    ctx = MultiModalPredictionContext(
        reference_date=ref,
        cycles=(
            CycleV2(date(2026, 5, 1), date(2026, 5, 5), 28.0, 5, False, DISRUPTOR_ILLNESS),
            CycleV2(date(2026, 5, 29), date(2026, 6, 2), 30.0, 5, True, DISRUPTOR_TRAVEL_JETLAG),
            CycleV2(date(2026, 6, 14), date(2026, 6, 18), None, 5, False, DISRUPTOR_NONE),
            CycleV2(date(2026, 6, 20), date(2026, 6, 24), 28.0, 5, False, DISRUPTOR_ILLNESS),
        ),
        daily_records=(
            DailyRecord(date(2026, 6, 15), pain_present=True, pain_level=2),
            DailyRecord(date(2026, 6, 16), pain_present=True, pain_level=5),
        ),
        profile=Profile(birthday=date(1996, 6, 15)),
        onboarding_prior=OnboardingPrior(typical_cycle_days=29.0, self_regularity="regular"),
        weight_logs=(
            WeightLog(date(2026, 4, 1), 58.0),
            WeightLog(date(2026, 6, 15), 55.0),
            WeightLog(date(2026, 6, 16), 54.0),  # future!
        ),
        timezone_observations=(
            TimezoneObservation(date(2026, 6, 1), 480),
            TimezoneObservation(date(2026, 6, 15), 0),
            TimezoneObservation(date(2026, 6, 17), -300),  # future!
        ),
        mucus_logs=(
            CervicalMucusLog(date(2026, 6, 14), "eggwhite"),
            CervicalMucusLog(date(2026, 6, 15), "dry"),
            CervicalMucusLog(date(2026, 6, 16), "dry"),  # future!
        ),
        ppg_readings=(
            PpgRhrReading(date(2026, 6, 14), bpm=61.0, sqi=0.88),
            PpgRhrReading(date(2026, 6, 15), bpm=64.0, sqi=0.60),  # auto rejected (sqi < 0.75)
            PpgRhrReading(date(2026, 6, 16), bpm=65.0, sqi=0.90),  # future!
        ),
        extra_signals={"custom": (TimedSignal(date(2026, 6, 15), 1.0), TimedSignal(date(2026, 6, 18), 2.0))},
    )

    assert ctx.has_future_leakage is True
    safe = ctx.as_of_reference_date()
    assert safe.has_future_leakage is False

    # Cycles: future cycle dropped, crossing cycle length cleared, ongoing period end cleared
    assert len(safe.cycles) == 3
    assert safe.cycles[0].disruptor_flags == DISRUPTOR_ILLNESS
    assert safe.cycles[1].cycle_length is None and safe.cycles[1].is_anomalous is False
    assert safe.cycles[2].period_end is None and safe.cycles[2].period_days is None

    # All 6 new signals strictly truncated <= reference_date
    assert len(safe.daily_records) == 1
    assert len(safe.weight_logs) == 2 and all(w.recorded_date <= ref for w in safe.weight_logs)
    assert len(safe.timezone_observations) == 2 and all(t.observed_date <= ref for t in safe.timezone_observations)
    assert len(safe.mucus_logs) == 2 and all(m.recorded_date <= ref for m in safe.mucus_logs)
    assert len(safe.ppg_readings) == 2 and all(p.recorded_date <= ref for p in safe.ppg_readings)
    assert safe.ppg_readings[0].accepted is True
    assert safe.ppg_readings[1].accepted is False
    assert safe.extra_signals is not None and len(safe.extra_signals["custom"]) == 1


def test_zero_boilerplate_defaults_and_validation_guards() -> None:
    # Minimal zero-boilerplate context works with only reference_date
    minimal = MultiModalPredictionContext(reference_date=date(2026, 6, 15))
    assert not minimal.has_future_leakage
    assert minimal.as_of_reference_date() == minimal

    # Invalid ranges rejected fail-closed
    with pytest.raises(ValueError):
        OnboardingPrior(typical_cycle_days=10.0)
    with pytest.raises(ValueError):
        OnboardingPrior(self_regularity="invalid_label")
    with pytest.raises(ValueError):
        CervicalMucusLog(date(2026, 6, 15), "watery")
    with pytest.raises(ValueError):
        PpgRhrReading(date(2026, 6, 15), bpm=65.0, sqi=0.50, accepted=True)
    with pytest.raises(ValueError):
        WeightLog(date(2026, 6, 15), weight_kg=5.0)
