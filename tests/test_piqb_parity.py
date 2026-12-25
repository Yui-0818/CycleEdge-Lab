# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Unit tests for PIQB v1 binary parity, alignment, manifest 5-gate verification, and domain contracts."""

from __future__ import annotations

import dataclasses
import math
import struct
from datetime import date

import numpy as np
import pytest
import yaml

from periodiq_ml.contracts import (
    LEAF_DTYPE_FP16,
    LEAF_DTYPE_FP32,
    LEAF_DTYPE_INT16_HEAD,
    NAN_MODE_AS_FALSE,
    NAN_MODE_AS_TRUE,
    PIQB_HEADER_SIZE,
    TREE_TYPE_CATBOOST_OBLIVIOUS,
    AdaptiveModelState,
    BundleManifest,
    CalibrationBucket,
    CalibrationCQR,
    CanarySelfTest,
    Cycle,
    DailyRecord,
    FeatureMeta,
    FeatureSchemaEntry,
    FeatureVector,
    ManifestVerificationError,
    PiqbBundle,
    PiqbFormatError,
    PredictionContext,
    Profile,
    TimedSignal,
    compute_sha256_hex,
    deserialize_piqb_v1,
    eval_oblivious_tree_f32,
    round_half_even,
    serialize_piqb_v1,
    verify_bundle_fail_closed,
)


def _make_sample_bundle(
    *,
    T: int = 100,
    D: int = 4,
    K: int = 3,
    F: int = 7,
    B: int = 3,
    leaf_dtype: int = LEAF_DTYPE_FP32,
    include_weights: bool = True,
    seed: int = 42,
) -> PiqbBundle:
    rng = np.random.default_rng(seed)
    feature_meta = tuple(
        FeatureMeta(
            feat_slot=i,
            nan_mode=NAN_MODE_AS_FALSE,
            signal_kind=1 if i == 6 else 0,
            flags=1 if i == 5 else 0,
            valid_min=-15.0,
            valid_max=60.0,
            fallback_val=float("nan") if i == 5 else 0.0,
        )
        for i in range(F)
    )
    buckets = tuple(
        CalibrationBucket(
            center=2.0 + 3.0 * b,
            c_scale=1.0 + 0.05 * b,
            q_lo=0.10 + 0.02 * b,
            q_hi=0.12 + 0.03 * b,
        )
        for b in range(B)
    )
    calibration = CalibrationCQR(buckets=buckets, lambda_var=0.20)
    split_thresholds = rng.normal(0.0, 5.0, size=(T, D)).astype(np.float32)
    split_features = rng.integers(0, F, size=(T, D), dtype=np.uint8)
    leaves_per_tree = 1 << D

    leaf_int16_scales = None
    if leaf_dtype == LEAF_DTYPE_FP32:
        leaf_values = rng.normal(0.0, 0.25, size=(T, leaves_per_tree, K)).astype(np.float32)
    elif leaf_dtype == LEAF_DTYPE_FP16:
        leaf_values = rng.normal(0.0, 0.25, size=(T, leaves_per_tree, K)).astype(np.float16)
    else:
        leaf_int16_scales = np.array([1e-4 * (k + 1) for k in range(K)], dtype=np.float64)
        leaf_values = rng.integers(-5000, 5000, size=(T, leaves_per_tree, K), dtype=np.int16)

    leaf_weights = (
        rng.integers(0, 65535, size=(T, leaves_per_tree), dtype=np.uint16)
        if include_weights
        else None
    )

    return PiqbBundle(
        num_trees=T,
        depth=D,
        num_heads=K,
        num_features=F,
        tree_type=TREE_TYPE_CATBOOST_OBLIVIOUS,
        leaf_dtype=leaf_dtype,
        scale=1.0,
        biases=np.linspace(-0.2, 0.2, K, dtype=np.float64),
        base_expectation=np.zeros(K, dtype=np.float64),
        feature_meta=feature_meta,
        calibration=calibration,
        split_thresholds=split_thresholds,
        leaf_values=leaf_values,
        split_features=split_features,
        leaf_weights=leaf_weights,
        leaf_int16_scales=leaf_int16_scales,
    )


def _make_manifest(bundle: PiqbBundle, raw: bytes) -> BundleManifest:
    # Conflict Resolution #1: stat.cld_med in variability family with canary ~2.0 (NOT 28.0)
    canary_in = (-1.5, 2.8, 2.0, 6.0, 0.05, 29.0, 0.0)[: bundle.num_features]
    if len(canary_in) < bundle.num_features:
        canary_in = canary_in + (0.0,) * (bundle.num_features - len(canary_in))
    expected_q = tuple(float(v) for v in eval_oblivious_tree_f32(bundle, canary_in))

    keys = [
        ("stat.lag1_dev", "recent_rhythm", True),
        ("stat.sd_raw_eb", "variability", True),
        ("stat.cld_med", "variability", True),
        ("stat.n_eff", "history_depth", True),
        ("stat.anom_rate", "variability", True),
        ("profile.age_years", "age_prior", False),
        ("profile.age_is_missing", "age_prior", True),
    ]
    schema_entries = tuple(
        FeatureSchemaEntry(
            slot=i,
            key=keys[i][0] if i < len(keys) else f"extra.feat_{i}",
            source="statistical_state" if i < 5 else "profile",
            signal_kind="flag" if i == 6 else "numeric",
            required=keys[i][2] if i < len(keys) else False,
            nan_treatment="AsFalse",
            missing_encoding="zero_one" if i == 6 else "nan",
            family=keys[i][1] if i < len(keys) else "extra",
        )
        for i in range(bundle.num_features)
    )
    return BundleManifest(
        bundle_schema_version="1.0.0",
        model_id="hybrid_mq_residual",
        model_version="1.0.0",
        engine_id="hybrid_edge_ai_v1",
        base_engine_id="statistical_adaptive_v2",
        min_host_domain_semver="4.0.1",
        max_host_domain_major=4,
        tree_spec={
            "family": "catboost_oblivious",
            "quantiles": [0.10, 0.50, 0.90][: bundle.num_heads],
            "num_trees": bundle.num_trees,
            "depth": bundle.depth,
            "threshold_dtype": "float32",
            "leaf_dtype": "float32",
            "split_operator": "gt_f32",
            "bit_order": "lsb_depth_0",
            "has_leaf_weights": bundle.leaf_weights is not None,
        },
        feature_schema=schema_entries,
        calibration_summary={
            "method": "hybrid_mondrian_scaled_two_sided_cqr_r",
            "bucket_feature": "stat.sd_raw_eb",
            "num_buckets": len(bundle.calibration.buckets),
            "target_coverage": 0.80,
            "gating_type": "cubic_hermite_n_eff",
        },
        artifacts={
            "weights_file": "weights.piqb",
            "weights_size_bytes": len(raw),
            "weights_sha256": compute_sha256_hex(raw),
        },
        canary_self_test=CanarySelfTest(
            input_f32=canary_in,
            expected_raw_q=expected_q,
            tolerance=1e-12,
        ),
        provenance={"clean_room_verified": True},
    )


def test_default_fp32_exact_byte_offsets_and_size() -> None:
    """Verify exact Blueprint §3.1 byte offsets for T=100, D=4, K=3, F=7, B=3 FP32."""
    bundle = _make_sample_bundle(T=100, D=4, K=3, F=7, B=3, leaf_dtype=LEAF_DTYPE_FP32)
    raw = serialize_piqb_v1(bundle)

    # Exact total size from Blueprint §3.1: 24,792 bytes (24.21 KB)
    assert len(raw) == 24792
    assert len(raw) % 8 == 0

    # Unpack offsets directly from FixedHeader
    offsets = struct.unpack_from("<7II", raw, 16)
    off1, off2, off3, off4, off5, off6, off7, total_bytes = offsets
    assert (off1, off2, off3, off4, off5, off6, off7, total_bytes) == (
        64,
        120,
        232,
        392,
        1992,
        21192,
        24392,
        24792,
    )

    # Verify round-trip & CalibrationCQR slot 0 == lambda_var (Conflict Resolution #7)
    parsed = deserialize_piqb_v1(raw)
    assert parsed.calibration.lambda_var == pytest.approx(0.20, abs=0.0)
    assert np.array_equal(parsed.split_thresholds, bundle.split_thresholds)
    assert np.array_equal(parsed.leaf_values, bundle.leaf_values)
    assert np.array_equal(parsed.split_features, bundle.split_features)
    assert parsed.leaf_weights is not None and bundle.leaf_weights is not None
    assert np.array_equal(parsed.leaf_weights, bundle.leaf_weights)


@pytest.mark.parametrize(
    "T,D,K,F,B,leaf_dtype,include_weights",
    [
        (100, 4, 3, 7, 3, LEAF_DTYPE_FP16, True),
        (100, 4, 3, 7, 3, LEAF_DTYPE_INT16_HEAD, True),
        (250, 5, 4, 9, 4, LEAF_DTYPE_FP32, True),  # Arbitrary larger model (D-10 flexibility)
        (17, 3, 2, 5, 2, LEAF_DTYPE_FP32, False),  # Odd T requiring padding before LeafValues & tail
    ],
)
def test_arbitrary_dimensions_and_dtypes_round_trip(
    T: int, D: int, K: int, F: int, B: int, leaf_dtype: int, include_weights: bool
) -> None:
    bundle = _make_sample_bundle(
        T=T, D=D, K=K, F=F, B=B, leaf_dtype=leaf_dtype, include_weights=include_weights
    )
    raw = serialize_piqb_v1(bundle)
    assert len(raw) % 8 == 0

    # Check alignment invariants in header
    off1, off2, off3, off4, off5, off6, off7, total_bytes = struct.unpack_from("<7II", raw, 16)
    assert off1 % 8 == 0
    assert off2 % 4 == 0
    assert off3 % 8 == 0
    assert off4 % 4 == 0
    assert off5 % 8 == 0
    if include_weights:
        assert off6 % 2 == 0
    assert total_bytes == len(raw)

    parsed = deserialize_piqb_v1(raw)
    x = np.linspace(-2.0, 10.0, F, dtype=np.float32)
    y_orig = eval_oblivious_tree_f32(bundle, x)
    y_parsed = eval_oblivious_tree_f32(parsed, x)
    assert np.max(np.abs(y_orig - y_parsed)) == 0.0


def test_malformed_and_corrupt_headers_rejected() -> None:
    bundle = _make_sample_bundle(T=10, D=3, K=3, F=7, B=3)
    raw = bytearray(serialize_piqb_v1(bundle))

    # Truncated buffer
    with pytest.raises(PiqbFormatError):
        deserialize_piqb_v1(bytes(raw[:32]))

    # Bad magic
    bad_magic = bytearray(raw)
    bad_magic[0:4] = b"NOPE"
    with pytest.raises(PiqbFormatError):
        deserialize_piqb_v1(bytes(bad_magic))

    # Bad version
    bad_ver = bytearray(raw)
    struct.pack_into("<H", bad_ver, 4, 99)
    with pytest.raises(PiqbFormatError):
        deserialize_piqb_v1(bytes(bad_ver))

    # Misaligned off5 (not multiple of 8)
    bad_align = bytearray(raw)
    off5 = struct.unpack_from("<I", bad_align, 16 + 4 * 4)[0]
    struct.pack_into("<I", bad_align, 16 + 4 * 4, off5 + 2)
    with pytest.raises(PiqbFormatError):
        deserialize_piqb_v1(bytes(bad_align))

    # NaN injected into leaf value
    bad_nan = bytearray(raw)
    off5 = struct.unpack_from("<I", bad_nan, 16 + 4 * 4)[0]
    struct.pack_into("<f", bad_nan, off5, float("nan"))
    with pytest.raises(PiqbFormatError):
        deserialize_piqb_v1(bytes(bad_nan))


def test_manifest_five_gate_fail_closed_and_canary() -> None:
    bundle = _make_sample_bundle(T=20, D=4, K=3, F=7, B=3)
    raw = serialize_piqb_v1(bundle)
    manifest = _make_manifest(bundle, raw)

    # Round-trip manifest JSON
    parsed_manifest = BundleManifest.from_json(manifest.to_json())
    verified = verify_bundle_fail_closed(parsed_manifest, raw)
    assert verified.num_trees == 20

    # Gate 3: 1-bit flip triggers sha256_mismatch
    corrupted = bytearray(raw)
    corrupted[-1] ^= 0x01
    with pytest.raises(ManifestVerificationError) as exc_info:
        verify_bundle_fail_closed(parsed_manifest, bytes(corrupted))
    assert exc_info.value.reason_code == "sha256_mismatch"

    # Gate 5: Wrong canary expected value triggers canary_failed
    bad_canary = dataclasses.replace(
        parsed_manifest,
        canary_self_test=CanarySelfTest(
            input_f32=parsed_manifest.canary_self_test.input_f32,
            expected_raw_q=(999.0, 999.0, 999.0),
            tolerance=1e-12,
        ),
    )
    with pytest.raises(ManifestVerificationError) as exc_info:
        verify_bundle_fail_closed(bad_canary, raw)
    assert exc_info.value.reason_code == "canary_failed"


def test_nan_routing_as_false_vs_as_true() -> None:
    bundle = _make_sample_bundle(T=1, D=1, K=1, F=2, B=1)
    # Replace slot 0 with AsFalse, slot 1 with AsTrue
    fm0 = FeatureMeta(0, NAN_MODE_AS_FALSE, 0, 0, -10.0, 10.0, float("nan"))
    fm1 = FeatureMeta(1, NAN_MODE_AS_TRUE, 0, 0, -10.0, 10.0, float("nan"))
    leaves = np.array([[[1.0], [10.0]]], dtype=np.float32)  # leaf 0 -> 1.0, leaf 1 -> 10.0
    b_false = PiqbBundle(
        num_trees=1,
        depth=1,
        num_heads=1,
        num_features=2,
        tree_type=TREE_TYPE_CATBOOST_OBLIVIOUS,
        leaf_dtype=LEAF_DTYPE_FP32,
        scale=1.0,
        biases=np.zeros(1),
        base_expectation=np.zeros(1),
        feature_meta=(fm0, fm1),
        calibration=bundle.calibration,
        split_thresholds=np.array([[0.0]], dtype=np.float32),
        leaf_values=leaves,
        split_features=np.array([[0]], dtype=np.uint8),
    )
    b_true = PiqbBundle(**{**b_false.__dict__, "split_features": np.array([[1]], dtype=np.uint8)})
    assert eval_oblivious_tree_f32(b_false, [float("nan"), float("nan")])[0] == pytest.approx(1.0)
    assert eval_oblivious_tree_f32(b_true, [float("nan"), float("nan")])[0] == pytest.approx(10.0)


def test_domain_contracts_and_point_in_time_truncation() -> None:
    assert round_half_even(28.5) == 28
    assert round_half_even(29.5) == 30

    state = AdaptiveModelState(recent_log_cycles=(math.log(28.0),) * 6)
    raw_json = state.to_json()
    assert len(raw_json.encode("utf-8")) < 1024
    assert AdaptiveModelState.from_json(raw_json) == state

    ref = date(2026, 6, 15)
    ctx = PredictionContext(
        reference_date=ref,
        cycles=(
            Cycle(date(2026, 5, 1), date(2026, 5, 5), 28.0, 5, False),
            Cycle(date(2026, 5, 29), date(2026, 6, 2), 30.0, 5, True),  # ends 2026-06-28 > ref
            Cycle(date(2026, 6, 14), date(2026, 6, 18), None, 5, False),  # ongoing period
            Cycle(date(2026, 6, 20), date(2026, 6, 24), 28.0, 5, False),  # future start
        ),
        daily_records=(
            DailyRecord(date(2026, 6, 15), pain_present=True, pain_level=3),
            DailyRecord(date(2026, 6, 16), pain_present=True, pain_level=4),
        ),
        profile=Profile(birthday=date(1996, 6, 15)),
        extra_signals={"lh": (TimedSignal(date(2026, 6, 14), True), TimedSignal(date(2026, 6, 17), True))},
    )
    assert ctx.has_future_leakage
    safe = ctx.as_of_reference_date()
    assert not safe.has_future_leakage
    assert safe.cycles is not None and len(safe.cycles) == 3
    assert safe.cycles[1].cycle_length is None and safe.cycles[1].is_anomalous is False
    assert safe.cycles[2].period_end is None and safe.cycles[2].period_days is None
    assert safe.daily_records is not None and len(safe.daily_records) == 1
    assert safe.extra_signals is not None and len(safe.extra_signals["lh"]) == 1

    fv = FeatureVector(-1.5, 2.8, 2.0, 6.0, 0.05, 30.0, 0.0)
    arr = fv.to_float32_array()
    assert arr.dtype == np.float32 and arr.shape == (7,)


def test_yaml_configs_parse_and_match_conflict_resolutions() -> None:
    import pathlib

    cfg_dir = pathlib.Path(__file__).resolve().parents[1] / "configs"
    feat_cfg = yaml.safe_load((cfg_dir / "feature_schema_v1.yaml").read_text(encoding="utf-8"))
    cld = next(f for f in feat_cfg["features"] if f["key"] == "stat.cld_med")
    assert cld["family"] == "variability"
    assert cld["canary_sample_f32"] == pytest.approx(2.0)

    prov_cfg = yaml.safe_load((cfg_dir / "provenance_allowlist.yaml").read_text(encoding="utf-8"))
    quarantine_ids = {d["dataset_id"] for d in prov_cfg["quarantine_blind_eval_only"]}
    assert "marquette_nfp" in quarantine_ids
    assert "physionet_mcphases" in quarantine_ids

    priors_cfg = yaml.safe_load((cfg_dir / "adaptive_v2_priors.yaml").read_text(encoding="utf-8"))
    assert priors_cfg["state_class_name"] == "AdaptiveModelState"
    assert priors_cfg["schema_version"] == 2
    assert len(priors_cfg["log_nig_priors"]["strata"]) == 8

    gates_cfg = yaml.safe_load((cfg_dir / "promotion_gates.yaml").read_text(encoding="utf-8"))
    assert gates_cfg["gates"]["compliance_and_leakage"]["G_A1_cleanroom_allowlist"]["priority"] == "P0"
