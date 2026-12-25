# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Unit tests for v2.0 Dual-Regime Multi-Modal Mature Hybrid (`F=14`, `n<6` vs `n>=6`)."""

from __future__ import annotations

import numpy as np
import pytest

from periodiq_ml.adaptive_v2.multimodal_fusion import FEATURE_KEYS_V2
from periodiq_ml.contracts.manifest import BundleManifest, CanarySelfTest, FeatureSchemaEntry, compute_sha256_hex, verify_bundle_fail_closed
from periodiq_ml.contracts.piqb_v1 import (
    LEAF_DTYPE_FP32,
    CalibrationBucket,
    CalibrationCQR,
    deserialize_piqb_v1,
    eval_oblivious_tree_f32,
    serialize_piqb_v1,
)
from periodiq_ml.models.catboost_mq import CatBoostMqConfig, CatBoostMqModel
from periodiq_ml.models.cqr_mondrian import CalibrationFitConfig, MondrianCqrCalibrator
from periodiq_ml.models.v2_mature_hybrid import (
    DEFAULT_FEATURE_META_V2,
    V2DualRegimeConfig,
    V2DualRegimePredictor,
    build_default_feature_meta_v2,
    compute_v2_regime_gate,
)


class _FixedResidualModel:
    """Deterministic stub returning constant residual quantiles relative to q50_l12."""

    def __init__(self, out_q: tuple[float, float, float]) -> None:
        self.out_q = np.asarray(out_q, dtype=np.float64)
        self.calls = 0

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.calls += X.shape[0]
        return np.tile(self.out_q[None, :], (X.shape[0], 1))


def _dummy_cal() -> MondrianCqrCalibrator:
    cal = CalibrationCQR(
        buckets=(
            CalibrationBucket(2.0, 1.0, 0.05, 0.05),
            CalibrationBucket(4.5, 1.0, 0.05, 0.10),
            CalibrationBucket(8.0, 1.0, 0.05, 0.15),
        ),
        lambda_var=0.20,
        sigma_floor_ratio=0.55,
        clamp_sigma_mult=1.5,
    )
    return MondrianCqrCalibrator(cal, CalibrationFitConfig())


def test_regime_gate_hard_n6_vs_smooth_n4_6() -> None:
    """Verify hard_n6 step and smooth_n4_6 Hermite monotonicity."""
    for n in range(0, 6):
        assert compute_v2_regime_gate(n, float(n), gate_mode="hard_n6") == 0.0
    for n in range(6, 15):
        assert compute_v2_regime_gate(n, float(n), gate_mode="hard_n6") == 1.0

    prev = 0.0
    for ne in np.linspace(3.5, 6.5, 31):
        g = compute_v2_regime_gate(6, float(ne), gate_mode="smooth_n4_6")
        if ne <= 4.0:
            assert g == 0.0
        elif ne >= 6.0:
            assert g == 1.0
        assert g >= prev - 1e-15
        prev = g


def test_n_lt_6_zero_tree_contribution_and_signal_aware_identity() -> None:
    """Regime A (n < 6) never calls residual model; signal_aware_only skips when mask==0."""
    stub = _FixedResidualModel((-20.0, 10.0, 20.0))
    pred = V2DualRegimePredictor(
        model=stub,
        calibrator=_dummy_cal(),
        config=V2DualRegimeConfig(gate_mode="hard_n6", signal_aware_only=False),
    )
    x = np.full(14, np.nan, dtype=np.float32)
    x[13] = 0.0
    out_early = pred.predict_single(
        q_lo_l12=24.0, q_50_l12=28.0, q_hi_l12=32.0, sigma_l12=3.0,
        n_valid=5, n_eff=4.5, sd_raw_eb=2.5, features_v2=x,
    )
    assert out_early.g_gate == 0.0
    assert out_early.w_ml == 0.0
    assert out_early.pred_continuous == pytest.approx(28.0)
    assert out_early.lower_continuous == pytest.approx(24.0)
    assert out_early.upper_continuous == pytest.approx(32.0)
    assert stub.calls == 0  # Strictly zero forward pass!

    # signal_aware_only bypasses Layer 3 ML even at n=10 when active_modality_mask == 0
    pred_sa = V2DualRegimePredictor(
        model=stub,
        calibrator=_dummy_cal(),
        config=V2DualRegimeConfig(gate_mode="hard_n6", signal_aware_only=True),
    )
    out_sa = pred_sa.predict_single(
        q_lo_l12=24.0, q_50_l12=28.0, q_hi_l12=32.0, sigma_l12=3.0,
        n_valid=10, n_eff=8.0, sd_raw_eb=2.5, features_v2=x, active_modality_mask=0,
    )
    assert out_sa.g_gate == 0.0
    assert out_sa.w_ml == 0.0
    assert stub.calls == 0


def test_mature_no_double_counting_and_zero_ood() -> None:
    """Mature n >= 6 applies relative_to_q50 alignment cleanly with zero double-counting."""
    stub = _FixedResidualModel((-4.2, 0.3, 4.6))
    pred = V2DualRegimePredictor(
        model=stub,
        calibrator=None,
        config=V2DualRegimeConfig(gate_mode="hard_n6", signal_aware_only=False),
    )
    x = np.zeros(14, dtype=np.float32)
    x[13] = 16.0  # mucus active
    out = pred.predict_single(
        q_lo_l12=24.0, q_50_l12=28.0, q_hi_l12=32.0, sigma_l12=3.0,
        n_valid=8, n_eff=6.5, sd_raw_eb=2.5, features_v2=x,
    )
    assert stub.calls == 1
    assert out.g_gate == 1.0
    assert 0.0 < out.w_ml <= 0.768
    # Unclipped bounds must be near 28 - 4.2 = 23.8 and 28 + 4.6 = 32.6 (NOT 24 - 4.2 = 19.8!)
    assert out.lower_continuous == pytest.approx(23.8, abs=1e-6)
    assert out.upper_continuous == pytest.approx(32.6, abs=1e-6)
    assert not out.clip_applied


def test_zero_quantile_crossing_5000_random_missingness_masks() -> None:
    """0/5,000 crossings under arbitrary random missingness across all 14 features."""
    rng = np.random.default_rng(2027)
    stub = _FixedResidualModel((-2.0, 0.5, -1.5))  # Deliberately inverted!
    pred = V2DualRegimePredictor(
        model=stub,
        calibrator=_dummy_cal(),
        config=V2DualRegimeConfig(gate_mode="smooth_n4_6"),
    )
    n = 5000
    X = rng.normal(0.0, 3.0, size=(n, 14)).astype(np.float32)
    miss = rng.random(size=(n, 14)) < 0.45
    X[miss] = np.nan
    X[:, 13] = rng.integers(0, 64, size=n).astype(np.float32)
    q50 = rng.uniform(14.0, 70.0, size=n)
    qlo = q50 + rng.uniform(-12.0, 12.0, size=n)
    qhi = q50 + rng.uniform(-12.0, 12.0, size=n)
    sig = rng.uniform(1.5, 18.0, size=n)
    nv = rng.integers(0, 18, size=n)
    ne = rng.uniform(0.0, 16.0, size=n)
    sd = rng.uniform(0.5, 25.0, size=n)

    out = pred.predict_batch(
        q_lo_l12=qlo, q_50_l12=q50, q_hi_l12=qhi, sigma_l12=sig,
        n_valid=nv, n_eff=ne, sd_raw_eb=sd, X_v2=X,
    )
    assert int(np.sum(out["crossed"])) == 0


def test_f14_piqb_v1_roundtrip_and_parity() -> None:
    """Train a 14-dim CatBoost MultiQuantile, export PIQB v1 (F=14), verify 5-gate & <=1e-6 parity."""
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(400, 14)).astype(np.float32)
    X[rng.random(size=(400, 14)) < 0.35] = np.nan
    X[:, 13] = rng.integers(0, 64, size=400).astype(np.float32)
    y = -0.3 * np.nan_to_num(X[:, 0]) + 0.5 * np.nan_to_num(X[:, 11]) + rng.normal(0.0, 2.0, size=400)

    mdl = CatBoostMqModel(CatBoostMqConfig(depth=4, iterations=12, seed=42, thread_count=2))
    mdl.fit(X, y, feature_names=FEATURE_KEYS_V2)

    fm_v2 = build_default_feature_meta_v2()
    assert len(fm_v2) == 14
    assert all((fm.flags & 1) == 1 for fm in fm_v2[7:])  # slots 7..13 optional

    bundle = mdl.to_piqb_bundle(_dummy_cal().calibration, feature_meta=fm_v2, leaf_dtype=LEAF_DTYPE_FP32)
    raw = serialize_piqb_v1(bundle)
    assert len(raw) % 8 == 0
    parsed = deserialize_piqb_v1(raw)
    assert parsed.num_features == 14

    parity = mdl.verify_piqb_parity(X[:100], parsed, tol=1e-6)
    assert parity["within_tol"], f"F=14 PIQB parity failed: {parity}"

    # Verify full 5-gate Fail-Closed manifest validation
    canary_in = tuple(0.0 if i == 13 else (14.0 if i == 11 else 0.5) for i in range(14))
    canary_out = eval_oblivious_tree_f32(parsed, canary_in)
    entries = tuple(
        FeatureSchemaEntry(
            slot=i,
            key=FEATURE_KEYS_V2[i],
            source="v2_optional" if i >= 7 else "core7",
            signal_kind="flag" if i in (6, 13) else "numeric",
            required=(i < 7 and i != 5),
            nan_treatment="AsFalse",
            missing_encoding="zero_bitmask" if i == 13 else ("zero_one" if i == 6 else "nan"),
            family="v2_ext" if i >= 7 else "core7",
            fallback_value=0.0 if i == 13 else (1.0 if i == 6 else None),
        )
        for i in range(14)
    )
    manifest = BundleManifest(
        bundle_schema_version="1.1.0",
        model_id="hybrid_mq_v2_test",
        model_version="2.0.0",
        engine_id="hybrid_edge_ai_v2",
        base_engine_id="statistical_adaptive_v2_enhanced",
        min_host_domain_semver="4.1.0",
        max_host_domain_major=4,
        tree_spec={
            "family": "catboost_oblivious",
            "quantiles": [0.10, 0.50, 0.90],
            "num_trees": int(parsed.num_trees),
            "depth": int(parsed.depth),
            "threshold_dtype": "float32",
            "leaf_dtype": "float32",
            "split_operator": "gt_f32",
            "bit_order": "lsb_depth_0",
            "has_leaf_weights": True,
        },
        feature_schema=entries,
        calibration_summary={"method": "mondrian_cqr_r", "num_buckets": 3},
        artifacts={
            "weights_file": "weights.piqb",
            "weights_size_bytes": len(raw),
            "weights_sha256": compute_sha256_hex(raw),
        },
        canary_self_test=CanarySelfTest(
            input_f32=canary_in,
            expected_raw_q=tuple(float(v) for v in canary_out),
            tolerance=1e-12,
        ),
        provenance={"clean_room_verified": True},
    )
    verified = verify_bundle_fail_closed(manifest, raw)
    assert verified.num_features == 14
    assert len(DEFAULT_FEATURE_META_V2) == 14
