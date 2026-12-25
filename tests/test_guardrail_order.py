# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Strict unit tests for 6-step guardrail order, zero crossing, fallbacks, and Cube-Fold TreeSHAP."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from periodiq_ml.contracts.piqb_v1 import (
    LEAF_DTYPE_FP32,
    NAN_MODE_AS_FALSE,
    NAN_MODE_AS_TRUE,
    TREE_TYPE_CATBOOST_OBLIVIOUS,
    CalibrationBucket,
    CalibrationCQR,
    FeatureMeta,
    PiqbBundle,
)
from periodiq_ml.models.catboost_mq import (
    CatBoostMqConfig,
    CatBoostMqModel,
    normalize_leaf_weights_u16,
)
from periodiq_ml.models.cqr_mondrian import (
    CalibrationFitConfig,
    MondrianCqrCalibrator,
    dunn_user_equal_quantile,
)
from periodiq_ml.models.fusion_guardrail import (
    DegradationLevel,
    FusionConfig,
    HybridGuardrailPipeline,
    stage1_from_values,
    stage2_forward_and_ood,
    stage3_pre_cqr_clip,
    stage4_sort_pre_cqr,
    stage5_apply_cqr_and_sort,
    stage6_fuse_and_finalize,
)
from periodiq_ml.models.treeshap_cube import (
    cube_fold_treeshap,
    dual_channel_shap_decomposition,
    lundberg_alg2_path_treeshap,
)


def _make_dummy_calibrator(q_lo: float = 0.25, q_hi: float = 0.30, c_scale: float = 1.15) -> MondrianCqrCalibrator:
    cal = CalibrationCQR(
        buckets=(
            CalibrationBucket(2.0, c_scale, q_lo, q_hi),
            CalibrationBucket(4.5, c_scale, q_lo, q_hi),
            CalibrationBucket(8.0, c_scale, q_lo, q_hi),
        ),
        lambda_var=0.20,
        sigma_floor_ratio=0.55,
        clamp_sigma_mult=1.5,
    )
    return MondrianCqrCalibrator(cal, CalibrationFitConfig())


def test_structural_stage_order_enforcement() -> None:
    """Calling steps out of order must raise TypeError (impossible to clip after CQR-r)."""
    s1 = stage1_from_values(
        q_lo_stat=25.0, q_50_stat=28.0, q_hi_stat=31.0, sigma_post=2.5, n_eff=8.0, sd_raw_eb=2.8
    )
    s2 = stage2_forward_and_ood(s1, (-1.0, 0.2, 1.5))
    s3 = stage3_pre_cqr_clip(s2)
    s4 = stage4_sort_pre_cqr(s3)
    cal = _make_dummy_calibrator()
    s5 = stage5_apply_cqr_and_sort(s4, cal)
    s6 = stage6_fuse_and_finalize(s5)

    assert s6.stage_order == (1, 2, 3, 4, 5, 6)
    with pytest.raises(TypeError):
        stage5_apply_cqr_and_sort(s3, cal)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        stage5_apply_cqr_and_sort(s2, cal)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        stage3_pre_cqr_clip(s5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        stage4_sort_pre_cqr(s2)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        stage6_fuse_and_finalize(s4)  # type: ignore[arg-type]


def test_pre_cqr_clipping_strictly_precedes_cqr_expansion() -> None:
    """Pre-CQR clipping bounds residual delta BEFORE CQR-r widens the interval."""
    cfg = FusionConfig(residual_mode="relative_to_each_quantile")
    cal = _make_dummy_calibrator(q_lo=0.50, q_hi=0.50, c_scale=1.0)
    s1 = stage1_from_values(
        q_lo_stat=26.0, q_50_stat=28.0, q_hi_stat=30.0, sigma_post=2.0, n_eff=10.0, sd_raw_eb=2.5, config=cfg
    )
    # Raw residual delta = (-5.0, +4.5, +6.0) exceeds ±1.5*2.0 = ±3.0 clip limit
    # (but below OOD limit min(4*2.0, 25.0) = 8.0)
    s2 = stage2_forward_and_ood(s1, (-5.0, 4.5, 6.0), cfg)
    assert not s2.ood_triggered
    s3 = stage3_pre_cqr_clip(s2, cfg)
    assert s3.clip_applied
    assert s3.clipped_delta == pytest.approx((-3.0, 3.0, 3.0))
    assert s3.q_pre_unsorted == pytest.approx((23.0, 31.0, 33.0))
    s4 = stage4_sort_pre_cqr(s3)
    s5 = stage5_apply_cqr_and_sort(s4, cal, cfg)
    # Pre-CQR width is 33 - 23 = 10; CQR expands strictly AFTER clipping by ±0.50*10 = ±5.0 -> (18, 31, 38)
    assert s5.q_cal_sorted[0] == pytest.approx(18.0)
    assert s5.q_cal_sorted[2] == pytest.approx(38.0)
    # Confirm CQR expansion was NOT clipped back down to ±3.0 around q_stat!
    assert (s5.q_cal_sorted[2] - s1.q_hi_stat) > 3.0
    assert (s1.q_lo_stat - s5.q_cal_sorted[0]) > 3.0


def test_no_double_counting_relative_to_q50() -> None:
    """Verify default `relative_to_q50` mode maps unclipped g=1 to exact `q50_stat + raw_q` (zero OOD flood)."""
    cfg = FusionConfig(residual_mode="relative_to_q50")
    s1 = stage1_from_values(
        q_lo_stat=24.0, q_50_stat=28.0, q_hi_stat=33.0, sigma_post=2.5, n_eff=10.0, sd_raw_eb=2.8, config=cfg
    )
    # Residual model trained on y - q50_stat predicts (-4.5, +0.2, +5.4) — close to base (-4.0, 0.0, +5.0)
    raw_q = (-4.5, 0.2, 5.4)
    s2 = stage2_forward_and_ood(s1, raw_q, cfg)
    assert not s2.ood_triggered
    assert s2.raw_delta == pytest.approx((-0.5, 0.2, 0.4))
    s3 = stage3_pre_cqr_clip(s2, cfg)
    assert not s3.clip_applied
    # Exact target identity: q_pre == q50_stat + raw_q (NO double-counting!)
    assert s3.q_pre_unsorted == pytest.approx((23.5, 28.2, 33.4))
    # At g=0 coldstart -> pure base quantiles untouched
    s1_cs = stage1_from_values(
        q_lo_stat=24.0, q_50_stat=28.0, q_hi_stat=33.0, sigma_post=2.5, n_eff=1.0, sd_raw_eb=2.8, config=cfg
    )
    s2_cs = stage2_forward_and_ood(s1_cs, raw_q, cfg)
    s3_cs = stage3_pre_cqr_clip(s2_cs, cfg)
    assert s3_cs.q_pre_unsorted == pytest.approx((24.0, 28.0, 33.0))


def test_coldstart_cqr_preserves_zero_ml_gate() -> None:
    """Cold-start CQR-r narrows over-wide base interval while preserving g==0, w_ml==0, pred==q50_stat."""
    cal = _make_dummy_calibrator(q_lo=0.0, q_hi=0.0, c_scale=1.0)
    rng = np.random.default_rng(11)
    m = 80
    subjs = np.arange(m)
    q_lo_s = np.full(m, 22.0)
    q_hi_s = np.full(m, 36.0)
    y = 29.0 + rng.normal(0.0, 3.0, size=m)
    cal.fit_coldstart(y, q_lo_s, q_hi_s, subjs)
    assert cal.has_coldstart_cqr
    assert cal.q_lo_cold < 0.0 and cal.q_hi_cold < 0.0  # Shrinks over-wide 14d base interval

    pipe = HybridGuardrailPipeline(calibrator=cal, config=FusionConfig())
    s1 = stage1_from_values(
        q_lo_stat=22.0, q_50_stat=29.0, q_hi_stat=36.0, sigma_post=5.0, n_eff=1.2, sd_raw_eb=float("nan")
    )
    out = pipe.run_single(s1, (99.0, 99.0, 99.0))
    assert out.degradation_level == DegradationLevel.LEVEL_0B_COLDSTART
    assert out.g_gate == 0.0
    assert out.w_ml == 0.0
    assert out.pred_continuous == pytest.approx(29.0)
    assert out.cqr_bucket == -2
    assert (out.upper_continuous - out.lower_continuous) < 14.0
    assert out.lower_continuous <= out.pred_continuous <= out.upper_continuous


def test_zero_quantile_crossing_10000_adversarial_inputs() -> None:
    """0.0% quantile crossing across 10,000 adversarial random inverted & extreme inputs."""
    rng = np.random.default_rng(2026)
    cal = _make_dummy_calibrator(q_lo=-0.35, q_hi=-0.40, c_scale=1.2)
    pipe = HybridGuardrailPipeline(calibrator=cal, config=FusionConfig())

    crossings = 0
    for _ in range(10_000):
        q50 = float(rng.uniform(10.0, 80.0))
        qlo = q50 + float(rng.uniform(-15.0, 15.0))
        qhi = q50 + float(rng.uniform(-15.0, 15.0))
        sigma = float(rng.uniform(1.5, 18.0))
        n_eff = float(rng.uniform(0.0, 16.0))
        sd = float(rng.uniform(0.5, 25.0))
        raw_d = rng.normal(0.0, 12.0, size=3)
        if rng.random() < 0.02:
            raw_d[int(rng.integers(0, 3))] = np.nan
        s1 = stage1_from_values(
            q_lo_stat=qlo, q_50_stat=q50, q_hi_stat=qhi, sigma_post=sigma, n_eff=n_eff, sd_raw_eb=sd
        )
        out = pipe.run_single(s1, raw_d)
        if not (out.lower_continuous <= out.pred_continuous <= out.upper_continuous):
            crossings += 1
        if not (out.lower_cycle_len_int <= out.pred_cycle_len_int <= out.upper_cycle_len_int):
            crossings += 1
    assert crossings == 0


def test_four_state_degradation_transitions() -> None:
    """Verify Level 0, Level 0-B coldstart, Level 1 OOD/bundle, and Level 2 physiological fallbacks."""
    cal = _make_dummy_calibrator()
    pipe = HybridGuardrailPipeline(calibrator=cal, config=FusionConfig())

    # Level 0: normal hybrid execution
    s1_ok = stage1_from_values(
        q_lo_stat=25.0, q_50_stat=28.0, q_hi_stat=31.0, sigma_post=2.5, n_eff=8.0, sd_raw_eb=2.5
    )
    o0 = pipe.run_single(s1_ok, (-0.8, -0.1, 0.9))
    assert o0.degradation_level == DegradationLevel.LEVEL_0_HYBRID
    assert 0.0 < o0.w_ml <= 0.768  # Variance floor mathematically caps steady-state w_ML <= 76.8%

    # Level 0-B: coldstart bypass when n_eff <= 2.0 (g == 0.0)
    s1_cs = stage1_from_values(
        q_lo_stat=23.0, q_50_stat=29.0, q_hi_stat=35.0, sigma_post=4.0, n_eff=1.8, sd_raw_eb=3.0
    )
    o0b = pipe.run_single(s1_cs, (10.0, 10.0, 10.0))
    assert o0b.degradation_level == DegradationLevel.LEVEL_0B_COLDSTART
    assert o0b.g_gate == 0.0
    assert o0b.w_ml == 0.0

    # Level 1: extreme OOD residual (> min(4*sigma_post, 25))
    o1_ood = pipe.run_single(s1_ok, (0.0, 12.0, 0.0))  # limit = min(4*2.5, 25) = 10.0
    assert o1_ood.degradation_level == DegradationLevel.LEVEL_1_ADAPTIVE_FALLBACK
    assert o1_ood.w_ml == 0.0
    assert o1_ood.fallback_reason is not None and "ood_residual" in o1_ood.fallback_reason

    # Level 1: NaN residual or corrupted bundle
    o1_nan = pipe.run_single(s1_ok, (0.0, float("nan"), 0.0))
    assert o1_nan.degradation_level == DegradationLevel.LEVEL_1_ADAPTIVE_FALLBACK
    o1_sha = pipe.run_single(s1_ok, (0.0, 0.0, 0.0), bundle_error="sha256_mismatch")
    assert o1_sha.degradation_level == DegradationLevel.LEVEL_1_ADAPTIVE_FALLBACK
    assert o1_sha.fallback_reason == "sha256_mismatch"

    # Level 2: physiological invariant violation (predictedDate <= referenceDate)
    pstart = date(2026, 1, 1)
    ref_late = pstart + timedelta(days=30)
    s1_late = stage1_from_values(
        q_lo_stat=25.0,
        q_50_stat=28.0,
        q_hi_stat=31.0,
        sigma_post=2.5,
        n_eff=8.0,
        sd_raw_eb=2.5,
        period_start_date=pstart,
        reference_date=ref_late,
    )
    o2 = pipe.run_single(s1_late, (0.0, 0.0, 0.0), stat_v1_fallback=lambda: (27.0, 32.0, 37.0))
    assert o2.degradation_level == DegradationLevel.LEVEL_2_STAT_V1_EMERGENCY
    assert o2.predicted_date is not None and o2.predicted_date > ref_late


def test_dunn_user_equal_and_small_bucket_calibrator() -> None:
    """Verify Dunn user-equal weighting counteracts unbalanced cycle counts per subject."""
    # Subject 0 has 100 easy cycles (score=-1.0), Subjects 1..9 each have 1 hard cycle (score=+2.0)
    scores = np.array([-1.0] * 100 + [2.0] * 9)
    subjs = [0] * 100 + list(range(1, 10))
    q_dunn = dunn_user_equal_quantile(scores, subjs, alpha=0.10)
    assert q_dunn == pytest.approx(2.0)  # Naive pooled would return -1.0!

    # Fit full MondrianCqrCalibrator including a small bucket (<= 35 users)
    rng = np.random.default_rng(7)
    n = 600
    subjs_fit = rng.integers(0, 120, size=n)
    sd = np.where(subjs_fit < 80, rng.uniform(1.0, 3.1, n), np.where(subjs_fit < 105, rng.uniform(3.2, 5.9, n), rng.uniform(6.0, 12.0, n)))
    q50 = rng.normal(28.0, 2.0, n)
    w = 2.0 * sd
    qlo = q50 - 0.5 * w
    qhi = q50 + 0.5 * w
    y = q50 + rng.normal(0.0, sd * 0.85, n)
    cal = MondrianCqrCalibrator.fit(y, qlo, q50, qhi, sd, subjs_fit, CalibrationFitConfig(alpha_lo=0.12, alpha_hi=0.08))
    assert len(cal.calibration.buckets) == 3
    assert cal.bucket_stats[2]["n_users"] <= 35
    assert "small_bucket_subsample_shrink" in cal.bucket_stats[2]["method"]
    # Strictly increasing bucket centers & smooth interpolation
    c = [b.center for b in cal.calibration.buckets]
    assert c[0] < c[1] < c[2]

    # Non-shrinking guard for sparse irregular bucket (M_b < 15 users): never < 0.0
    subjs_sp = np.arange(100)
    sd_sp = np.where(subjs_sp < 95, rng.uniform(1.0, 3.0, 100), rng.uniform(6.5, 12.0, 100))
    q50_sp = np.full(100, 28.0)
    qlo_sp = np.full(100, 15.0)  # Deliberately way too wide so raw score is strongly negative
    qhi_sp = np.full(100, 45.0)
    y_sp = np.full(100, 28.0)
    cal_sp = MondrianCqrCalibrator.fit(y_sp, qlo_sp, q50_sp, qhi_sp, sd_sp, subjs_sp, CalibrationFitConfig(non_shrinking_min_users=15))
    assert cal_sp.bucket_stats[2]["n_users"] < 15
    assert cal_sp.calibration.buckets[2].q_lo >= 0.0
    assert cal_sp.calibration.buckets[2].q_hi >= 0.0
    assert cal_sp.bucket_stats[2]["non_shrinking_clamped"] is True


def test_cube_fold_treeshap_parity_and_dual_channel_closure() -> None:
    """Verify Cube-Fold exact TreeSHAP matches Lundberg Alg-2 <= 1e-12 incl. repeated features & empty leaves."""
    rng = np.random.default_rng(123)
    T, D, K, F = 8, 4, 3, 7
    leaves_per_tree = 1 << D
    split_features = np.zeros((T, D), dtype=np.uint8)
    for t in range(T):
        # Force repeated features inside trees to stress-test cube folding!
        feats = rng.integers(0, F, size=D)
        if t % 2 == 0:
            feats[2] = feats[0]
        split_features[t] = feats.astype(np.uint8)
    split_thresholds = rng.normal(0.0, 1.0, size=(T, D)).astype(np.float32)
    leaf_values = rng.normal(0.0, 1.5, size=(T, leaves_per_tree, K)).astype(np.float32)
    raw_weights = rng.uniform(5.0, 100.0, size=(T, leaves_per_tree))
    # Force empty cold leaves (leaf_weight == 0); note Cube-Fold also handles empty active leaves safely
    raw_weights[:, 0] = 0.0
    w_u16 = normalize_leaf_weights_u16(raw_weights)
    assert int(w_u16[0, 0]) == 0

    fm = tuple(
        FeatureMeta(i, NAN_MODE_AS_TRUE if i == 5 else NAN_MODE_AS_FALSE, 0, 0, -20.0, 60.0, float("nan"))
        for i in range(F)
    )
    cal = _make_dummy_calibrator().calibration
    bundle = PiqbBundle(
        num_trees=T,
        depth=D,
        num_heads=K,
        num_features=F,
        tree_type=TREE_TYPE_CATBOOST_OBLIVIOUS,
        leaf_dtype=LEAF_DTYPE_FP32,
        scale=1.0,
        biases=np.array([-2.0, 0.0, 2.0], dtype=np.float64),
        base_expectation=np.zeros(K, dtype=np.float64),
        feature_meta=fm,
        calibration=cal,
        split_thresholds=split_thresholds,
        leaf_values=leaf_values,
        split_features=split_features,
        leaf_weights=w_u16,
    )

    # Test multiple samples including NaN routing (skip Alg-2 check only if active leaf itself has w=0)
    alg2_checked = 0
    for s_idx in range(10):
        x = rng.normal(0.0, 1.2, size=F).astype(np.float32)
        if s_idx == 0:
            x[5] = np.nan
        cf = cube_fold_treeshap(bundle, x)
        assert np.all(np.isfinite(cf.phi))
        assert cf.additivity_error <= 1e-12

        # Verify active leaves have positive weight before comparing to Alg-2 DP (which skips w=0 branches)
        all_active_pos = True
        for t in range(T):
            lidx = 0
            for d in range(D):
                f = int(split_features[t, d])
                xv = float(x[f])
                thr = float(split_thresholds[t, d])
                cond = (not (xv <= thr)) if f == 5 else (xv > thr)
                if cond:
                    lidx |= 1 << d
            if int(w_u16[t, lidx]) == 0:
                all_active_pos = False
                break
        if all_active_pos:
            ld = lundberg_alg2_path_treeshap(bundle, x)
            parity_err = float(np.max(np.abs(cf.phi - ld)))
            assert parity_err <= 1e-12, f"Cube-Fold vs Lundberg Alg-2 error {parity_err:.3e} > 1e-12"
            alg2_checked += 1

        dc = dual_channel_shap_decomposition(
            cf,
            g_gate=0.85,
            w_ml=0.42,
            rho_clamp_50=0.90,
            w_stat=6.5,
            c_scale=1.1,
            q_lo_cqr_factor=0.12,
            q_hi_cqr_factor=0.15,
            w_pre_width=7.2,
        )
        assert dc.point_closure_err <= 1e-12
        assert dc.width_closure_err <= 1e-12
    assert alg2_checked >= 5

    # Explicit stress test: force repeated-feature active leaf weight == 0 -> Cube-Fold remains exact & finite
    w_zero_active = w_u16.copy()
    x0 = np.zeros(F, dtype=np.float32)
    for t in range(T):
        w_zero_active[t, :] = np.maximum(w_zero_active[t, :], 1)
    w_zero_active[0, 0] = 0
    cf_empty = cube_fold_treeshap(bundle, x0, weights_override=w_zero_active)
    assert np.all(np.isfinite(cf_empty.phi))
    assert cf_empty.additivity_error <= 1e-12


def test_catboost_piqb_extraction_parity() -> None:
    """Verify CatBoost MultiQuantile extraction matches native predict() with 0 leaf flips."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(300, 7)).astype(np.float32)
    X[:25, 5] = np.nan
    y = -0.35 * X[:, 0] + rng.normal(0.0, 1.5 + 0.5 * np.abs(X[:, 1]), size=300)
    mdl = CatBoostMqModel(CatBoostMqConfig(depth=4, iterations=12, seed=42, thread_count=2))
    mdl.fit(X, y)
    cal = _make_dummy_calibrator().calibration
    bundle = mdl.to_piqb_bundle(cal, leaf_dtype=LEAF_DTYPE_FP32, include_leaf_weights=True)
    parity = mdl.verify_piqb_parity(X[:100], bundle, tol=1e-5)
    assert parity["within_tol"], f"CatBoost PIQB parity failed: {parity}"
    cf = cube_fold_treeshap(bundle, X[0])
    assert cf.additivity_error <= 1e-12
