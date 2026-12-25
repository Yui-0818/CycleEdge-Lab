# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Unit tests for Phase 2 independent evaluation, ST-01..ST-06, and promotion gates."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from periodiq_ml.adaptive_v2.special_math import norm_cdf
from periodiq_ml.data.synthetic_sim import SimulatorConfig, generate_synthetic_corpus
from periodiq_ml.evaluation.metrics import (
    discrete_crps_from_cdf,
    discrete_crps_from_quantiles,
    evaluate_coverage_gate,
    non_randomized_pit_10bin,
    paired_cluster_bootstrap_delta,
    pinball_loss,
    quantile_crossing_rate,
    skiptrack_brier_score,
    stratified_point_summary,
    subject_equal_weights,
    weighted_interval_score,
    wilson_ci_95,
)
from periodiq_ml.evaluation.promotion_gate import (
    evaluate_promotion_gates,
    render_promotion_audit_md,
)
from periodiq_ml.evaluation.quarantine_blind import (
    parse_marquette_clean_csv,
    run_quarantine_blind_eval,
)
from periodiq_ml.evaluation.rolling_origin import (
    AdaptiveV2Adapter,
    HybridResidualAdapter,
    MondrianCQRTable,
    StatV1Adapter,
    evaluate_rolling_origin_paired,
)
from periodiq_ml.evaluation.stress_tests import (
    run_all_stress_tests,
    run_synthetic_domain_shift_ood_suite,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_subject_equal_weights_balances_retention() -> None:
    # u1 has 8 cycles, u2 has 2 cycles -> each subject gets total weight 0.5
    sids = ["u1"] * 8 + ["u2"] * 2
    w = subject_equal_weights(sids)
    assert math.isclose(float(w.sum()), 1.0, abs_tol=1e-12)
    assert math.isclose(float(w[:8].sum()), 0.5, abs_tol=1e-12)
    assert math.isclose(float(w[8:].sum()), 0.5, abs_tol=1e-12)


def test_paired_cluster_bootstrap_deterministic_and_detects_gain() -> None:
    rng = np.random.default_rng(7)
    sids = [f"s{i}" for i in range(60) for _ in range(5)]
    ref = rng.uniform(2.0, 4.0, size=300)
    new = ref - 0.35 + rng.normal(0.0, 0.25, size=300)

    c1 = paired_cluster_bootstrap_delta(sids, new, ref, n_boot=500, seed=123)
    c2 = paired_cluster_bootstrap_delta(sids, new, ref, n_boot=500, seed=123)
    assert c1 == c2
    assert c1.n_subjects == 60
    assert c1.n_cycles == 300
    assert c1.ci95_high < 0.0
    assert c1.ci95_low < c1.estimate < c1.ci95_high


def test_discrete_crps_proper_scoring_rule() -> None:
    # True distribution: N(28, 2.5^2) rounded to integers
    rng = np.random.default_rng(42)
    n = 1000
    y = np.clip(np.rint(rng.normal(28.0, 2.5, size=n)), 7.0, 90.0)
    grid = np.arange(7, 91, dtype=np.float64)

    cdf_true = np.array([norm_cdf((k + 0.5 - 28.0) / 2.5) for k in grid])[None, :].repeat(n, axis=0)
    cdf_shifted = np.array([norm_cdf((k + 0.5 - 32.0) / 2.5) for k in grid])[None, :].repeat(n, axis=0)
    cdf_wide = np.array([norm_cdf((k + 0.5 - 28.0) / 6.0) for k in grid])[None, :].repeat(n, axis=0)

    s_true = float(np.mean(discrete_crps_from_cdf(cdf_true, y)))
    s_shift = float(np.mean(discrete_crps_from_cdf(cdf_shifted, y)))
    s_wide = float(np.mean(discrete_crps_from_cdf(cdf_wide, y)))
    assert s_true < s_shift
    assert s_true < s_wide

    # Quantile-based discrete CRPS sanity
    Q = np.tile([24.8, 28.0, 31.2], (n, 1))
    s_q = float(np.mean(discrete_crps_from_quantiles((0.10, 0.50, 0.90), Q, y)))
    assert 0.5 < s_q < s_shift


def test_pinball_wis_crossing_brier_and_wilson() -> None:
    y = np.array([28.0, 30.0, 25.0])
    q = np.array([29.0, 28.0, 25.0])
    pb_10 = pinball_loss(y, q, 0.10)
    assert np.allclose(pb_10, [0.9, 0.2, 0.0], atol=1e-12)

    wis = weighted_interval_score(y, np.array([28.0, 28.0, 26.0]), [(0.2, np.array([26.0, 26.0, 24.0]), np.array([30.0, 30.0, 28.0]))])
    assert np.allclose(wis["total"], wis["median_term"] + wis["sharpness"] + wis["under"] + wis["over"], atol=1e-12)

    Q_cross = np.array([[26.0, 28.0, 30.0], [29.0, 28.0, 31.0]])
    assert math.isclose(quantile_crossing_rate(Q_cross), 0.5)

    assert math.isclose(skiptrack_brier_score(np.array([0.0, 1.0]), np.array([0.0, 1.0])), 0.0)
    w_lo, w_hi = wilson_ci_95(80.0, 100.0)
    assert 0.70 < w_lo < 0.80 < w_hi < 0.88


def test_czado_non_randomized_pit_uniform_under_discrete_truth() -> None:
    rng = np.random.default_rng(2026)
    n = 15000
    mu, sigma = 28.0, 2.4
    y = np.clip(np.rint(rng.normal(mu, sigma, size=n)), 7.0, 90.0)
    f_prev = np.array([norm_cdf((yi - 0.5 - mu) / sigma) for yi in y])
    f_curr = np.array([norm_cdf((yi + 0.5 - mu) / sigma) for yi in y])

    pit = non_randomized_pit_10bin(f_prev, f_curr)
    assert pit.max_bin_deviation < 0.025
    assert pit.total_l1 < 0.08
    assert math.isclose(sum(pit.bin_densities), 1.0, abs_tol=1e-12)


def test_dual_track_coverage_gate_small_vs_large() -> None:
    # Small sample (M=115, matching Utah test_real): coverage 0.755 inside [0.74, 0.86] with CI hitting [0.77, 0.83]
    rng = np.random.default_rng(9)
    sids_small = [f"u{i}" for i in range(115) for _ in range(4)]
    hits_small = np.zeros(len(sids_small), dtype=np.float64)
    hits_small[: int(0.755 * len(sids_small))] = 1.0
    rng.shuffle(hits_small)
    y_s = np.where(hits_small > 0.5, 28.0, 35.0)
    lo_s = np.full_like(y_s, 26.0)
    hi_s = np.full_like(y_s, 30.0)

    res_small = evaluate_coverage_gate("small_utah", sids_small, y_s, lo_s, hi_s, n_boot=500, seed=1)
    assert res_small.track == "small_sample"
    assert res_small.n_subjects == 115
    assert res_small.passed is True

    # Large sample (M=350): coverage 0.755 MUST FAIL strict [0.77, 0.83]
    sids_lg = [f"u{i}" for i in range(350) for _ in range(4)]
    hits_lg = np.zeros(len(sids_lg), dtype=np.float64)
    hits_lg[: int(0.755 * len(sids_lg))] = 1.0
    rng.shuffle(hits_lg)
    y_l = np.where(hits_lg > 0.5, 28.0, 35.0)
    res_lg = evaluate_coverage_gate("large_sim", sids_lg, y_l, np.full_like(y_l, 26.0), np.full_like(y_l, 30.0), n_boot=300, seed=1)
    assert res_lg.track == "large_sample"
    assert res_lg.passed is False


def test_rolling_origin_and_pre_cqr_clipping_and_promotion_report() -> None:
    corpus = generate_synthetic_corpus(SimulatorConfig(n_subjects=45, max_daily_subjects=0, seed=11))
    df = corpus.cycles_df.copy()

    # Include an extreme residual predictor to verify pre-CQR clipping prevents explosion & keeps 0% crossing
    def _wild_residual(_x: np.ndarray, _f: dict[str, float]) -> tuple[float, float, float]:
        return (12.0, -5.0, -14.0)  # Intentionally crossed + huge!

    models = {
        "stat_v1": StatV1Adapter(),
        "adaptive_v2": AdaptiveV2Adapter(asymmetric_80=True),
        "hybrid_wild_clipped": HybridResidualAdapter(
            "hybrid_wild_clipped",
            _wild_residual,
            cqr_table=MondrianCQRTable(centers=(2.5, 4.5, 8.0), d_lo=(0.02, 0.02, 0.02), d_hi=(0.03, 0.03, 0.03)),
        ),
    }

    ro = evaluate_rolling_origin_paired(df, models, overdue_offsets=(3, 5, 7))
    assert not ro.empty
    assert {"day1", "overdue_+3d", "overdue_+5d", "overdue_+7d"}.issubset(set(ro["probe_kind"].unique()))
    hw = ro[(ro["model_name"] == "hybrid_wild_clipped") & (ro["probe_kind"] == "day1")]
    assert (hw["final_crossed"] == False).all()  # noqa: E712
    assert (hw.loc[hw["ml_gate_g"] == 0.0, "clip_applied"] == False).all()  # noqa: E712

    strat = stratified_point_summary(hw)
    assert "by_regularity" in strat and "by_depth" in strat

    # Verify honest UNVERIFIED quarantine handling
    q_res = run_quarantine_blind_eval(REPO_ROOT / "data" / "nonexistent_quarantine_test", models, n_boot=100)
    assert len(q_res) == 2
    assert all(q.status == "unverified" and q.gate_passed is None for q in q_res)
    assert "Cloudflare" in q_res[0].reason

    # Verify promotion gate never fakes PASS for G-C5 / Dart parity
    report = evaluate_promotion_gates(
        ro,
        gates_yaml_path=REPO_ROOT / "configs" / "promotion_gates.yaml",
        eval_split="synthetic_unit_test",
        quarantine_results=q_res,
        n_boot=200,
        seed=11,
    )
    champ_gates = {g.gate_id: g for g in report.gates_by_candidate[report.champion_candidate]}
    assert champ_gates["G-C5"].status == "UNVERIFIED"
    assert champ_gates["G-A3"].status == "UNVERIFIED"
    assert champ_gates["G-E3"].status == "UNVERIFIED"

    md = render_promotion_audit_md(report)
    assert "Head-to-Head Comparison" in md
    assert "UNVERIFIED" in md


def test_marquette_adapter_strips_forbidden_columns(tmp_path: Path) -> None:
    csv_p = tmp_path / "FedCycleData071012.csv"
    pd.DataFrame({
        "ClientID": ["c1", "c1", "c2", "c2"],
        "CycleNumber": [1, 2, 1, 2],
        "LengthofCycle": [28, 29, 31, 30],
        "Age": [27, 27, 34, 34],
        "MeanCycleLength": [28.5, 28.5, 30.5, 30.5],
        "Height": [65, 65, 63, 63],
        "BMI": [22.1, 22.1, 25.0, 25.0],
    }).to_csv(csv_p, index=False)

    clean = parse_marquette_clean_csv(csv_p)
    assert len(clean) == 4
    for col in ("MeanCycleLength", "Height", "BMI"):
        assert col not in clean.columns
    assert set(clean["provenance_tier"].unique()) == {"quarantine_blind_eval_only"}


def test_stress_tests_fast_and_aux_ood_labeling() -> None:
    cand = AdaptiveV2Adapter(asymmetric_80=True)
    results = run_all_stress_tests(cand, scale="fast", n_boot=200, seed=20261225)
    assert [r.test_id for r in results] == ["ST-01", "ST-02", "ST-03", "ST-04", "ST-05", "ST-06"]
    for r in results:
        assert r.status in ("PASS", "FAIL"), f"{r.test_id} invalid status {r.status}"
    # Deterministic hard invariants MUST pass even in fast unit mode
    by_id = {r.test_id: r for r in results}
    assert by_id["ST-01"].checks["ml_gate_g_exact_zero_n012"] is True
    assert by_id["ST-02"].checks["zero_nan_inf"] is True
    assert by_id["ST-02"].checks["forbidden_field_invariance_zero_diff"] is True
    assert by_id["ST-03"].checks["gv2_03_zero_resets"] is True
    assert by_id["ST-04"].checks["cusum_false_reset_p1_lt_0_30_zero"] is True
    assert by_id["ST-04"].checks["extreme_overdue_t180_finite_monotone"] is True
    assert by_id["ST-05"].checks["annotated_anomaly_exact_zero_drift"] is True
    assert by_id["ST-05"].checks["single_pulse_cusum_false_reset_zero"] is True
    assert by_id["ST-06"].status == "PASS"

    ood = run_synthetic_domain_shift_ood_suite(
        {"stat_v1": StatV1Adapter(), "adaptive_v2": cand},
        n_subjects_per_scenario=25,
        n_boot=100,
        seed=99,
    )
    assert ood["suite_label"] == "auxiliary_synthetic_ood"
    assert set(ood["scenarios"].keys()) == {
        "high_pcos_25pct",
        "mean_shift_plus2d",
        "high_missing_log_20pct",
        "young_perimenopause_skew",
    }


def test_hybrid_adapter_zero_double_counting_and_coldstart_cqr() -> None:
    from periodiq_ml.adaptive_v2.engine import AdaptiveEngine

    eng = AdaptiveEngine()
    hist = [28.0, 29.0, 28.0, 27.0, 29.0, 28.0, 28.0, 29.0, 28.0, 28.0]
    st_mature = eng.replay_cycles(hist, age=30.0)
    snap = eng.predict_as_of_day(st_mature)
    assert snap.ml_gate_g > 0.5

    # Suppose model predicts conditional quantiles of r = (y - q50_stat) = (-4.5, +0.2, +5.5)
    raw_q = (-4.5, 0.2, 5.5)
    adapter = HybridResidualAdapter(
        "test_from_median",
        lambda _x, _f: raw_q,
        cqr_table=MondrianCQRTable(
            centers=(2.5, 4.5, 8.0),
            d_lo=(-0.05, 0.0, 0.0),
            d_hi=(0.02, 0.0, 0.0),
            c_scales=(0.90, 1.0, 1.0),
            cold_q_lo=-0.10,
            cold_q_hi=-0.08,
        ),
        asymmetric_80=True,
        residual_mode="from_median",
    )
    pred_m = adapter.predict_probe(
        past_legal_cycles=hist,
        past_cycles_with_flags=[(y, False) for y in hist],
        last_period_start=dt.date(2025, 1, 1),
        age_years=30.0,
        current_cycle_day=1,
        adaptive_state=st_mature,
    )
    # Without double-counting, q_hi_raw must be near q50_stat + g*5.5 (NOT q92_stat + g*5.5!)
    expected_q_hi_unclipped = snap.q92 + snap.ml_gate_g * (5.5 - (snap.q92 - snap.q50))
    assert abs(pred_m.q_hi_raw - expected_q_hi_unclipped) < 1e-10
    assert pred_m.q_hi_raw < snap.q92 + 5.0  # Strictly NOT double-counted
    assert pred_m.q_lo <= pred_m.q_med <= pred_m.q_hi

    # Cold-start state (n=0, g==0.0): residual tree MUST NOT fire, coldstart CQR-r shrinks window slightly
    st_cold = eng.replay_cycles([], age=None)
    snap_c = eng.predict_as_of_day(st_cold)
    pred_c = adapter.predict_probe(
        past_legal_cycles=[],
        past_cycles_with_flags=[],
        last_period_start=dt.date(2025, 1, 1),
        age_years=None,
        current_cycle_day=1,
        adaptive_state=st_cold,
    )
    assert pred_c.ml_gate_g == 0.0
    assert (pred_c.q_hi - pred_c.q_lo) < (snap_c.q92 - snap_c.q12)
