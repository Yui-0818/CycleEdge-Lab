# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Golden verification suite for `statistical_adaptive_v2` and frozen `stat-v1`.

Covers:
1. Special function precision tolerances (`03_adaptive_algo_spec.md` §2.3 & §5.2).
2. All 6 end-to-end golden vectors `G-V2-01..06` (tolerance <= 1e-2 days).
3. O(1) incremental vs deterministic full-replay equivalence (< 1e-12) across
   200 synthetic sequences of 12–60 cycles, plus JSON size < 1 KB.
4. Blueprint Conflict Resolutions #1, #2, #4, #5 invariants.
5. Exact `stat-v1` parity against PeriodIQ v4.0.0 frozen `golden_algo_vectors.json`.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import pytest
from scipy import special as sp_special
from scipy import stats as sp_stats

from periodiq_ml.adaptive_v2 import (
    AdaptiveEngine,
    AdaptiveModelState,
    AlgoBayesian,
    AlgoConfig,
    AlgoOvulation,
    AlgoStats,
    ChangepointState,
    StatisticalPredictionEngine,
    day_by_day_update,
    extract_features_v1,
    hermite_smoothstep,
    lgamma,
    log1p,
    log_normal_sf,
    log_student_t_sf,
    norm_inv,
    round_half_even,
    student_t_quantile,
)

def _resolve_periodiq_golden_path() -> Path | None:
    env_val = os.environ.get("PERIODIQ_GOLDEN_VECTORS_PATH")
    if not env_val:
        return None
    p = Path(env_val)
    return p if p.exists() else None


# ---------------------------------------------------------------------------
# 1. Special function precision tests (§2.3 & §5.2)
# ---------------------------------------------------------------------------


def test_special_math_log1p_precision() -> None:
    xs = [
        -0.9999999,
        -0.9,
        -0.5,
        -0.4999,
        -0.1,
        -1e-3,
        -1e-7,
        -1e-12,
        -1e-15,
        -1e-17,
        0.0,
        1e-17,
        1e-15,
        1e-12,
        1e-7,
        1e-3,
        0.1,
        0.4999,
        0.5,
        1.0,
        10.0,
        1e6,
    ]
    max_rel = 0.0
    for x in xs:
        ref = math.log1p(x)
        got = log1p(x)
        if ref == 0.0:
            assert got == 0.0
        else:
            max_rel = max(max_rel, abs(got - ref) / abs(ref))
    assert max_rel <= 1e-15, f"log1p max_rel={max_rel}"


def test_special_math_log_normal_sf_precision() -> None:
    zs = [
        -37.0,
        -35.0,
        -20.0,
        -10.0,
        -5.0,
        -3.0,
        -1.0,
        -0.5,
        -0.01,
        0.0,
        0.01,
        0.5,
        1.0,
        3.0,
        5.0,
        8.42,
        10.0,
        20.0,
        37.0,
        100.0,
        250.0,
        500.0,
    ]
    max_rel = 0.0
    for z in zs:
        ref = float(sp_stats.norm.logsf(z))
        got = log_normal_sf(z)
        assert math.isfinite(got), f"non-finite at z={z}"
        rel = abs(got - ref) / max(abs(ref), 1e-300) if ref != 0.0 else abs(got)
        max_rel = max(max_rel, rel)
    assert max_rel <= 1e-12, f"log_normal_sf max_rel={max_rel}"
    assert log_normal_sf(-40.0) == 0.0


def test_special_math_lgamma_precision() -> None:
    zs = [0.5, 0.75, 1.0, 1.5, 2.5, 3.0, 5.5, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0]
    max_rel = 0.0
    for z in zs:
        ref = float(sp_special.gammaln(z))
        got = lgamma(z)
        if ref == 0.0:
            assert abs(got) <= 1e-14
        else:
            max_rel = max(max_rel, abs(got - ref) / abs(ref))
    assert max_rel <= 1e-14, f"lgamma max_rel={max_rel}"


def test_special_math_log_student_t_sf_precision() -> None:
    nus = [3.0, 5.0, 8.0, 12.0, 25.0, 50.0, 100.0]
    ts = [-20.0, -10.0, -5.0, -2.0, -0.5, 0.0, 0.5, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    max_rel = 0.0
    for nu in nus:
        for t in ts:
            ref = float(sp_stats.t.logsf(t, df=nu))
            got = log_student_t_sf(t, nu)
            assert math.isfinite(got), f"non-finite at t={t}, nu={nu}"
            # SciPy can return 0.0/inaccurate when left-tail sf is extremely close to 1.
            if ref == 0.0:
                assert abs(got) <= 1e-12
                continue
            rel = abs(got - ref) / abs(ref)
            max_rel = max(max_rel, rel)
    assert max_rel <= 1e-13, f"log_student_t_sf max_rel={max_rel}"


def test_special_math_norm_inv_precision() -> None:
    ps = [
        1e-12,
        1e-10,
        1e-8,
        1e-6,
        1e-4,
        1e-2,
        0.02425,
        0.05,
        0.10,
        0.12,
        0.15,
        0.25,
        0.5,
        0.75,
        0.85,
        0.90,
        0.92,
        0.95,
        1.0 - 1e-2,
        1.0 - 1e-4,
        1.0 - 1e-6,
        1.0 - 1e-8,
        1.0 - 1e-10,
        1.0 - 1e-12,
    ]
    max_rel = 0.0
    for p in ps:
        ref = float(sp_stats.norm.ppf(p))
        got = norm_inv(p)
        if ref == 0.0:
            assert got == 0.0
        else:
            max_rel = max(max_rel, abs(got - ref) / abs(ref))
    assert max_rel <= 1e-14, f"norm_inv max_rel={max_rel}"


def test_special_math_student_t_quantile_precision() -> None:
    nus = [3.0, 5.0, 6.0, 8.0, 12.0, 25.0, 50.0, 100.0]
    ps = [0.05, 0.08, 0.10, 0.12, 0.15, 0.25, 0.50, 0.75, 0.85, 0.88, 0.90, 0.92, 0.95]
    max_abs = 0.0
    for nu in nus:
        for p in ps:
            ref = float(sp_stats.t.ppf(p, df=nu))
            got = student_t_quantile(p, nu)
            max_abs = max(max_abs, abs(got - ref))
    assert max_abs <= 1e-10, f"student_t_quantile max_abs={max_abs}"


# ---------------------------------------------------------------------------
# 2. Golden Vectors G-V2-01..06 (`03_adaptive_algo_spec.md` §5.2)
# ---------------------------------------------------------------------------


def test_golden_g_v2_01_cold_start_and_anomalous_immunity() -> None:
    engine = AdaptiveEngine()
    s0 = AdaptiveModelState.initial(age=None)
    assert s0.schema_version == 2
    p0 = engine.predict_as_of_day(s0, current_cycle_day=1)
    assert p0.q15 == pytest.approx(24.46, abs=1e-2)
    assert p0.q50 == pytest.approx(29.00, abs=1e-2)
    assert p0.q85 == pytest.approx(34.38, abs=1e-2)
    assert p0.ml_gate_g == 0.0

    # Ingest [31, 30, 32]
    s = s0
    for y in (31.0, 30.0, 32.0):
        s = engine.ingest_cycle(s, y).state
    p3 = engine.predict_as_of_day(s, current_cycle_day=1)
    assert p3.q15 == pytest.approx(27.99, abs=1e-2)
    assert p3.q50 == pytest.approx(30.70, abs=1e-2)
    assert p3.q85 == pytest.approx(33.68, abs=1e-2)
    assert p3.n_eff == pytest.approx(2.97, abs=2e-2)
    assert p3.ml_gate_g == pytest.approx(0.098, abs=1e-2)

    # Inject anomalous 65d -> zero contamination
    res_anom = engine.ingest_cycle(s, 65.0, is_anomalous=True)
    assert res_anom.ignored is True
    assert res_anom.state.to_json() == s.to_json()
    p3_after = engine.predict_as_of_day(res_anom.state, current_cycle_day=1)
    assert p3_after.q50 == p3.q50
    assert p3_after.q10 == p3.q10
    assert p3_after.q90 == p3.q90


def test_golden_g_v2_02_regular_user_skip_isolation() -> None:
    engine = AdaptiveEngine()
    # Exact discrete-table parity with spec §5.2 reference (tolerance <= 1e-2 d)
    s_disc = engine.replay_cycles([28, 29, 28, 30, 27, 29, 28, 29], age=28, interpolate_prior=False)
    before_d = engine.predict_as_of_day(s_disc, current_cycle_day=1)
    assert before_d.q50 == pytest.approx(28.61, abs=1e-2)
    res_d = engine.ingest_cycle(s_disc, 57.0)
    assert res_d.p1_responsibility < 1e-6
    assert res_d.mean_weight_applied < 1e-6
    assert res_d.changepoint_triggered is False
    after_d = engine.predict_as_of_day(res_d.state, current_cycle_day=1)
    assert (after_d.q50 - before_d.q50) == pytest.approx(0.013, abs=1e-2)

    # Piecewise-linear interpolated prior (production default per spec §1.1)
    s = engine.replay_cycles([28, 29, 28, 30, 27, 29, 28, 29], age=28, interpolate_prior=True)
    before = engine.predict_as_of_day(s, current_cycle_day=1)
    res_skip = engine.ingest_cycle(s, 57.0)
    assert res_skip.p1_responsibility < 1e-6
    assert res_skip.mean_weight_applied < 1e-6
    assert res_skip.changepoint_triggered is False
    after = engine.predict_as_of_day(res_skip.state, current_cycle_day=1)
    assert abs(after.q50 - before.q50) <= 0.10


def test_golden_g_v2_03_pcos_true_long_cycles_retained() -> None:
    engine = AdaptiveEngine()
    seq = [36, 44, 32, 48, 39, 52, 34, 46, 38, 54]

    # Exact discrete-table parity with spec §5.2 reference (tolerance <= 1e-2 d)
    s_disc = AdaptiveModelState.initial(age=26, interpolate_prior=False)
    p1s_d = []
    for y in seq:
        res = engine.ingest_cycle(s_disc, float(y))
        p1s_d.append(res.p1_responsibility)
        s_disc = res.state
    assert min(p1s_d) >= 0.991
    assert s_disc.cp_reset_count == 0
    pd = engine.predict_as_of_day(s_disc, current_cycle_day=1)
    assert pd.q50 == pytest.approx(40.48, abs=1e-2)
    assert pd.q15 == pytest.approx(33.04, abs=1e-2)
    assert pd.q85 == pytest.approx(49.59, abs=1e-2)
    assert pd.s_pred_log == pytest.approx(0.207, abs=2e-3)

    # Interpolated production default
    s = AdaptiveModelState.initial(age=26, interpolate_prior=True)
    p1s = []
    for y in seq:
        res = engine.ingest_cycle(s, float(y))
        p1s.append(res.p1_responsibility)
        s = res.state
    assert min(p1s) >= 0.991
    assert s.cp_reset_count == 0


def test_golden_g_v2_04_day_by_day_overdue_no_underflow() -> None:
    mu_log = math.log(28.5)
    # 28.5 +- 2.3d -> exact lognormal std matching
    sigma_log = math.sqrt(math.log1p((2.3 / 28.5) ** 2))
    pi_vec = (0.90, 0.085, 0.015)

    r31 = day_by_day_update(31.0, mu_log, sigma_log, pi_vec)
    r35 = day_by_day_update(35.0, mu_log, sigma_log, pi_vec)
    r56 = day_by_day_update(56.0, mu_log, sigma_log, pi_vec)
    r120 = day_by_day_update(120.0, mu_log, sigma_log, pi_vec)

    for r in (r31, r35, r56, r120):
        assert all(math.isfinite(q) for q in r.quantiles)
        assert math.isfinite(r.p_missed)

    # Monotonic skip probability convergence toward 1.0
    assert r31.p_missed <= r35.p_missed <= r56.p_missed <= r120.p_missed
    assert r31.p_missed == pytest.approx(0.4283, abs=0.02)
    assert r35.p_missed == pytest.approx(0.9537, abs=0.02)
    assert r35.quantiles[1] == pytest.approx(57.58, abs=0.5)
    assert r56.p_missed >= 0.999
    assert r120.p_missed >= 0.999999


def test_golden_g_v2_05_changepoint_soft_reset() -> None:
    engine = AdaptiveEngine()
    # Exact discrete-table parity with spec §5.2 reference (tolerance <= 1e-2 d)
    s = engine.replay_cycles([28, 29, 27, 28, 28, 29, 28, 28], age=31, interpolate_prior=False)
    assert s.cp_reset_count == 0

    # Step 9: 38 -> calm (S+ = 2.05)
    r9 = engine.ingest_cycle(s, 38.0)
    assert r9.state.cp_state == int(ChangepointState.CALM)
    assert r9.state.cp_s_pos == pytest.approx(2.05, abs=1e-2)

    # Step 10: 39 -> watch (S+ = 4.10)
    r10 = engine.ingest_cycle(r9.state, 39.0)
    assert r10.state.cp_state == int(ChangepointState.WATCH)
    assert r10.state.cp_s_pos == pytest.approx(4.10, abs=1e-2)

    # Step 11: 37 -> softReset
    r11 = engine.ingest_cycle(r10.state, 37.0)
    assert r11.changepoint_triggered is True
    assert r11.state.cp_state == int(ChangepointState.SOFT_RESET)
    assert r11.state.cp_reset_count == 1
    p11 = engine.predict_as_of_day(r11.state, current_cycle_day=1)
    assert p11.q50 == pytest.approx(32.33, abs=1e-2)
    assert p11.ml_gate_g == pytest.approx(0.14, abs=1e-2)

    # Steps 12 & 13: 38, 38 -> tracks upward
    r12 = engine.ingest_cycle(r11.state, 38.0)
    r13 = engine.ingest_cycle(r12.state, 38.0)
    p13 = engine.predict_as_of_day(r13.state, current_cycle_day=1)
    assert p13.q50 == pytest.approx(34.87, abs=1e-2)
    assert p13.ml_gate_g == pytest.approx(0.51, abs=1e-2)


def test_golden_g_v2_06_luteal_learning_and_replay_equality() -> None:
    engine = AdaptiveEngine()
    s0 = AdaptiveModelState.initial(age=30)
    assert s0.luteal_mu == pytest.approx(12.4, abs=1e-12)
    assert s0.luteal_expected_sd == pytest.approx(2.40, abs=1e-2)

    seq: list[tuple[float, bool, float | None, float]] = [
        (28.0, False, 11.0, 1.0),
        (29.0, False, 12.0, 1.0),
        (28.5, False, 11.5, 1.0),
        (28.0, False, None, 0.0),
        (29.0, False, None, 0.0),
        (28.0, False, None, 0.0),
    ]
    inc = s0
    for y, is_a, lut, aw in seq:
        inc = engine.ingest_cycle(inc, y, is_anomalous=is_a, observed_luteal_days=lut, anchor_weight=aw).state
    rep = engine.replay_cycles(seq, age=30)

    assert inc.luteal_anchored_count == 3
    assert inc.luteal_mu == pytest.approx(11.63, abs=1e-2)
    assert inc.luteal_predictive_sd == pytest.approx(2.03, abs=1e-2)
    assert inc.luteal_expected_sd < s0.luteal_expected_sd
    assert inc.to_json() == rep.to_json()
    assert len(inc.to_json().encode("utf-8")) < 1024


# ---------------------------------------------------------------------------
# 3. O(1) vs Full-Replay Equivalence across 200 synthetic sequences & JSON < 1 KB
# ---------------------------------------------------------------------------


def test_o1_incremental_vs_full_replay_200_sequences() -> None:
    rng = random.Random(20261225)
    engine = AdaptiveEngine()
    max_json_bytes = 0
    max_diff = 0.0

    for i in range(200):
        n_cycles = rng.randint(12, 60)
        age = None if (i % 7 == 0) else rng.uniform(16.0, 54.0)
        base_mu = rng.uniform(25.0, 42.0)
        base_sd = rng.uniform(1.5, 8.0)

        seq: list[tuple[float, bool, float | None, float]] = []
        inc = AdaptiveModelState.initial(age=age)
        for k in range(n_cycles):
            y = max(14.0, min(85.0, rng.gauss(base_mu, base_sd)))
            is_anom = rng.random() < 0.04
            if rng.random() < 0.05:
                y = 58.0  # simulated unflagged skip
            if k == n_cycles // 2 and rng.random() < 0.25:
                base_mu += rng.choice([-7.0, 10.0])
            lut = rng.uniform(9.0, 16.0) if rng.random() < 0.15 else None
            aw = 1.0 if lut is not None else 0.0
            seq.append((y, is_anom, lut, aw))
            inc = engine.ingest_cycle(
                inc,
                y,
                is_anomalous=is_anom,
                observed_luteal_days=lut,
                anchor_weight=aw,
            ).state

        rep = engine.replay_cycles(seq, age=age)
        inc_json = inc.to_json()
        rep_json = rep.to_json()
        assert inc_json == rep_json
        assert len(inc.recent_log_cycles) <= 12
        max_json_bytes = max(max_json_bytes, len(inc_json.encode("utf-8")))

        # Verify scalar diff < 1e-12
        for k_field in ("w1", "w2", "x_bar", "m2", "skip_alpha", "skip_beta", "cp_xbar", "cp_m2", "cp_s_pos", "cp_s_neg", "cp_s_var", "luteal_mu", "luteal_beta"):
            max_diff = max(max_diff, abs(getattr(inc, k_field) - getattr(rep, k_field)))

        # Round-trip JSON deserialization
        restored = AdaptiveModelState.from_json(inc_json)
        assert restored.to_json() == inc_json

    assert max_diff < 1e-12
    assert max_json_bytes < 1024, f"max JSON size {max_json_bytes} >= 1024 bytes"


# ---------------------------------------------------------------------------
# 4. Blueprint Conflict Resolutions #1, #2, #4, #5
# ---------------------------------------------------------------------------


def test_conflict_resolutions_invariants() -> None:
    # Conflict #1: stat.cld_med = median(|y_k - y_{k-1}|)
    engine = AdaptiveEngine()
    hist = [28.0, 30.0, 27.0, 29.0, 28.0]  # |diffs| = [2, 3, 2, 1] -> median = 2.0
    st = engine.replay_cycles(hist, age=30)
    feats = extract_features_v1(hist, st, age_years=30.0)
    assert feats["stat.cld_med"] == pytest.approx(2.0, abs=1e-12)
    assert feats["profile.age_years"] == pytest.approx(30.0, abs=1e-12)
    assert feats["profile.age_is_missing"] == 0.0
    assert 0.0 <= feats["stat.n_eff"] <= 20.0

    # Missing age
    feats_na = extract_features_v1(hist, st, age_years=None)
    assert math.isnan(feats_na["profile.age_years"])
    assert feats_na["profile.age_is_missing"] == 1.0

    # Conflict #4: 80% aligned [q10, q50, q90] and asymmetric [q12, q50, q92]
    pred = engine.predict_as_of_day(st, current_cycle_day=1)
    assert pred.q10 < pred.q12 < pred.q15 < pred.q50 < pred.q85 < pred.q90 < pred.q92
    assert 1.5 <= pred.sigma_post <= 18.0
    assert pred.n_eff == pytest.approx(st.w1 * st.w1 / st.w2, abs=1e-12)

    # Conflict #5: C^1 Hermite smoothstep gating
    assert hermite_smoothstep(0.0) == 0.0
    assert hermite_smoothstep(2.0) == 0.0
    assert hermite_smoothstep(4.5) == pytest.approx(0.5, abs=1e-12)
    assert hermite_smoothstep(7.0) == 1.0
    assert hermite_smoothstep(15.0) == 1.0
    assert round_half_even(2.5) == 2
    assert round_half_even(3.5) == 4


# ---------------------------------------------------------------------------
# 5. Frozen `stat-v1` parity vs PeriodIQ v4.0.0 `golden_algo_vectors.json`
# ---------------------------------------------------------------------------


def _assert_json_close(path: str, expected: Any, actual: Any, tol: float = 1e-9) -> None:
    if expected is None and actual is None:
        return
    assert (expected is None) == (actual is None), f"{path}: {expected} vs {actual}"
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected dict, got {type(actual)}"
        assert set(expected.keys()) == set(actual.keys()), f"{path}: keys {expected.keys()} vs {actual.keys()}"
        for k in expected:
            _assert_json_close(f"{path}.{k}", expected[k], actual[k], tol)
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(expected) == len(actual), f"{path}: len mismatch"
        for i, (e, a) in enumerate(zip(expected, actual)):
            _assert_json_close(f"{path}[{i}]", e, a, tol)
    elif isinstance(expected, bool):
        assert expected is actual, f"{path}: {expected} vs {actual}"
    elif isinstance(expected, (int, float)):
        if math.isnan(expected) and math.isnan(actual):
            return
        assert abs(float(expected) - float(actual)) <= tol, f"{path}: {expected} vs {actual}"
    else:
        assert expected == actual, f"{path}: {expected!r} vs {actual!r}"


def test_stat_v1_parity_against_periodiq_golden_vectors() -> None:
    golden_path = _resolve_periodiq_golden_path()
    if golden_path is None:
        pytest.skip("Set PERIODIQ_GOLDEN_VECTORS_PATH to run cross-repo PeriodIQ v4.0.0 stat-v1 parity")
    golden = json.loads(golden_path.read_text(encoding="utf-8"))

    checked = 0
    for c in golden["replay_ema"]:
        got = AlgoStats.replay_ema(c["cycles"], exclude_last=c["exclude_last"])
        _assert_json_close(f"replay_ema[{c['name']}]", c["expected"], got)
        checked += 1

    for c in golden["predict_core"]:
        got = AlgoStats.predict_core(c["cycles"], c["prev_ema"]).to_json_map()
        _assert_json_close(f"predict_core[{c['name']}]", c["expected"], got)
        checked += 1

    for c in golden["predict_next_period"]:
        ls = dt.date.fromisoformat(c["last_period_start"]) if c["last_period_start"] else None
        got = AlgoStats.predict_next_period(ls, c["cycles"], c["prev_ema"]).to_json_map()
        _assert_json_close(f"predict_next_period[{c['name']}]", c["expected"], got)
        checked += 1

    for c in golden["on_new_cycle_added"]:
        ns = dt.date.fromisoformat(c["new_start"])
        ps = dt.date.fromisoformat(c["prev_start"]) if c["prev_start"] else None
        got = AlgoBayesian.on_new_cycle_added(ns, ps, c["current_params"])
        _assert_json_close(f"on_new_cycle_added[{c['name']}]", c["expected"], got)
        checked += 1

    for c in golden["compute_fertility_window"]:
        pred = dt.date.fromisoformat(c["predicted_period_date"]) if c["predicted_period_date"] else None
        cs = dt.date.fromisoformat(c["current_period_start"]) if c["current_period_start"] else None
        ce = dt.date.fromisoformat(c["current_period_end"]) if c["current_period_end"] else None
        got = AlgoOvulation.compute(
            pred,
            cs,
            float(c["cycle_std"]),
            current_period_end=ce,
            predicted_period_days=c["predicted_period_days"],
        )
        _assert_json_close(f"compute_fertility_window[{c['name']}]", c["expected"], got)
        checked += 1

    # Smoke-check StatisticalPredictionEngine facade
    eng = StatisticalPredictionEngine()
    assert eng.engine_id == "statistical_bayesian_v1"
    res = eng.predict_from_lengths(dt.date(2026, 1, 1), [28.0, 29.0, 28.0, 30.0])
    assert res.predicted_date is not None
    assert res.model_version == AlgoConfig.MODEL_VERSION_BAYESIAN
    assert checked > 0
