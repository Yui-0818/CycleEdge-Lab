# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Tests for v2.0 Phase A: PPG signal processor, Layer 1+2 multi-modal fusion, and 14-dim features."""

from __future__ import annotations

import datetime as dt
import math
import random

import pytest

from periodiq_ml.adaptive_v2.engine import AdaptiveEngine, AdaptiveModelState, extract_features_v1
from periodiq_ml.adaptive_v2.multimodal_fusion import (
    FEATURE_KEYS_V2,
    MODALITY_1_DISRUPTOR,
    MODALITY_3_WEIGHT_DELTA,
    MODALITY_4_TIMEZONE,
    MODALITY_5_MUCUS,
    MODALITY_6_PPG_RHR,
    MODALITY_S1_ONBOARDING,
    CervicalMucusDetector,
    DualRegimePredictor,
    MucusObservation,
    OnboardingPriorInput,
    PpgRhrDetector,
    PpgRhrObservation,
    compute_tz_shift_hours,
    compute_weight_delta_90d_pct,
    dual_regime_gate,
    extract_features_v2,
)
from periodiq_ml.adaptive_v2.ppg_signal_processor import process_ppg_trace


def _make_ppg_waveform(
    bpm: float,
    *,
    duration_s: float = 20.0,
    fs_hz: float = 30.0,
    dc: float = 180.0,
    amp: float = 4.0,
    drift_amp: float = 1.5,
    noise_sd: float = 0.25,
    seed: int = 42,
) -> list[float]:
    rng = random.Random(seed)
    f_hz = bpm / 60.0
    n = int(round(duration_s * fs_hz))
    out: list[float] = []
    for i in range(n):
        t = i / fs_hz
        # Realistic systolic + dicrotic notch pulse shape
        pulse = math.sin(2.0 * math.pi * f_hz * t) + 0.35 * math.sin(4.0 * math.pi * f_hz * t - 0.8)
        drift = drift_amp * math.sin(2.0 * math.pi * 0.12 * t) + 0.08 * t
        noise = rng.gauss(0.0, noise_sd)
        out.append(dc + drift + amp * pulse + noise)
    return out


# ---------------------------------------------------------------------------
# 1. Pure-math PPG processor tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("true_bpm", [54.0, 62.5, 74.0, 88.2])
def test_ppg_clean_traces_accurate_and_accepted(true_bpm: float) -> None:
    trace = _make_ppg_waveform(true_bpm, duration_s=20.0, noise_sd=0.2, seed=int(true_bpm * 10))
    res = process_ppg_trace(trace, fs_hz=30.0)
    assert res.accepted is True, f"Rejected clean {true_bpm} BPM trace: {res}"
    assert res.reject_reason is None
    assert res.sqi >= 0.75
    assert res.bpm is not None and abs(res.bpm - true_bpm) <= 1.0


def test_ppg_rejects_noisy_motion_saturated_flatline_and_oob_bpm() -> None:
    # Pure white noise
    rng = random.Random(123)
    noise_trace = [180.0 + rng.gauss(0.0, 5.0) for _ in range(600)]
    r_noise = process_ppg_trace(noise_trace, fs_hz=30.0)
    assert r_noise.accepted is False
    assert r_noise.sqi < 0.75

    # Heavy motion burst in middle of clean signal
    motion = _make_ppg_waveform(65.0, duration_s=20.0, noise_sd=0.2, seed=99)
    for idx in range(240, 290):
        motion[idx] += 45.0 * math.sin(idx * 0.9)
    r_motion = process_ppg_trace(motion, fs_hz=30.0)
    assert r_motion.accepted is False

    # Saturated / clipped trace (10% samples pinned at 255)
    clipped = _make_ppg_waveform(65.0, duration_s=20.0, noise_sd=0.2, seed=7)
    for idx in range(0, 600, 10):
        clipped[idx] = 255.0
    r_clip = process_ppg_trace(clipped, fs_hz=30.0)
    assert r_clip.accepted is False
    assert r_clip.clip_fraction >= 0.09

    # Flatline trace
    r_flat = process_ppg_trace([128.0] * 600, fs_hz=30.0)
    assert r_flat.accepted is False
    assert r_flat.reject_reason == "flatline"

    # Too short
    r_short = process_ppg_trace([128.0 + math.sin(i * 0.2) for i in range(90)], fs_hz=30.0)
    assert r_short.accepted is False
    assert r_short.reject_reason == "too_short"

    # Valid clean waveform at 128 BPM -> outside resting HR [40, 110] gate
    fast = _make_ppg_waveform(128.0, duration_s=20.0, noise_sd=0.2, seed=55)
    r_fast = process_ppg_trace(fast, fs_hz=30.0)
    assert r_fast.accepted is False
    assert r_fast.reject_reason in ("bpm_out_of_range", "low_sqi")


# ---------------------------------------------------------------------------
# 2. Exact bit-for-bit identity to AdaptiveEngine when optional signals None
# ---------------------------------------------------------------------------


def test_exact_identity_when_all_optional_signals_none() -> None:
    base = AdaptiveEngine()
    dual = DualRegimePredictor(base)

    for age in (None, 24.0, 31.0, 44.0):
        s_base = base.replay_cycles([28.0, 30.0, 29.0, 27.0, 31.0, 29.0, 28.0], age=age)
        s_dual = dual.replay_cycles([28.0, 30.0, 29.0, 27.0, 31.0, 29.0, 28.0], age=age)
        assert s_base.to_json() == s_dual.to_json()

        for cd in (1, 15, 31, 35):
            p_base = base.predict_as_of_day(s_base, current_cycle_day=cd)
            p_dual = dual.predict(s_dual, current_cycle_day=cd)
            assert p_dual.snapshot == p_base
            assert p_dual.active_modality_mask == 0
            assert p_dual.fused_anchor_sources == ()
            assert math.isnan(p_dual.weight_delta_90d_pct)
            assert math.isnan(p_dual.tz_shift_hours)
            assert p_dual.suggest_disruptor_prompt is False
            assert p_dual.suppress_skip_prompt is False


# ---------------------------------------------------------------------------
# 3. S1 Onboarding Prior, #1 Disruptor, #3 Weight ΔW/W0, #4 Timezone
# ---------------------------------------------------------------------------


def test_s1_onboarding_improves_cold_start_and_decays() -> None:
    dual = DualRegimePredictor()
    # User with true cycle ~38d who self-reports typical=38d
    s_no_s1 = dual.initial_state(age=28.0, onboarding=None)
    s_with_s1 = dual.initial_state(
        age=28.0,
        onboarding=OnboardingPriorInput(typical_cycle_days=38.0, self_regularity="regular"),
    )
    p_no = dual.predict(s_no_s1)
    p_yes = dual.predict(s_with_s1)
    assert abs(p_yes.snapshot.q50 - 38.0) < abs(p_no.snapshot.q50 - 38.0)

    # After 12 cycles of 28d (if self-report was wrong), real data dominates cleanly
    for _ in range(12):
        s_no_s1 = dual.ingest_cycle(s_no_s1, 28.0).state
        s_with_s1 = dual.ingest_cycle(s_with_s1, 28.0).state
    assert abs(dual.predict(s_with_s1).snapshot.q50 - dual.predict(s_no_s1).snapshot.q50) < 1.2


def test_disruptor_flags_exact_zero_contamination() -> None:
    dual = DualRegimePredictor()
    s = dual.replay_cycles([28.0, 29.0, 28.0, 28.0, 29.0, 28.0], age=30.0)
    before = dual.predict(s)
    res = dual.ingest_cycle(s, 43.0, disruptor_flags=1)  # illness / EC / stress
    assert res.ignored is True
    assert res.state.to_json() == s.to_json()
    assert dual.predict(res.state).snapshot.q50 == before.snapshot.q50

    # Suppress false skip check when current cycle is flagged
    p_sup = dual.predict(s, current_cycle_day=40, current_disruptor_flags=2)
    assert p_sup.suppress_skip_prompt is True
    assert p_sup.snapshot.should_prompt_skip_check is False


def test_weight_delta_90d_height_free_and_causal() -> None:
    ref = dt.date(2026, 6, 1)
    # Single log -> NaN (NEVER uses static weight_kg!)
    assert math.isnan(compute_weight_delta_90d_pct([(ref, 65.0)], ref))
    # Future log after ref ignored strictly
    logs = [
        (dt.date(2026, 3, 15), 60.0),
        (dt.date(2026, 5, 28), 66.0),  # +10%
        (dt.date(2026, 6, 15), 90.0),  # FUTURE -> must be ignored!
    ]
    d = compute_weight_delta_90d_pct(logs, ref)
    assert d == pytest.approx(0.10, abs=1e-9)

    dual = DualRegimePredictor()
    s = dual.replay_cycles([28.0] * 7, age=30.0)
    p_base = dual.predict(s)
    p_shift = dual.predict(s, weight_delta_90d_pct=0.10)
    assert (p_shift.snapshot.q90 - p_shift.snapshot.q10) > (p_base.snapshot.q90 - p_base.snapshot.q10)
    assert p_shift.active_modality_mask & MODALITY_3_WEIGHT_DELTA


def test_timezone_shift_causal_trigger() -> None:
    cs = dt.date(2026, 5, 1)
    ref = dt.date(2026, 5, 10)
    obs = [
        (dt.date(2026, 4, 25), 8.0),
        (dt.date(2026, 5, 5), 0.0),    # 8h jump!
        (dt.date(2026, 5, 20), -8.0),  # FUTURE -> must be ignored!
    ]
    jump = compute_tz_shift_hours(obs, cs, ref)
    assert jump == pytest.approx(8.0, abs=1e-9)

    dual = DualRegimePredictor()
    s = dual.replay_cycles([28.0] * 7, age=30.0)
    p_base = dual.predict(s)
    p_tz = dual.predict(s, tz_shift_hours=8.0)
    assert p_tz.suggest_disruptor_prompt is True
    assert p_tz.snapshot.q50 > p_base.snapshot.q50
    assert (p_tz.snapshot.q90 - p_tz.snapshot.q10) > (p_base.snapshot.q90 - p_base.snapshot.q10)
    assert p_tz.active_modality_mask & MODALITY_4_TIMEZONE


# ---------------------------------------------------------------------------
# 4. Layer 2: #5 Cervical Mucus Peak Day & #6 PPG RHR Luteal Shift
# ---------------------------------------------------------------------------


def test_cervical_mucus_peak_detection_and_rejection() -> None:
    clean_obs = [
        MucusObservation(11, "sticky"),
        MucusObservation(12, "eggwhite"),
        MucusObservation(13, "eggwhite"),
        MucusObservation(14, "eggwhite"),
        MucusObservation(15, "sticky"),
        MucusObservation(16, "dry"),
    ]
    # Before CD15, peak is NOT confirmed yet (strict causality!)
    assert CervicalMucusDetector.detect(clean_obs, current_cycle_day=14).confirmed is False
    # At CD15+, Peak Day = CD14 is confirmed!
    res = CervicalMucusDetector.detect(clean_obs, current_cycle_day=15)
    assert res.confirmed is True
    assert res.peak_cd == 14
    assert res.is_ambiguous is False

    # Multi-peak PCOS ambiguity -> rejected fail-closed!
    multi = [
        MucusObservation(11, "eggwhite"),
        MucusObservation(12, "dry"),
        MucusObservation(18, "eggwhite"),
        MucusObservation(19, "dry"),
    ]
    r_multi = CervicalMucusDetector.detect(multi, current_cycle_day=22)
    assert r_multi.confirmed is False
    assert r_multi.is_ambiguous is True


def test_ppg_rhr_luteal_shift_and_sqi_gate() -> None:
    obs = [
        PpgRhrObservation(cd, 60.0 + (0.2 if cd % 2 == 0 else -0.2), 0.88)
        for cd in range(3, 10)  # 7 good baseline readings ~60 BPM
    ]
    # Low-SQI spike MUST be rejected!
    obs.extend([
        PpgRhrObservation(12, 72.0, 0.40),
        PpgRhrObservation(13, 73.0, 0.50),
        PpgRhrObservation(14, 71.0, 0.60),
    ])
    assert PpgRhrDetector.detect(obs, current_cycle_day=14).shift_detected is False

    # Add genuine sustained luteal elevation (+2.5 bpm, SQI >= 0.80)
    obs.extend([
        PpgRhrObservation(15, 62.5, 0.85),
        PpgRhrObservation(16, 62.8, 0.83),
        PpgRhrObservation(17, 62.6, 0.86),
    ])
    assert PpgRhrDetector.detect(obs, current_cycle_day=16).shift_detected is False
    res = PpgRhrDetector.detect(obs, current_cycle_day=17)
    assert res.shift_detected is True
    assert res.shift_start_cd == 15
    assert res.luteal_delta_bpm >= 2.0


def test_layer2_fusion_and_14dim_feature_contract() -> None:
    dual = DualRegimePredictor()
    # Irregular user (SD ~ 8d) with confirmed mucus Peak Day at CD22
    s_irreg = dual.replay_cycles([36.0, 44.0, 32.0, 48.0, 39.0, 52.0], age=27.0)
    p_un = dual.predict(s_irreg, current_cycle_day=24)
    muc = [
        MucusObservation(20, "eggwhite"),
        MucusObservation(21, "eggwhite"),
        MucusObservation(22, "eggwhite"),
        MucusObservation(23, "dry"),
    ]
    p_m = dual.predict(s_irreg, current_cycle_day=24, mucus_observations=muc)
    assert p_m.regime == "mature_ml_eligible"
    assert p_m.active_modality_mask & MODALITY_5_MUCUS
    assert "cervical_mucus" in p_m.fused_anchor_sources
    # Anchored irregular user interval narrows meaningfully vs unanchored!
    assert (p_m.snapshot.q90 - p_m.snapshot.q10) < (p_un.snapshot.q90 - p_un.snapshot.q10)
    assert p_m.snapshot.q10 < p_m.snapshot.q12 < p_m.snapshot.q15 < p_m.snapshot.q50 < p_m.snapshot.q85 < p_m.snapshot.q90 < p_m.snapshot.q92

    # 14-dim causal features: slots 0..6 bit-for-bit identical to extract_features_v1
    hist = [36.0, 44.0, 32.0, 48.0, 39.0, 52.0]
    f1 = extract_features_v1(hist, s_irreg, age_years=27.0)
    f2 = extract_features_v2(
        hist,
        s_irreg,
        age_years=27.0,
        onboarding=OnboardingPriorInput(38.0, "irregular"),
        past_disruptor_flags=[0, 0, 1, 0, 0, 0],
        weight_delta_90d_pct=0.06,
        tz_shift_hours=5.0,
        mucus_peak_cd=22.0,
        ppg_rhr_luteal_delta=2.4,
    )
    assert tuple(f2.keys()) == FEATURE_KEYS_V2
    assert len(f2) == 14
    for k, v in f1.items():
        if math.isnan(v):
            assert math.isnan(f2[k])
        else:
            assert f2[k] == v
    expected_mask = (
        MODALITY_S1_ONBOARDING
        | MODALITY_1_DISRUPTOR
        | MODALITY_3_WEIGHT_DELTA
        | MODALITY_4_TIMEZONE
        | MODALITY_5_MUCUS
        | MODALITY_6_PPG_RHR
    )
    assert int(f2["signal.active_modality_mask"]) == expected_mask

    # Dual-regime gate checks
    assert dual_regime_gate(5, 4.8, mode="hard_n6") == 0.0
    assert dual_regime_gate(6, 5.5, mode="hard_n6") == 1.0
    assert dual_regime_gate(3, 4.0, mode="smooth_n4_6") == 0.0
    assert dual_regime_gate(5, 5.0, mode="smooth_n4_6") == pytest.approx(0.5, abs=1e-12)
    assert dual_regime_gate(7, 6.0, mode="smooth_n4_6") == 1.0
