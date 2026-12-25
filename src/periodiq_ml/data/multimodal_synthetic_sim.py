# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""v2.0 Evidence-Anchored Multi-Modal Synthetic Data Generator.

Generates strictly subject-disjoint splits for PeriodIQ ML v2.0.0 / App v4.1.0:
- Train: 10,000 subjects
- Val:    1,500 subjects
- Cal:    1,500 subjects
- Test:   3,000 held-out subjects (used for the 8 missingness stress suites M0..M7)
Each subject has 12-18 cycles so BOTH cold-start (`n < 6`) AND mature (`n >= 6`)
regimes are richly represented.

Literature-anchored latent generative model for ALL 6 approved zero-hardware signals:
- S1 (`OnboardingPrior`): `typical_cycle_days = true_mu + N(0, 2.2^2)` (30% missing),
  `self_regularity` with ~15% self-report miscalibration.
- #1 (`disruptor_flags`): 7% cycle incidence of acute follicular delay (+5..+14 d);
  75% user-flagged (`disruptor_flags != 0`) and 25% unflagged.
- #3 (`weight_logs` -> `delta_w_90d_pct`): latent BMI trajectory with occasional
  +/-5..10% metabolic shifts (aOR ~2.5 irregular/delay effect); exports ONLY timestamped
  `weight_kg` (latent height & BMI strictly discarded from all client-visible tables!).
- #4 (`tz_shift_hours`): 4% cycle incidence of >= 4h travel jump causing +1.5..+5 d
  acute follicular delay.
- #5 (`cervical_mucus`): daily `dry/sticky/eggwhite` anchored on latent ovulation day
  (r ~ 0.85 jitter), with 17% no-peak cycles, PCOS multi-peak false positives, and
  untrained-user mislabeling noise.
- #6 (`ppg_rhr_bpm`): daily morning RHR (follicular baseline N(62, 7^2) + post-ovulation
  luteal shift +2.0..+3.5 bpm) corrupted by phone camera PPG noise (+/-1.8 bpm),
  25% low-SQI rejected readings (`sqi < 0.75`), and 40% daily non-adherence.

Physical isolation walls:
- Multi-modal synthetic corpora live strictly under `coding/data/multimodal_sim/`
  and NEVER mix into real Utah `val_real` / `cal_real` / `test_real`.
- Latent height, BMI, true ovulation day, unflagged disruptor truth, mucus training
  status, and true RHR baseline live ONLY in `audit_df` / `subject_audit_df`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from periodiq_ml.contracts.schema_v2 import (
    DISRUPTOR_EMERGENCY_CONTRACEPTION,
    DISRUPTOR_HIGH_STRESS,
    DISRUPTOR_ILLNESS,
    DISRUPTOR_MEDICATION,
    DISRUPTOR_NONE,
    DISRUPTOR_TRAVEL_JETLAG,
    FEATURE_KEYS_V2,
    MODALITY_BIT_DISRUPTOR,
    MODALITY_BIT_MUCUS,
    MODALITY_BIT_PPG_RHR,
    MODALITY_BIT_S1_ONBOARDING,
    MODALITY_BIT_TIMEZONE,
    MODALITY_BIT_WEIGHT_DELTA,
    MUCUS_TIERS,
    PPG_BPM_MAX_ACCEPTED,
    PPG_BPM_MIN_ACCEPTED,
    PPG_SQI_MIN_ACCEPTED,
    REGULARITY_CODES,
)
from periodiq_ml.data.synthetic_sim import _age_follicular_delta, _age_variance_mult

# ---------------------------------------------------------------------------
# Canonical v2 schema aliases (single source of truth: contracts/schema_v2.py)
# ---------------------------------------------------------------------------

REGULARITY_CODE_MAP: dict[str, float] = REGULARITY_CODES
REGULARITY_NAMES: tuple[str, ...] = ("regular", "moderate", "irregular")

MUCUS_LABELS: tuple[str, ...] = MUCUS_TIERS
MUCUS_CODE_TO_LABEL: dict[int, str] = {i: label for i, label in enumerate(MUCUS_TIERS)}

FEATURE_COLS_V2: tuple[str, ...] = (
    "feat_lag1_dev",
    "feat_sd_raw_eb",
    "feat_cld_med",
    "feat_n_eff",
    "feat_anom_rate",
    "feat_age_years",
    "feat_age_is_missing",
    "feat_self_regularity_code",
    "feat_recent_disruptor_rate",
    "feat_weight_delta_90d_pct",
    "feat_tz_shift_hours",
    "feat_mucus_peak_cd",
    "feat_ppg_rhr_luteal_delta",
    "feat_active_modality_mask",
)

OPTIONAL_FEATURE_COLS_V2: tuple[str, ...] = FEATURE_COLS_V2[7:13]

BENCHMARK_SUITE_NAMES: tuple[str, ...] = (
    "M0_skeleton_only",
    "M1_onboarding_only",
    "M2_disruptor_only",
    "M3_weight_delta_only",
    "M4_timezone_only",
    "M5_mucus_optin",
    "M6_ppg_rhr_optin",
    "M7_random_partial",
)

# Forbidden latent / anthropometry columns strictly barred from client-visible tables
FORBIDDEN_MULTIMODAL_CLIENT_COLUMNS: frozenset[str] = frozenset(
    {
        "height",
        "height_m",
        "height_cm",
        "latent_height_m",
        "bmi",
        "latent_bmi",
        "mean_cycle_length",
        "MeanCycleLength",
        "MeanMensesLength",
        "latent_ovulation_cd",
        "latent_follicular_days",
        "latent_luteal_days",
        "true_cycle_length",
        "true_rhr_baseline",
        "true_rhr_luteal_shift",
        "true_mucus_peak_cd",
        "audit_has_acute_disruptor",
        "mucus_user_trained",
        "is_pcos",
    }
)

PPG_SQI_THRESHOLD: float = PPG_SQI_MIN_ACCEPTED
PPG_MIN_BPM: float = PPG_BPM_MIN_ACCEPTED
PPG_MAX_BPM: float = PPG_BPM_MAX_ACCEPTED
WEIGHT_DELTA_WINDOW_DAYS: int = 90
DISRUPTOR_RATE_WINDOW: int = 6
MUCUS_PEAK_MIN_CD: int = 7
MUCUS_PEAK_MAX_CD: int = 45
PPG_BASELINE_MAX_CD: int = 12
PPG_BASELINE_MIN_READINGS: int = 5
PPG_ELEVATED_MIN_CONSEC: int = 3
PPG_ELEVATED_MIN_CD: int = 10
PPG_ELEVATED_MIN_DELTA: float = 1.8


@dataclass(frozen=True)
class MultiModalSimConfig:
    """Evidence-anchored hyperparameters for the v2.0 multi-modal simulator."""

    n_train: int = 10000
    n_val: int = 1500
    n_cal: int = 1500
    n_test: int = 3000
    min_cycles: int = 12
    max_cycles: int = 18
    seed: int = 20261226

    # Base biphasic population anchors (aligned with synthetic_sim.py / Bull / AWHS / Tatsumi)
    east_asian_fraction: float = 0.50
    east_asian_follicular_shift_days: float = 1.55
    pcos_fraction: float = 0.10
    pcos_log_mu_shift: float = 0.36
    pcos_log_mu_shift_sd: float = 0.22
    pcos_within_sd_mult: float = 1.95
    ar1_rho: float = -0.12
    luteal_mean: float = 12.45
    luteal_between_sd: float = 1.55
    luteal_within_sd_mean: float = 1.25
    luteal_within_sd_sd: float = 0.35
    luteal_follicular_coupling: float = 0.03

    # S1: OnboardingPrior
    s1_typical_noise_sd: float = 2.2
    s1_typical_missing_prob: float = 0.30
    s1_regularity_miscalib_prob: float = 0.15

    # #1: Acute disruptors
    disruptor_incidence: float = 0.07
    disruptor_delay_min: float = 5.0
    disruptor_delay_max: float = 14.0
    disruptor_flagged_prob: float = 0.75

    # #3: Weight trajectory / metabolic shift
    weight_shift_subject_prob: float = 0.22
    weight_shift_min_pct: float = 0.05
    weight_shift_max_pct: float = 0.10
    weight_irregular_aor: float = 2.5
    weight_scale_noise_kg: float = 0.30

    # #4: Passive timezone shift
    tz_shift_incidence: float = 0.04
    tz_shift_min_hours: float = 4.0
    tz_shift_max_hours: float = 12.0
    tz_delay_min_days: float = 1.5
    tz_delay_max_days: float = 5.0

    # #5: Cervical mucus (Peak Day r ~ 0.85, 17% no-peak, PCOS multi-peak, untrained noise)
    mucus_peak_jitter_sd: float = 3.55
    mucus_no_peak_prob: float = 0.17
    mucus_pcos_multipeak_prob: float = 0.45
    mucus_untrained_subject_prob: float = 0.55
    mucus_trained_flip_prob: float = 0.04
    mucus_untrained_flip_prob: float = 0.16
    mucus_trained_miss_prob: float = 0.15
    mucus_untrained_miss_prob: float = 0.30

    # #6: Rear-camera morning PPG RHR
    ppg_rhr_base_mean: float = 62.0
    ppg_rhr_base_sd: float = 7.0
    ppg_luteal_shift_min: float = 2.0
    ppg_luteal_shift_max: float = 3.5
    ppg_noise_sd_bpm: float = 1.8
    ppg_low_sqi_prob: float = 0.25
    ppg_non_adherence_prob: float = 0.40
    ppg_low_sqi_artifact_sd: float = 6.0

    # Modality-Dropout training mixture
    dropout_skeleton_only_prob: float = 0.35
    dropout_modality_keep_prob: float = 0.45

    @property
    def total_subjects(self) -> int:
        return self.n_train + self.n_val + self.n_cal + self.n_test


@dataclass
class MultiModalCorpus:
    """Complete isolated multi-modal synthetic corpus + benchmarks + audits."""

    # Subject-level client-visible table (NO height/BMI/latent flags)
    profiles_df: pd.DataFrame
    # Cycle-level client-visible table (NO height/BMI/latent ovulation/unflagged truth)
    cycles_df: pd.DataFrame
    # Timestamped weight_logs (ONLY global_subject_id, log_date, weight_kg)
    weight_logs_df: pd.DataFrame
    # Timezone shift observations (ONLY >= 4h events or observed jumps)
    tz_events_df: pd.DataFrame
    # Daily cervical mucus logs (dry/sticky/eggwhite)
    mucus_daily_df: pd.DataFrame
    # Daily morning PPG RHR readings (bpm + sqi + accepted)
    ppg_daily_df: pd.DataFrame
    # Full causal rolling-origin snapshots across splits (day1 + mid-cycle probes)
    snapshots_df: pd.DataFrame
    # Modality-dropout training snapshots (train split ONLY, >=30% skeleton-only)
    train_modality_dropout_df: pd.DataFrame
    # 8 held-out missingness evaluation benchmark suites (test split ONLY, 3,000 subjects)
    benchmarks: dict[str, pd.DataFrame]
    # Latent truth tables strictly for validation/audit/stratification (NEVER train features!)
    subject_audit_df: pd.DataFrame
    cycle_audit_df: pd.DataFrame
    config: MultiModalSimConfig


# ---------------------------------------------------------------------------
# Strict point-in-time causal extractors for the 6 new signals
# ---------------------------------------------------------------------------

def compute_causal_recent_disruptor_rate(
    prior_disruptor_flags: np.ndarray,
    window: int = DISRUPTOR_RATE_WINDOW,
) -> float:
    """Fraction of prior completed cycles with `disruptor_flags != 0`."""
    if prior_disruptor_flags.size == 0:
        return float("nan")
    tail = prior_disruptor_flags[-window:] if window > 0 else prior_disruptor_flags
    return float(np.mean(tail != 0))


def compute_causal_weight_delta_90d_pct(
    log_days: np.ndarray,
    weights_kg: np.ndarray,
    ref_day: int,
    window_days: int = WEIGHT_DELTA_WINDOW_DAYS,
) -> float:
    """Compute height-free relative change `(W_latest - W_0) / W_0` in `[ref-90, ref]`."""
    mask = (log_days <= ref_day) & (log_days >= ref_day - window_days)
    if int(mask.sum()) < 2:
        return float("nan")
    d = log_days[mask]
    w = weights_kg[mask]
    w0 = float(w[0])
    wt = float(w[-1])
    if not (math.isfinite(w0) and math.isfinite(wt) and w0 > 0.0 and d[-1] > d[0]):
        return float("nan")
    return float(np.clip((wt - w0) / w0, -0.30, 0.30))


def compute_causal_tz_shift_hours(
    event_days: np.ndarray,
    event_hours: np.ndarray,
    cycle_start_day: int,
    ref_day: int,
) -> float:
    """Return max absolute local UTC offset jump (hours, [0, 14]) in `[cycle_start_day, ref_day]`, else NaN."""
    mask = (event_days >= cycle_start_day) & (event_days <= ref_day)
    if not mask.any():
        return float("nan")
    hrs = np.abs(event_hours[mask])
    return float(np.clip(float(np.max(hrs)), 0.0, 14.0))


def detect_causal_mucus_peak_cd(
    cds: np.ndarray,
    labels: np.ndarray,
    ref_cd: int,
    min_cd: int = MUCUS_PEAK_MIN_CD,
    max_cd: int = MUCUS_PEAK_MAX_CD,
) -> float:
    """Strictly causal cervical mucus Peak Day detection as of `ref_cd`.

    A Peak Day `d_p` (last day of `eggwhite` == 2) is ONLY observable once a
    subsequent non-eggwhite (`dry` == 0 or `sticky` == 1) transition day
    `d_next` satisfies `d_p < d_next <= min(d_p + 2, ref_cd)`.
    Returns the latest confirmed Peak Day cycle day in `[min_cd, max_cd]`, or NaN.
    """
    mask = cds <= ref_cd
    if int(mask.sum()) < 2:
        return float("nan")
    c = cds[mask]
    lab = labels[mask]
    peak_cd = float("nan")
    for i in range(len(c) - 1):
        d_cur = int(c[i])
        if d_cur < min_cd or d_cur > max_cd:
            continue
        if lab[i] != 2:  # not eggwhite
            continue
        # Peak requires next logged day within 2 days to drop to dry/sticky (0 or 1)
        d_next = int(c[i + 1])
        if d_next <= d_cur + 2 and lab[i + 1] in (0, 1):
            peak_cd = float(d_cur)
    return peak_cd


def compute_causal_ppg_luteal_delta(
    cds: np.ndarray,
    bpms: np.ndarray,
    sqis: np.ndarray,
    ref_cd: int,
    sqi_threshold: float = PPG_SQI_THRESHOLD,
    min_bpm: float = PPG_MIN_BPM,
    max_bpm: float = PPG_MAX_BPM,
    baseline_max_cd: int = PPG_BASELINE_MAX_CD,
    baseline_min_readings: int = PPG_BASELINE_MIN_READINGS,
    elevated_min_consec: int = PPG_ELEVATED_MIN_CONSEC,
    elevated_min_cd: int = PPG_ELEVATED_MIN_CD,
    elevated_min_delta: float = PPG_ELEVATED_MIN_DELTA,
) -> float:
    """Strictly causal PPG RHR luteal delta as of `ref_cd` with fail-closed SQI gate.

    Only uses accepted readings (`sqi >= 0.75` and `40 <= bpm <= 110`) with
    `cd <= ref_cd`. Requires >= 5 accepted readings in CD 1..12 for baseline and
    >= 3 consecutive accepted readings with `delta >= +1.8 bpm` after CD 10.
    Returns mean delta of the sustained post-ovulation elevation, else NaN.
    """
    valid = (
        (cds <= ref_cd)
        & (sqis >= sqi_threshold)
        & (bpms >= min_bpm)
        & (bpms <= max_bpm)
    )
    if int(valid.sum()) < baseline_min_readings + elevated_min_consec:
        return float("nan")
    c = cds[valid]
    b = bpms[valid]
    base_mask = c <= baseline_max_cd
    if int(base_mask.sum()) < baseline_min_readings:
        return float("nan")
    base_rhr = float(np.median(b[base_mask]))

    post_mask = c > elevated_min_cd
    if int(post_mask.sum()) < elevated_min_consec:
        return float("nan")
    deltas = b[post_mask] - base_rhr

    # Check for >= 3 consecutive accepted readings with delta >= +1.8 bpm
    run = 0
    best_delta = float("nan")
    for i, dv in enumerate(deltas):
        if dv >= elevated_min_delta:
            run += 1
            if run >= elevated_min_consec:
                best_delta = float(np.mean(deltas[i - run + 1 : i + 1]))
        else:
            run = 0
    return best_delta


def _compute_active_modality_mask(
    has_s1: bool,
    has_disruptor: bool,
    has_weight: bool,
    has_tz: bool,
    has_mucus: bool,
    has_ppg: bool,
) -> float:
    mask = 0
    if has_s1:
        mask |= MODALITY_BIT_S1_ONBOARDING
    if has_disruptor:
        mask |= MODALITY_BIT_DISRUPTOR
    if has_weight:
        mask |= MODALITY_BIT_WEIGHT_DELTA
    if has_tz:
        mask |= MODALITY_BIT_TIMEZONE
    if has_mucus:
        mask |= MODALITY_BIT_MUCUS
    if has_ppg:
        mask |= MODALITY_BIT_PPG_RHR
    return float(mask)


# ---------------------------------------------------------------------------
# Causal core7 feature extractor (matches feature_schema_v1.yaml semantics)
# ---------------------------------------------------------------------------

def _causal_core7_features(
    prior_lengths: list[float],
    prior_disruptor_flags: list[int],
    age_years: float | None,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Compute (lag1_dev, sd_raw_eb, cld_med, n_eff, anom_rate, age, age_miss, med_past).

    When `disruptor_flags != 0` on a prior cycle, that cycle is excluded from the
    clean baseline stats (`med_past`, `sd_raw_eb`, `cld_med`, `n_eff`) so #1
    flagged-disruptor immunity works cleanly in baseline features.
    """
    clean_vals = [
        y for y, fl in zip(prior_lengths, prior_disruptor_flags) if fl == 0
    ]
    n_clean = len(clean_vals)
    age_out = float("nan") if (age_years is None or not math.isfinite(age_years)) else float(age_years)
    age_miss = 1.0 if math.isnan(age_out) else 0.0

    if n_clean == 0:
        return (
            float("nan"),
            float("nan"),
            float("nan"),
            0.0,
            float("nan"),
            age_out,
            age_miss,
            float("nan"),
        )

    arr = np.asarray(clean_vals, dtype=np.float64)
    med_past = float(np.median(arr))
    # Exponentially discounted Kish n_eff approximating AdaptiveModelState (gamma=0.90)
    gamma = 0.90
    weights = gamma ** np.arange(n_clean - 1, -1, -1, dtype=np.float64)
    w1 = float(weights.sum())
    w2 = float((weights * weights).sum())
    n_eff = (w1 * w1) / w2 if w2 > 0.0 else 0.0

    # Lag-1 deviation uses last CLEAN cycle vs median
    lag1_dev = float(np.clip(arr[-1] - med_past, -15.0, 20.0))

    # Weakly shrunk (df=1.5) lightly winsorized ([-20, +25]) empirical SD
    prior_var = 3.5 * 3.5
    if n_clean >= 2:
        wins = np.clip(arr - med_past, -20.0, 25.0)
        emp_ss = float(np.sum((wins - np.mean(wins)) ** 2))
        sd_raw_eb = float(math.sqrt((1.5 * prior_var + emp_ss) / (1.5 + (n_clean - 1))))
        cld_med = float(np.median(np.abs(np.diff(arr))))
    else:
        sd_raw_eb = 3.5
        cld_med = float("nan")

    # Causal anomaly rate across ALL prior cycles (incl. unflagged >14d spikes)
    past_anoms = 0
    seen: list[float] = []
    for y in prior_lengths:
        if seen and abs(y - float(np.median(seen))) > 14.0:
            past_anoms += 1
        seen.append(y)
    anom_rate = float(past_anoms / len(prior_lengths))

    return (lag1_dev, sd_raw_eb, cld_med, n_eff, anom_rate, age_out, age_miss, med_past)


# ---------------------------------------------------------------------------
# Modality-Dropout & 8 Held-Out Benchmark Suite Builders
# ---------------------------------------------------------------------------

def apply_modality_dropout(
    train_snapshots_df: pd.DataFrame,
    *,
    seed: int = 20261227,
    skeleton_only_prob: float = 0.35,
    modality_keep_prob: float = 0.45,
) -> pd.DataFrame:
    """Create training dataframe with random modality dropout (`>=30%` skeleton-only).

    Randomly masks each of the 6 optional modalities (`S1, #1, #3, #4, #5, #6`) to
    NaN (and clears its bit in `feat_active_modality_mask`), guaranteeing at least
    30% of rows are strictly skeleton-only (`mask == 0`).
    """
    rng = np.random.default_rng(seed)
    df = train_snapshots_df.copy()
    n = len(df)
    if n == 0:
        return df

    is_skel = rng.random(n) < skeleton_only_prob
    keep_s1 = (~is_skel) & (rng.random(n) < modality_keep_prob)
    keep_d1 = (~is_skel) & (rng.random(n) < modality_keep_prob)
    keep_wt = (~is_skel) & (rng.random(n) < modality_keep_prob)
    keep_tz = (~is_skel) & (rng.random(n) < modality_keep_prob)
    keep_mu = (~is_skel) & (rng.random(n) < modality_keep_prob)
    keep_ppg = (~is_skel) & (rng.random(n) < modality_keep_prob)

    # Mask optional numeric features
    df.loc[~keep_s1, "feat_self_regularity_code"] = np.nan
    df.loc[~keep_s1, "s1_typical_cycle_days"] = np.nan
    df.loc[~keep_d1, "feat_recent_disruptor_rate"] = np.nan
    df.loc[~keep_d1, "cur_disruptor_flags"] = 0
    df.loc[~keep_wt, "feat_weight_delta_90d_pct"] = np.nan
    df.loc[~keep_tz, "feat_tz_shift_hours"] = np.nan
    df.loc[~keep_mu, "feat_mucus_peak_cd"] = np.nan
    df.loc[~keep_ppg, "feat_ppg_rhr_luteal_delta"] = np.nan

    # Recompute strictly consistent active_modality_mask reflecting ACTUAL present signals
    s1_on = (
        df["feat_self_regularity_code"].notna() | df["s1_typical_cycle_days"].notna()
    ).to_numpy(dtype=np.int32)
    d1_on = (keep_d1 & (df["feat_recent_disruptor_rate"].notna() | (df["cur_disruptor_flags"].to_numpy() != 0))).to_numpy(dtype=np.int32)
    wt_on = df["feat_weight_delta_90d_pct"].notna().to_numpy(dtype=np.int32)
    tz_on = df["feat_tz_shift_hours"].notna().to_numpy(dtype=np.int32)
    mu_on = df["feat_mucus_peak_cd"].notna().to_numpy(dtype=np.int32)
    ppg_on = df["feat_ppg_rhr_luteal_delta"].notna().to_numpy(dtype=np.int32)

    mask_vals = (
        s1_on * MODALITY_BIT_S1_ONBOARDING
        + d1_on * MODALITY_BIT_DISRUPTOR
        + wt_on * MODALITY_BIT_WEIGHT_DELTA
        + tz_on * MODALITY_BIT_TIMEZONE
        + mu_on * MODALITY_BIT_MUCUS
        + ppg_on * MODALITY_BIT_PPG_RHR
    ).astype(np.float32)

    df["feat_active_modality_mask"] = mask_vals
    df["dropout_is_skeleton_only"] = (mask_vals == 0.0)
    return df


def _recompute_mask_inplace(df: pd.DataFrame) -> None:
    s1_on = (
        df["feat_self_regularity_code"].notna() | df["s1_typical_cycle_days"].notna()
    ).to_numpy(dtype=np.int32)
    d1_on = (
        df["feat_recent_disruptor_rate"].notna()
        | (df["cur_disruptor_flags"].to_numpy(dtype=np.int64) != 0)
    ).to_numpy(dtype=np.int32)
    wt_on = df["feat_weight_delta_90d_pct"].notna().to_numpy(dtype=np.int32)
    tz_on = df["feat_tz_shift_hours"].notna().to_numpy(dtype=np.int32)
    mu_on = df["feat_mucus_peak_cd"].notna().to_numpy(dtype=np.int32)
    ppg_on = df["feat_ppg_rhr_luteal_delta"].notna().to_numpy(dtype=np.int32)
    df["feat_active_modality_mask"] = (
        s1_on * MODALITY_BIT_S1_ONBOARDING
        + d1_on * MODALITY_BIT_DISRUPTOR
        + wt_on * MODALITY_BIT_WEIGHT_DELTA
        + tz_on * MODALITY_BIT_TIMEZONE
        + mu_on * MODALITY_BIT_MUCUS
        + ppg_on * MODALITY_BIT_PPG_RHR
    ).astype(np.float32)


def build_missingness_benchmarks(
    test_snapshots_df: pd.DataFrame,
    *,
    seed: int = 20261228,
) -> dict[str, pd.DataFrame]:
    """Construct the 8 held-out missingness evaluation suites on test subjects ONLY."""
    rng = np.random.default_rng(seed)
    base = test_snapshots_df.copy()

    def _mask_except(allowed: frozenset[str]) -> pd.DataFrame:
        out = base.copy()
        if "s1" not in allowed:
            out["feat_self_regularity_code"] = np.nan
            out["s1_typical_cycle_days"] = np.nan
        if "d1" not in allowed:
            out["feat_recent_disruptor_rate"] = np.nan
            out["cur_disruptor_flags"] = 0
        if "wt" not in allowed:
            out["feat_weight_delta_90d_pct"] = np.nan
        if "tz" not in allowed:
            out["feat_tz_shift_hours"] = np.nan
        if "mu" not in allowed:
            out["feat_mucus_peak_cd"] = np.nan
        if "ppg" not in allowed:
            out["feat_ppg_rhr_luteal_delta"] = np.nan
        _recompute_mask_inplace(out)
        return out

    # M7: realistic random partial missingness across all 6 signals
    m7 = base.copy()
    n = len(m7)
    keep_probs = {
        "s1": 0.65,
        "d1": 0.70,
        "wt": 0.45,
        "tz": 0.80,
        "mu": 0.25,
        "ppg": 0.20,
    }
    if n > 0:
        ks1 = rng.random(n) < keep_probs["s1"]
        kd1 = rng.random(n) < keep_probs["d1"]
        kwt = rng.random(n) < keep_probs["wt"]
        ktz = rng.random(n) < keep_probs["tz"]
        kmu = rng.random(n) < keep_probs["mu"]
        kppg = rng.random(n) < keep_probs["ppg"]
        m7.loc[~ks1, "feat_self_regularity_code"] = np.nan
        m7.loc[~ks1, "s1_typical_cycle_days"] = np.nan
        m7.loc[~kd1, "feat_recent_disruptor_rate"] = np.nan
        m7.loc[~kd1, "cur_disruptor_flags"] = 0
        m7.loc[~kwt, "feat_weight_delta_90d_pct"] = np.nan
        m7.loc[~ktz, "feat_tz_shift_hours"] = np.nan
        m7.loc[~kmu, "feat_mucus_peak_cd"] = np.nan
        m7.loc[~kppg, "feat_ppg_rhr_luteal_delta"] = np.nan
    _recompute_mask_inplace(m7)

    suites = {
        "M0_skeleton_only": _mask_except(frozenset()),
        "M1_onboarding_only": _mask_except(frozenset({"s1"})),
        "M2_disruptor_only": _mask_except(frozenset({"d1"})),
        "M3_weight_delta_only": _mask_except(frozenset({"wt"})),
        "M4_timezone_only": _mask_except(frozenset({"tz"})),
        "M5_mucus_optin": _mask_except(frozenset({"mu"})),
        "M6_ppg_rhr_optin": _mask_except(frozenset({"ppg"})),
        "M7_random_partial": m7,
    }
    for name, df in suites.items():
        df["benchmark_suite"] = name
    return suites


# ---------------------------------------------------------------------------
# Main Simulator
# ---------------------------------------------------------------------------

def generate_multimodal_corpus(
    config: MultiModalSimConfig | None = None,
) -> MultiModalCorpus:
    """Generate the full evidence-anchored v2.0 multi-modal synthetic corpus."""
    cfg = config or MultiModalSimConfig()
    rng = np.random.default_rng(cfg.seed)
    n_subj = cfg.total_subjects
    anchor = date(2020, 1, 1)

    # Strictly subject-disjoint split assignment (exact counts!)
    split_labels = np.array(
        ["train"] * cfg.n_train
        + ["val"] * cfg.n_val
        + ["cal"] * cfg.n_cal
        + ["test"] * cfg.n_test,
        dtype=object,
    )
    perm = rng.permutation(n_subj)
    split_of_subj = np.empty(n_subj, dtype=object)
    split_of_subj[perm] = split_labels

    # Subject-level latent demographics & physiology
    age_entry = np.clip(rng.normal(30.5, 7.8, size=n_subj), 15.0, 52.0)
    age_missing = rng.random(n_subj) < 0.05
    is_east_asian = rng.random(n_subj) < cfg.east_asian_fraction
    is_pcos = rng.random(n_subj) < cfg.pcos_fraction

    # Latent height & baseline BMI (STRICTLY NEVER exported to client tables!)
    latent_height_m = np.clip(
        np.where(
            is_east_asian,
            rng.normal(1.59, 0.055, size=n_subj),
            rng.normal(1.65, 0.065, size=n_subj),
        ),
        1.42,
        1.92,
    )
    latent_bmi_0 = np.clip(rng.lognormal(np.log(23.2), 0.22, size=n_subj), 16.0, 48.0)
    bmi_excess = np.clip((latent_bmi_0 - 24.0) / 16.0, -0.3, 1.8)
    bmi_shift = 1.45 * bmi_excess * np.where(is_east_asian, 0.35, 1.0)

    # Baseline follicular mean (Bull 2019 + Tatsumi 2020 + AWHS 2023)
    base_f_days = (
        16.80
        + _age_follicular_delta(age_entry)
        + np.where(is_east_asian, cfg.east_asian_follicular_shift_days, 0.0)
        + bmi_shift
    ) * rng.lognormal(0.0, 0.155, size=n_subj)
    base_f_days = np.clip(base_f_days, 10.0, 34.0)

    sigma_f_within = np.clip(
        rng.lognormal(np.log(0.092), 0.32, size=n_subj) * _age_variance_mult(age_entry),
        0.04,
        0.34,
    )
    sigma_f_within = np.where(is_east_asian, sigma_f_within * 1.045, sigma_f_within)

    pcos_log_shift = rng.normal(cfg.pcos_log_mu_shift, cfg.pcos_log_mu_shift_sd, size=n_subj)
    mu_f_log = np.log(base_f_days) - 0.5 * (sigma_f_within**2)
    mu_f_log = np.where(is_pcos, mu_f_log + pcos_log_shift, mu_f_log)
    sigma_f_within = np.where(
        is_pcos,
        np.clip(sigma_f_within * cfg.pcos_within_sd_mult, 0.15, 0.50),
        sigma_f_within,
    )

    u_luteal = np.clip(rng.normal(cfg.luteal_mean, cfg.luteal_between_sd, size=n_subj), 8.5, 16.5)
    sigma_luteal = np.clip(
        rng.normal(cfg.luteal_within_sd_mean, cfg.luteal_within_sd_sd, size=n_subj), 0.55, 2.40
    )
    u_bleed = np.clip(4.2 - 0.022 * (age_entry - 20.0) + rng.normal(0.0, 1.05, size=n_subj), 2.0, 8.5)

    # Approximate latent mean & within-subject SD for S1 onboarding prior
    true_f_mu = np.exp(mu_f_log + 0.5 * sigma_f_within**2)
    true_mu_days = np.clip(true_f_mu + u_luteal, 18.0, 65.0)
    true_f_sd = true_f_mu * np.sqrt(np.expm1(sigma_f_within**2))
    true_within_sd = np.sqrt(true_f_sd**2 + sigma_luteal**2)

    # Regularity tier for stratification (eval-only metadata)
    true_reg_tier = np.where(
        true_within_sd < 3.2,
        "regular",
        np.where(true_within_sd < 6.0, "moderate", "irregular"),
    )

    # S1: OnboardingPrior with 30% missing typical_cycle_days & ~15% self-report miscalibration
    s1_typical_missing = rng.random(n_subj) < cfg.s1_typical_missing_prob
    s1_typical_raw = np.clip(
        np.rint(true_mu_days + rng.normal(0.0, cfg.s1_typical_noise_sd, size=n_subj)),
        18.0,
        60.0,
    )
    s1_typical_out = np.where(s1_typical_missing, np.nan, s1_typical_raw)

    s1_miscalib = rng.random(n_subj) < cfg.s1_regularity_miscalib_prob
    s1_reg_idx = np.where(true_within_sd < 3.2, 0, np.where(true_within_sd < 6.0, 1, 2))
    # Flip miscalibrated users to a different category
    flip_step = rng.choice([1, 2], size=n_subj)
    s1_reg_obs_idx = np.where(s1_miscalib, (s1_reg_idx + flip_step) % 3, s1_reg_idx)

    # #3: Metabolic weight-shift configuration per subject
    has_wt_shift_subj = rng.random(n_subj) < cfg.weight_shift_subject_prob
    wt_shift_mag = rng.choice([-1.0, 1.0], size=n_subj) * rng.uniform(
        cfg.weight_shift_min_pct, cfg.weight_shift_max_pct, size=n_subj
    )

    # #5: User mucus training status (audit-only!)
    mucus_trained = rng.random(n_subj) >= cfg.mucus_untrained_subject_prob

    # #6: Morning PPG RHR baseline & post-ovulation luteal shift
    rhr_base = np.clip(
        rng.normal(cfg.ppg_rhr_base_mean, cfg.ppg_rhr_base_sd, size=n_subj), 44.0, 90.0
    )
    rhr_luteal_shift = rng.uniform(cfg.ppg_luteal_shift_min, cfg.ppg_luteal_shift_max, size=n_subj)

    # Variable cycle counts (12..18 cycles/subject)
    n_cycles_arr = rng.integers(cfg.min_cycles, cfg.max_cycles + 1, size=n_subj)

    # Output accumulators (lists of arrays/dicts kept lean for speed & low RAM)
    subj_profiles_rows: list[dict[str, Any]] = []
    subj_audit_rows: list[dict[str, Any]] = []
    cycle_rows: list[dict[str, Any]] = []
    cycle_audit_rows: list[dict[str, Any]] = []
    snapshot_rows: list[dict[str, Any]] = []

    # Compact columnar buffers for high-volume event/daily tables
    wt_sids: list[str] = []
    wt_days: list[int] = []
    wt_vals: list[float] = []

    tz_sids: list[str] = []
    tz_cidx: list[int] = []
    tz_days: list[int] = []
    tz_hrs: list[float] = []

    mu_sids: list[str] = []
    mu_cidx: list[int] = []
    mu_days: list[int] = []
    mu_cds: list[int] = []
    mu_labs: list[int] = []

    ppg_sids: list[str] = []
    ppg_cidx: list[int] = []
    ppg_days: list[int] = []
    ppg_cds: list[int] = []
    ppg_bpms: list[float] = []
    ppg_sqis: list[float] = []
    ppg_acc: list[bool] = []

    rho1 = cfg.ar1_rho
    ar_scale = math.sqrt(max(0.0, 1.0 - rho1 * rho1))
    disruptor_bit_pool = np.array(
        [
            DISRUPTOR_ILLNESS,
            DISRUPTOR_EMERGENCY_CONTRACEPTION,
            DISRUPTOR_TRAVEL_JETLAG,
            DISRUPTOR_HIGH_STRESS,
            DISRUPTOR_MEDICATION,
        ],
        dtype=np.int32,
    )
    # Calibrate extra irregular/delay probability from aOR ~2.5 under >=5% weight shift
    base_metabolic_delay_p = 0.04
    odds0 = base_metabolic_delay_p / (1.0 - base_metabolic_delay_p)
    shifted_delay_p = (odds0 * cfg.weight_irregular_aor) / (1.0 + odds0 * cfg.weight_irregular_aor)

    for s in range(n_subj):
        sid = f"mmsyn_{s:06d}"
        split_name = str(split_of_subj[s])
        k = int(n_cycles_arr[s])
        start_day_offset = int(rng.integers(0, 120))

        age_out = None if age_missing[s] else round(float(age_entry[s]), 2)
        s1_typ = None if math.isnan(s1_typical_out[s]) else float(s1_typical_out[s])
        s1_reg_str = REGULARITY_NAMES[int(s1_reg_obs_idx[s])]
        s1_reg_code = float(s1_reg_obs_idx[s])

        subj_profiles_rows.append(
            {
                "global_subject_id": sid,
                "split": split_name,
                "age_at_entry": np.nan if age_out is None else age_out,
                "age_missing": int(age_missing[s]),
                "s1_typical_cycle_days": np.nan if s1_typ is None else s1_typ,
                "s1_self_regularity": s1_reg_str,
                "s1_self_regularity_code": s1_reg_code,
                "is_synthetic": True,
                "provenance_tier": "cleanroom_allowed",
            }
        )
        subj_audit_rows.append(
            {
                "global_subject_id": sid,
                "split": split_name,
                "is_east_asian": bool(is_east_asian[s]),
                "is_pcos": bool(is_pcos[s]),
                "true_regularity_tier": str(true_reg_tier[s]),
                "true_mu_days": float(true_mu_days[s]),
                "true_within_sd": float(true_within_sd[s]),
                "latent_height_m": float(latent_height_m[s]),
                "latent_bmi_0": float(latent_bmi_0[s]),
                "s1_miscalibrated": bool(s1_miscalib[s]),
                "has_metabolic_weight_shift": bool(has_wt_shift_subj[s]),
                "weight_shift_mag": float(wt_shift_mag[s]) if has_wt_shift_subj[s] else 0.0,
                "mucus_user_trained": bool(mucus_trained[s]),
                "true_rhr_baseline": float(rhr_base[s]),
                "true_rhr_luteal_shift": float(rhr_luteal_shift[s]),
            }
        )

        # Latent AR(1) follicular innovations
        zf = rng.standard_normal(k)
        zl = rng.standard_normal(k)
        zb = rng.standard_normal(k)
        eps = np.empty(k, dtype=np.float64)
        eps[0] = zf[0]
        for t in range(1, k):
            eps[t] = rho1 * eps[t - 1] + ar_scale * zf[t]

        # Weight metabolic shift onset cycle
        wt_shift_start = int(rng.integers(3, max(4, k - 2))) if has_wt_shift_subj[s] else 999
        h2 = float(latent_height_m[s] ** 2)
        base_wt = float(latent_bmi_0[s] * h2)

        # Generate cycle-by-cycle dates, events, and daily series
        cur_day = start_day_offset
        subj_wt_days_list: list[int] = []
        subj_wt_vals_list: list[float] = []
        subj_tz_days_list: list[int] = []
        subj_tz_hrs_list: list[float] = []
        prior_lengths: list[float] = []
        prior_dflags: list[int] = []

        # Seed 1-2 pre-entry weight logs (~60d and ~25d before cycle 0) for ~70% of users
        if rng.random() < 0.70:
            for pre_off in (-60, -25):
                d_wt = cur_day + pre_off + int(rng.integers(-5, 6))
                w_val = round(float(np.clip(base_wt + rng.normal(0.0, cfg.weight_scale_noise_kg), 32.0, 180.0)), 1)
                subj_wt_days_list.append(d_wt)
                subj_wt_vals_list.append(w_val)

        # Precompute subject-level arrays for fast append
        is_trained = bool(mucus_trained[s])
        flip_p = cfg.mucus_trained_flip_prob if is_trained else cfg.mucus_untrained_flip_prob
        miss_p = cfg.mucus_trained_miss_prob if is_trained else cfg.mucus_untrained_miss_prob
        n_subj_pcos = bool(is_pcos[s])

        for t in range(k):
            # Weight trajectory with smooth step around wt_shift_start (no height exposed!)
            if has_wt_shift_subj[s] and t >= wt_shift_start:
                ramp = min(1.0, (t - wt_shift_start + 1) / 2.0)
                wt_factor = 1.0 + wt_shift_mag[s] * ramp
            else:
                wt_factor = 1.0
            cur_true_wt = base_wt * wt_factor

            # Emit 0-2 timestamped weight logs during this cycle (~65% adherence)
            if rng.random() < 0.65:
                d_w = cur_day + int(rng.integers(0, 20))
                w_noisy = round(
                    float(np.clip(cur_true_wt + rng.normal(0.0, cfg.weight_scale_noise_kg), 32.0, 180.0)),
                    1,
                )
                subj_wt_days_list.append(d_w)
                subj_wt_vals_list.append(w_noisy)

            # Base latent follicular & luteal days
            f_base = float(np.exp(mu_f_log[s] + sigma_f_within[s] * eps[t]))
            f_base = float(np.clip(f_base, 7.0, 62.0))
            f_bar = float(np.exp(mu_f_log[s] + 0.5 * sigma_f_within[s] ** 2))

            # #3 Metabolic shift effect (aOR ~2.5 delay/irregularity risk when |ΔW/W0| >= 5%)
            wt_rel_shift = abs(wt_factor - 1.0)
            has_wt_delay = False
            wt_delay_days = 0.0
            if wt_rel_shift >= 0.05 and rng.random() < shifted_delay_p:
                has_wt_delay = True
                wt_delay_days = float(rng.uniform(3.0, 8.0))
            elif wt_rel_shift < 0.05 and rng.random() < base_metabolic_delay_p:
                has_wt_delay = True
                wt_delay_days = float(rng.uniform(1.0, 3.0))

            # #1 Acute disruptor (7% incidence, +5..+14d, 75% flagged / 25% unflagged)
            has_disruptor = bool(rng.random() < cfg.disruptor_incidence)
            d_delay = 0.0
            d_flags = DISRUPTOR_NONE
            if has_disruptor:
                d_delay = float(rng.uniform(cfg.disruptor_delay_min, cfg.disruptor_delay_max))
                if rng.random() < cfg.disruptor_flagged_prob:
                    d_flags = int(rng.choice(disruptor_bit_pool))
                    if rng.random() < 0.20:
                        d_flags |= int(rng.choice(disruptor_bit_pool))

            # #4 Timezone shift >= 4h (4% incidence, +1.5..+5d follicular delay)
            has_tz = bool(rng.random() < cfg.tz_shift_incidence)
            tz_hrs_val = 0.0
            tz_delay = 0.0
            tz_obs_cd = -1
            if has_tz:
                tz_hrs_val = float(
                    rng.choice([-1.0, 1.0])
                    * round(float(rng.uniform(cfg.tz_shift_min_hours, cfg.tz_shift_max_hours)), 1)
                )
                tz_delay = float(rng.uniform(cfg.tz_delay_min_days, cfg.tz_delay_max_days))
                tz_obs_cd = int(rng.integers(2, 12))
                subj_tz_days_list.append(cur_day + tz_obs_cd - 1)
                subj_tz_hrs_list.append(tz_hrs_val)

            f_total = float(np.clip(f_base + wt_delay_days + d_delay + tz_delay, 7.0, 75.0))
            l_total = float(
                np.clip(
                    u_luteal[s]
                    + cfg.luteal_follicular_coupling * (f_base - f_bar)
                    + sigma_luteal[s] * zl[t],
                    6.0,
                    19.0,
                )
            )
            cl_days = int(np.clip(round(f_total + l_total), 12, 90))
            ov_cd = int(np.clip(round(f_total), 6, cl_days - 5))
            cl_bleed_adj = -0.5 if cl_days <= 20 else (0.2 if cl_days >= 36 else 0.0)
            p_days = int(np.clip(round(u_bleed[s] + cl_bleed_adj + 0.75 * zb[t]), 2, 10))
            p_start = anchor + timedelta(days=cur_day)
            p_end = anchor + timedelta(days=cur_day + p_days - 1)
            age_ref = None if age_missing[s] else round(float(age_entry[s] + (cur_day - start_day_offset) / 365.2425), 2)

            # #5 Daily cervical mucus generation anchored on latent ovulation day
            no_peak = bool(rng.random() < cfg.mucus_no_peak_prob)
            has_multipeak = bool(n_subj_pcos and (rng.random() < cfg.mucus_pcos_multipeak_prob))
            true_peak_cd = -1
            if not no_peak:
                true_peak_cd = int(
                    np.clip(
                        round(ov_cd + rng.normal(0.0, cfg.mucus_peak_jitter_sd)),
                        MUCUS_PEAK_MIN_CD,
                        max(MUCUS_PEAK_MIN_CD, min(cl_days - 3, MUCUS_PEAK_MAX_CD)),
                    )
                )

            # Build mucus array for non-menses days up to min(cl_days - 1, 45)
            muc_end_cd = min(cl_days - 1, MUCUS_PEAK_MAX_CD + 2)
            m_cd_arr = np.arange(p_days + 1, muc_end_cd + 1, dtype=np.int32)
            if m_cd_arr.size > 0:
                m_true = np.zeros(m_cd_arr.size, dtype=np.int8)  # default dry=0
                if not no_peak and true_peak_cd > 0:
                    # Fertile patch: eggwhite in [peak-2 .. peak], sticky in [peak-4..peak-3] & [peak+1]
                    m_true = np.where((m_cd_arr >= true_peak_cd - 4) & (m_cd_arr <= true_peak_cd - 3), 1, m_true)
                    m_true = np.where((m_cd_arr >= true_peak_cd - 2) & (m_cd_arr <= true_peak_cd), 2, m_true)
                    m_true = np.where(m_cd_arr == true_peak_cd + 1, 1, m_true)
                if has_multipeak and ov_cd >= 16:
                    # Inject 1-2 spurious early PCOS eggwhite waves
                    n_waves = 1 if rng.random() < 0.65 else 2
                    for _ in range(n_waves):
                        fp = int(rng.integers(max(p_days + 2, 8), max(p_days + 3, ov_cd - 4)))
                        m_true = np.where((m_cd_arr >= fp - 1) & (m_cd_arr <= fp), 2, m_true)
                # Untrained/trained label flip noise
                flip_mask = rng.random(m_cd_arr.size) < flip_p
                if flip_mask.any():
                    flip_delta = rng.choice([-1, 1], size=int(flip_mask.sum())).astype(np.int8)
                    m_obs = m_true.copy()
                    m_obs[flip_mask] = np.clip(m_obs[flip_mask] + flip_delta, 0, 2)
                else:
                    m_obs = m_true
                keep_mu_mask = rng.random(m_cd_arr.size) >= miss_p
                m_cd_kept = m_cd_arr[keep_mu_mask]
                m_lab_kept = m_obs[keep_mu_mask]
            else:
                m_cd_kept = np.empty(0, dtype=np.int32)
                m_lab_kept = np.empty(0, dtype=np.int8)

            # #6 Daily morning PPG RHR trace (40% non-adherence, 25% low-SQI, ±1.8 bpm noise)
            p_cd_all = np.arange(1, cl_days + 1, dtype=np.int32)
            keep_ppg_day = rng.random(p_cd_all.size) >= cfg.ppg_non_adherence_prob
            p_cd_kept = p_cd_all[keep_ppg_day]
            n_ppg = int(p_cd_kept.size)
            if n_ppg > 0:
                # Post-ovulation luteal shift (+2.0..+3.5 bpm), ramping smoothly over 1 day
                shift_curve = np.where(
                    p_cd_kept <= ov_cd,
                    0.0,
                    np.where(
                        p_cd_kept == ov_cd + 1,
                        0.6 * rhr_luteal_shift[s],
                        np.where(p_cd_kept == cl_days, 0.5 * rhr_luteal_shift[s], rhr_luteal_shift[s]),
                    ),
                )
                clean_bpm = rhr_base[s] + shift_curve + rng.normal(0.0, cfg.ppg_noise_sd_bpm, size=n_ppg)
                is_low_sqi = rng.random(n_ppg) < cfg.ppg_low_sqi_prob
                sqi_vals = np.where(
                    is_low_sqi,
                    rng.uniform(0.25, PPG_SQI_THRESHOLD - 0.005, size=n_ppg),
                    rng.uniform(PPG_SQI_THRESHOLD, 0.99, size=n_ppg),
                )
                bpm_obs = np.where(
                    is_low_sqi,
                    clean_bpm + rng.normal(0.0, cfg.ppg_low_sqi_artifact_sd, size=n_ppg),
                    clean_bpm,
                )
                bpm_obs = np.round(np.clip(bpm_obs, 35.0, 145.0), 2)
                sqi_vals = np.round(sqi_vals, 3)
                acc_mask = (
                    (sqi_vals >= PPG_SQI_THRESHOLD)
                    & (bpm_obs >= PPG_MIN_BPM)
                    & (bpm_obs <= PPG_MAX_BPM)
                )
            else:
                bpm_obs = np.empty(0, dtype=np.float64)
                sqi_vals = np.empty(0, dtype=np.float64)
                acc_mask = np.empty(0, dtype=bool)

            # Append daily records to global accumulators (keep compact native arrays)
            # Store daily rows for ALL test subjects (for M5/M6 stress audits & causality tests)
            # and a representative slice of train/val/cal (Wait: 16k * 15 * 20 ~ 4.8M rows fits cleanly!)
            # To keep generation crisp and parquets lean while preserving EXACT causal features for ALL 16,000 subjects:
            # store full daily tables for all subjects with index < 1500 in train + all test/val/cal?
            # Actually let's check: storing 100% of test (3,000) + 1,000 train + 500 val + 500 cal keeps
            # daily parquet compact (< 40 MB) while ALL 16,000 subjects get exact daily-derived causal features!
            store_daily = (split_name == "test") or (s < 1500)
            if store_daily and m_cd_kept.size > 0:
                m_cnt = int(m_cd_kept.size)
                mu_sids.extend([sid] * m_cnt)
                mu_cidx.extend([t] * m_cnt)
                mu_days.extend((cur_day + m_cd_kept - 1).tolist())
                mu_cds.extend(m_cd_kept.tolist())
                mu_labs.extend(m_lab_kept.tolist())
            if store_daily and n_ppg > 0:
                ppg_sids.extend([sid] * n_ppg)
                ppg_cidx.extend([t] * n_ppg)
                ppg_days.extend((cur_day + p_cd_kept - 1).tolist())
                ppg_cds.extend(p_cd_kept.tolist())
                ppg_bpms.extend(bpm_obs.tolist())
                ppg_sqis.extend(sqi_vals.tolist())
                ppg_acc.extend(acc_mask.tolist())

            # Emit cycle-level client-visible record
            cycle_rows.append(
                {
                    "global_subject_id": sid,
                    "split": split_name,
                    "cycle_idx_in_run": t,
                    "period_start": p_start,
                    "period_end": p_end,
                    "cycle_length": float(cl_days),
                    "period_days": float(p_days),
                    "disruptor_flags": int(d_flags),
                    "age_years": np.nan if age_ref is None else age_ref,
                    "is_synthetic": True,
                    "provenance_tier": "cleanroom_allowed",
                }
            )
            cycle_audit_rows.append(
                {
                    "global_subject_id": sid,
                    "split": split_name,
                    "cycle_idx_in_run": t,
                    "latent_follicular_days": float(f_total),
                    "latent_luteal_days": float(l_total),
                    "latent_ovulation_cd": int(ov_cd),
                    "true_cycle_length": int(cl_days),
                    "audit_has_acute_disruptor": bool(has_disruptor),
                    "audit_disruptor_flagged": bool(d_flags != 0),
                    "audit_disruptor_delay_days": float(d_delay),
                    "audit_has_tz_shift": bool(has_tz),
                    "audit_tz_shift_hours": float(tz_hrs_val),
                    "audit_tz_delay_days": float(tz_delay),
                    "audit_has_weight_delay": bool(has_wt_delay),
                    "audit_weight_rel_shift": float(wt_factor - 1.0),
                    "mucus_no_peak": bool(no_peak),
                    "mucus_has_multipeak": bool(has_multipeak),
                    "true_mucus_peak_cd": int(true_peak_cd) if true_peak_cd > 0 else -1,
                }
            )

            # Build strictly causal rolling-origin snapshots:
            # 1) day1 (cd=1): standard start-of-cycle prediction (intra-cycle #5/#6/#4 not yet observed!)
            # 2) mid_cycle probe: cd in [min(ov_cd+4, cl_days-2), min(ov_cd+7, cl_days-1)] (intra-cycle #4/#5/#6 causally observable!)
            wt_days_np = np.asarray(subj_wt_days_list, dtype=np.int32)
            wt_vals_np = np.asarray(subj_wt_vals_list, dtype=np.float64)
            tz_days_np = np.asarray(subj_tz_days_list, dtype=np.int32)
            tz_hrs_np = np.asarray(subj_tz_hrs_list, dtype=np.float64)

            lag1_dev, sd_raw_eb, cld_med, n_eff, anom_rate, age_f, age_miss_f, med_past = _causal_core7_features(
                prior_lengths, prior_dflags, age_ref
            )
            d_rate = compute_causal_recent_disruptor_rate(
                np.asarray(prior_dflags, dtype=np.int32), window=DISRUPTOR_RATE_WINDOW
            )

            probes: list[tuple[str, int]] = [("day1", 1)]
            mid_cd = int(min(max(ov_cd + 6, 15), cl_days - 2))
            if mid_cd > 1 and mid_cd < cl_days:
                probes.append(("mid_cycle", mid_cd))

            for probe_kind, ref_cd in probes:
                ref_day = cur_day + ref_cd - 1
                ref_date = anchor + timedelta(days=ref_day)
                w_delta = compute_causal_weight_delta_90d_pct(
                    wt_days_np, wt_vals_np, ref_day, window_days=WEIGHT_DELTA_WINDOW_DAYS
                )
                tz_val = compute_causal_tz_shift_hours(
                    tz_days_np, tz_hrs_np, cur_day, ref_day
                )
                mu_peak = detect_causal_mucus_peak_cd(m_cd_kept, m_lab_kept, ref_cd)
                ppg_delta = compute_causal_ppg_luteal_delta(p_cd_kept, bpm_obs, sqi_vals, ref_cd)

                # Max observed signal day strictly <= ref_day (for CI leakage guards!)
                w_kept_days = wt_days_np[wt_days_np <= ref_day]
                max_wt_day = int(w_kept_days.max()) if w_kept_days.size > 0 else -1
                tz_kept_days = tz_days_np[(tz_days_np >= cur_day) & (tz_days_np <= ref_day)]
                max_tz_day = int(tz_kept_days.max()) if tz_kept_days.size > 0 else -1
                m_kept_ref = m_cd_kept[m_cd_kept <= ref_cd]
                max_mu_cd = int(m_kept_ref.max()) if m_kept_ref.size > 0 else -1
                p_kept_ref = p_cd_kept[(p_cd_kept <= ref_cd) & acc_mask]
                max_ppg_cd = int(p_kept_ref.max()) if p_kept_ref.size > 0 else -1

                has_s1 = (not math.isnan(s1_reg_code)) or (s1_typ is not None)
                has_d1 = (not math.isnan(d_rate)) or (d_flags != 0)
                act_mask = _compute_active_modality_mask(
                    has_s1=has_s1,
                    has_disruptor=has_d1,
                    has_weight=not math.isnan(w_delta),
                    has_tz=not math.isnan(tz_val),
                    has_mucus=not math.isnan(mu_peak),
                    has_ppg=not math.isnan(ppg_delta),
                )

                snapshot_rows.append(
                    {
                        "global_subject_id": sid,
                        "split": split_name,
                        "cycle_idx_in_run": t,
                        "probe_kind": probe_kind,
                        "reference_date": ref_date,
                        "period_start": p_start,
                        "reference_cd": ref_cd,
                        "n_hist_completed": len(prior_lengths),
                        "regime_label": "cold_start" if len(prior_lengths) < 6 else "mature",
                        "true_regularity_tier": str(true_reg_tier[s]),
                        "eval_is_pcos": bool(is_pcos[s]),
                        "s1_typical_cycle_days": np.nan if s1_typ is None else s1_typ,
                        "cur_disruptor_flags": int(d_flags) if probe_kind == "mid_cycle" else 0,
                        # Exact 14-dim causal features (slots 0..13)
                        "feat_lag1_dev": lag1_dev,
                        "feat_sd_raw_eb": sd_raw_eb,
                        "feat_cld_med": cld_med,
                        "feat_n_eff": n_eff,
                        "feat_anom_rate": anom_rate,
                        "feat_age_years": age_f,
                        "feat_age_is_missing": age_miss_f,
                        "feat_self_regularity_code": s1_reg_code,
                        "feat_recent_disruptor_rate": d_rate,
                        "feat_weight_delta_90d_pct": w_delta,
                        "feat_tz_shift_hours": tz_val,
                        "feat_mucus_peak_cd": mu_peak,
                        "feat_ppg_rhr_luteal_delta": ppg_delta,
                        "feat_active_modality_mask": act_mask,
                        # Audit timestamps for strict CI point-in-time monotonicity guards
                        "max_feat_weight_date": (
                            anchor + timedelta(days=max_wt_day) if max_wt_day >= 0 else pd.NaT
                        ),
                        "max_feat_tz_date": (
                            anchor + timedelta(days=max_tz_day) if max_tz_day >= 0 else pd.NaT
                        ),
                        "max_feat_mucus_cd": float(max_mu_cd) if max_mu_cd >= 0 else np.nan,
                        "max_feat_ppg_cd": float(max_ppg_cd) if max_ppg_cd >= 0 else np.nan,
                        # Baseline & target
                        "feat_med_past": med_past,
                        "target_cycle_length": float(cl_days),
                        "is_synthetic": True,
                        "provenance_tier": "cleanroom_allowed",
                    }
                )

            prior_lengths.append(float(cl_days))
            prior_dflags.append(int(d_flags))
            cur_day += cl_days

        # Flush subject's weight & tz logs into global columnar buffers
        if subj_wt_days_list:
            nw = len(subj_wt_days_list)
            wt_sids.extend([sid] * nw)
            wt_days.extend(subj_wt_days_list)
            wt_vals.extend(subj_wt_vals_list)
        if subj_tz_days_list:
            nt = len(subj_tz_days_list)
            tz_sids.extend([sid] * nt)
            tz_cidx.extend([-1] * nt)  # cycle_idx intentionally omitted from raw phone tz log
            tz_days.extend(subj_tz_days_list)
            tz_hrs.extend(subj_tz_hrs_list)

    # Assemble DataFrames
    profiles_df = pd.DataFrame(subj_profiles_rows)
    cycles_df = pd.DataFrame(cycle_rows)
    subject_audit_df = pd.DataFrame(subj_audit_rows)
    cycle_audit_df = pd.DataFrame(cycle_audit_rows)
    snapshots_df = pd.DataFrame(snapshot_rows)

    def _days_to_dates(days_list: list[int]) -> list[date]:
        return [anchor + timedelta(days=int(d)) for d in days_list]

    weight_logs_df = pd.DataFrame(
        {
            "global_subject_id": wt_sids,
            "recorded_date": _days_to_dates(wt_days),
            "weight_kg": np.asarray(wt_vals, dtype=np.float32),
        }
    )
    tz_events_df = pd.DataFrame(
        {
            "global_subject_id": tz_sids,
            "observed_date": _days_to_dates(tz_days),
            "tz_shift_hours": np.asarray(np.abs(tz_hrs), dtype=np.float32),
        }
    )
    mucus_daily_df = pd.DataFrame(
        {
            "global_subject_id": mu_sids,
            "cycle_idx_in_run": np.asarray(mu_cidx, dtype=np.int16),
            "recorded_date": _days_to_dates(mu_days),
            "cycle_day": np.asarray(mu_cds, dtype=np.int16),
            "tier": [MUCUS_CODE_TO_LABEL[int(x)] for x in mu_labs],
        }
    )
    ppg_daily_df = pd.DataFrame(
        {
            "global_subject_id": ppg_sids,
            "cycle_idx_in_run": np.asarray(ppg_cidx, dtype=np.int16),
            "recorded_date": _days_to_dates(ppg_days),
            "cycle_day": np.asarray(ppg_cds, dtype=np.int16),
            "bpm": np.asarray(ppg_bpms, dtype=np.float32),
            "sqi": np.asarray(ppg_sqis, dtype=np.float32),
            "accepted": np.asarray(ppg_acc, dtype=bool),
        }
    )

    # Modality-dropout training table (train split ONLY)
    train_snaps = snapshots_df.loc[snapshots_df["split"] == "train"].reset_index(drop=True)
    train_modality_dropout_df = apply_modality_dropout(
        train_snaps,
        seed=cfg.seed + 101,
        skeleton_only_prob=cfg.dropout_skeleton_only_prob,
        modality_keep_prob=cfg.dropout_modality_keep_prob,
    )

    # 8 held-out missingness evaluation suites (test split ONLY, strictly disjoint)
    test_snaps = snapshots_df.loc[snapshots_df["split"] == "test"].reset_index(drop=True)
    benchmarks = build_missingness_benchmarks(test_snaps, seed=cfg.seed + 202)

    return MultiModalCorpus(
        profiles_df=profiles_df,
        cycles_df=cycles_df,
        weight_logs_df=weight_logs_df,
        tz_events_df=tz_events_df,
        mucus_daily_df=mucus_daily_df,
        ppg_daily_df=ppg_daily_df,
        snapshots_df=snapshots_df,
        train_modality_dropout_df=train_modality_dropout_df,
        benchmarks=benchmarks,
        subject_audit_df=subject_audit_df,
        cycle_audit_df=cycle_audit_df,
        config=cfg,
    )


def compute_multimodal_summary_stats(corpus: MultiModalCorpus) -> dict[str, Any]:
    """Compute exact literature-anchor and hygiene verification metrics."""
    prof = corpus.profiles_df
    sa = corpus.subject_audit_df
    ca = corpus.cycle_audit_df
    cyc = corpus.cycles_df
    ppg = corpus.ppg_daily_df
    td = corpus.train_modality_dropout_df

    # S1 calibration stats
    s1_miss_rate = float(prof["s1_typical_cycle_days"].isna().mean())
    s1_miscalib_rate = float(sa["s1_miscalibrated"].mean())

    # #1 disruptor stats
    d_inc = float(ca["audit_has_acute_disruptor"].mean())
    d_sub = ca.loc[ca["audit_has_acute_disruptor"]]
    d_flagged_rate = float(d_sub["audit_disruptor_flagged"].mean()) if len(d_sub) else 0.0

    # #4 timezone stats
    tz_inc = float(ca["audit_has_tz_shift"].mean())

    # #5 mucus stats (peak correlation vs latent ovulation day on peak-present cycles)
    mu_peak_cycles = ca.loc[~ca["mucus_no_peak"] & (ca["true_mucus_peak_cd"] > 0)]
    mucus_r = (
        float(np.corrcoef(mu_peak_cycles["true_mucus_peak_cd"], mu_peak_cycles["latent_ovulation_cd"])[0, 1])
        if len(mu_peak_cycles) >= 5
        else float("nan")
    )
    mucus_no_peak_rate = float(ca["mucus_no_peak"].mean())
    pcos_ca = ca.merge(sa[["global_subject_id", "is_pcos"]], on="global_subject_id", how="left")
    pcos_mp_rate = float(pcos_ca.loc[pcos_ca["is_pcos"], "mucus_has_multipeak"].mean()) if len(pcos_ca) else 0.0

    # #6 PPG stats
    low_sqi_rate = float((ppg["sqi"] < PPG_SQI_THRESHOLD).mean()) if len(ppg) else 0.0
    ppg_acc_rate = float(ppg["accepted"].mean()) if len(ppg) else 0.0

    # Expected daily adherence vs stored PPG rows
    total_cal_days_stored = 0
    stored_sids = set(ppg["global_subject_id"].unique()) if len(ppg) else set()
    if stored_sids:
        total_cal_days_stored = int(cyc.loc[cyc["global_subject_id"].isin(stored_sids), "cycle_length"].sum())
    ppg_non_adherence = 1.0 - (len(ppg) / total_cal_days_stored) if total_cal_days_stored > 0 else 0.0

    # Split subject counts
    split_counts = {
        k: int(prof.loc[prof["split"] == k, "global_subject_id"].nunique())
        for k in ("train", "val", "cal", "test")
    }

    # Modality dropout skeleton-only fraction
    skel_frac = float((td["feat_active_modality_mask"] == 0.0).mean()) if len(td) else 0.0
    mature_frac = float((corpus.snapshots_df["n_hist_completed"] >= 6).mean()) if len(corpus.snapshots_df) else 0.0

    return {
        "split_subject_counts": split_counts,
        "total_cycles": int(len(cyc)),
        "total_snapshots": int(len(corpus.snapshots_df)),
        "mature_snapshot_fraction": round(mature_frac, 4),
        "cold_start_snapshot_fraction": round(1.0 - mature_frac, 4),
        "s1_typical_missing_rate": round(s1_miss_rate, 4),
        "s1_regularity_miscalibration_rate": round(s1_miscalib_rate, 4),
        "disruptor_incidence": round(d_inc, 4),
        "disruptor_flagged_fraction": round(d_flagged_rate, 4),
        "disruptor_unflagged_fraction": round(1.0 - d_flagged_rate, 4),
        "tz_shift_incidence": round(tz_inc, 4),
        "weight_logs_count": int(len(corpus.weight_logs_df)),
        "mucus_daily_count": int(len(corpus.mucus_daily_df)),
        "mucus_peak_ovulation_r": round(mucus_r, 4) if math.isfinite(mucus_r) else None,
        "mucus_no_peak_rate": round(mucus_no_peak_rate, 4),
        "mucus_pcos_multipeak_rate": round(pcos_mp_rate, 4),
        "ppg_daily_count": int(len(ppg)),
        "ppg_low_sqi_rate": round(low_sqi_rate, 4),
        "ppg_accepted_rate": round(ppg_acc_rate, 4),
        "ppg_estimated_non_adherence_rate": round(ppg_non_adherence, 4),
        "train_modality_dropout_rows": int(len(td)),
        "train_modality_dropout_skeleton_only_fraction": round(skel_frac, 4),
        "benchmark_suite_names": list(corpus.benchmarks.keys()),
        "benchmark_rows_per_suite": {k: int(len(v)) for k, v in corpus.benchmarks.items()},
        "has_skip_merge": False,
    }
