# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Biphasic physiological synthetic menstrual cycle corpus simulator.

Anchored strictly on published summary statistics from:
- Bull et al. (2019), 612,613 ovulatory cycles, 124,648 women
- Soumpasis et al. (2020), 75,981 LH-validated cycles
- Tatsumi et al. (2020), 6,000,000 cycles, 310,000 Japanese women
- AWHS / Li et al. (2023), 165,668 cycles, 12,608 women
- Masarotto & Scarpa (2010), lag-1 negative autocorrelation
- Li et al. (2020) & Pierson et al. (2021) daily symptom phase profiles
- Duttweiler et al. (2024/2025) SkipTrack missing-log merger (c >= 2)

Physical isolation wall:
- Latent height, BMI, follicular/luteal lengths, ovulation day, PCOS indicator,
  and skip count `c` exist ONLY in `audit_df` for `validate_simulator.py`.
- Client-visible `cycles_df` and `daily_df` expose ONLY PeriodIQ v4.0.0 fields
  (no height, no BMI, no ovulation, no BBT/LH/mucus).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from periodiq_ml.data.etl_cleanroom import ALLOWED_CYCLE_COLUMNS, assert_clean_schema


@dataclass(frozen=True)
class SimulatorConfig:
    """Hyperparameters anchored to epidemiological literature."""

    n_subjects: int = 12500
    min_cycles_per_subject: int = 8
    max_cycles_per_subject: int = 16
    seed: int = 20261225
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
    acute_anomaly_prob: float = 0.02
    # SkipTrack population mean categorical probs for c in {1, 2, 3, 4} (~12% total skip)
    skip_probs: tuple[float, float, float, float] = (0.88, 0.095, 0.020, 0.005)
    # Daily record modality mixture: 40% skeleton / 45% Regime A / 15% Regime B
    regime_skeleton_prob: float = 0.40
    regime_a_prob: float = 0.45
    regime_b_prob: float = 0.15
    # Generate daily rows for a bounded subset if corpus is very large (keep memory crisp)
    max_daily_subjects: int = 2000


@dataclass
class SyntheticCorpus:
    """Isolated outputs of the biphasic simulator."""

    cycles_df: pd.DataFrame  # Strictly PeriodIQ client-visible observations (post-skip)
    daily_df: pd.DataFrame  # Strictly PeriodIQ DailyRecord-compatible MNAR observations
    audit_df: pd.DataFrame  # Latent truth for validate_simulator.py ONLY (never train!)
    config: SimulatorConfig


def _age_follicular_delta(age: np.ndarray) -> np.ndarray:
    """Non-monotonic age curve on follicular mean (Bull 2019 + Tatsumi 2020 + AWHS 2023).

    Anchored around age 30 = 0.0 offset:
    - 15 -> 23: rises smoothly to peak (~ +1.35 d relative to age 30)
    - 23 -> 45: linear -0.185 d/yr
    - > 45: rebounds +0.55 d/yr (perimenopause transition)
    Zero calendar seasonality (Tatsumi 2020).
    """
    delta = np.empty_like(age, dtype=np.float64)
    # Reference value at age 23 relative to 30 is +0.185 * (30 - 23) = +1.295
    peak_23 = 0.185 * (30.0 - 23.0)
    trough_45 = -0.185 * (45.0 - 30.0)

    mask_teen = age < 23.0
    mask_mid = (age >= 23.0) & (age <= 45.0)
    mask_peri = age > 45.0

    # Smooth quadratic rise from age 15 (peak - 1.4d) to age 23 (peak)
    u = np.clip((age[mask_teen] - 15.0) / 8.0, 0.0, 1.0)
    delta[mask_teen] = (peak_23 - 1.40) + 1.40 * (2.0 * u - u * u)
    delta[mask_mid] = -0.185 * (age[mask_mid] - 30.0)
    delta[mask_peri] = trough_45 + 0.55 * (age[mask_peri] - 45.0)
    return delta


def _age_variance_mult(age: np.ndarray) -> np.ndarray:
    """U-shaped age multiplier on within-subject follicular variance (AWHS 2023 + Tatsumi 2020)."""
    mult = np.ones_like(age, dtype=np.float64)
    mult = np.where(age < 25.0, 1.15, mult)
    mult = np.where((age >= 25.0) & (age < 30.0), 1.02, mult)
    mult = np.where((age >= 30.0) & (age < 35.0), 0.96, mult)
    mult = np.where((age >= 35.0) & (age < 40.0), 0.90, mult)
    mult = np.where((age >= 40.0) & (age < 45.0), 1.10, mult)
    mult = np.where((age >= 45.0) & (age < 50.0), 1.45, mult)
    mult = np.where(age >= 50.0, 2.80, mult)
    return mult


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _compute_causal_anomalies_fast(
    subject_ids: np.ndarray,
    cycle_lengths: np.ndarray,
    threshold_days: float = 14.0,
) -> np.ndarray:
    """Vector-friendly strict causal anomaly flag using only prior cycles in subject."""
    n = len(cycle_lengths)
    flags = np.zeros(n, dtype=bool)
    past: list[float] = []
    prev_sid = None
    for i in range(n):
        sid = subject_ids[i]
        if sid != prev_sid:
            past.clear()
            prev_sid = sid
        val = cycle_lengths[i]
        if np.isfinite(val):
            if past:
                med = float(np.median(past))
                flags[i] = abs(val - med) > threshold_days
            if 7.0 <= val <= 90.0:
                past.append(float(val))
    return flags


def generate_synthetic_corpus(config: SimulatorConfig | None = None) -> SyntheticCorpus:
    """Generate a deterministic biphasic hierarchical synthetic corpus."""
    cfg = config or SimulatorConfig()
    rng = np.random.default_rng(cfg.seed)
    n_subj = cfg.n_subjects

    # Sample subject-level demographics & latent physiology
    # Age distribution spanning reproductive lifespan (15..52, concentrated 20..42)
    age_entry = np.clip(rng.normal(30.5, 7.8, size=n_subj), 15.0, 52.0)
    is_east_asian = rng.random(n_subj) < cfg.east_asian_fraction
    is_pcos = rng.random(n_subj) < cfg.pcos_fraction

    # Latent height & BMI (STRICTLY DROPPED before building cycles_df)
    latent_height_m = np.where(
        is_east_asian,
        rng.normal(1.59, 0.055, size=n_subj),
        rng.normal(1.65, 0.065, size=n_subj),
    )
    latent_height_m = np.clip(latent_height_m, 1.42, 1.92)
    latent_bmi = np.clip(rng.lognormal(np.log(23.2), 0.22, size=n_subj), 16.0, 48.0)
    weight_kg = np.round(latent_bmi * (latent_height_m**2), 1)
    weight_kg = np.clip(weight_kg, 35.0, 175.0)
    # Realistic partial profile missingness (25% age missing, 30% weight missing)
    age_missing_mask = rng.random(n_subj) < 0.05
    weight_missing_mask = rng.random(n_subj) < 0.15

    # BMI physiological effect on follicular mean (AWHS: severe obesity +1.54d, East Asian attenuated 0.35)
    bmi_excess = np.clip((latent_bmi - 24.0) / 16.0, -0.3, 1.8)
    bmi_shift = 1.45 * bmi_excess * np.where(is_east_asian, 0.35, 1.0)

    # Subject follicular baseline mean (days), anchored on Bull 2019 (16.9 +/- 5.3)
    # Right-skewed log-normal between-subject variation prevents excess <22d cycles.
    # Non-PCOS non-EA ~16.9d mean -> +12.45 luteal = ~29.35d total
    base_f_days = (
        16.80
        + _age_follicular_delta(age_entry)
        + np.where(is_east_asian, cfg.east_asian_follicular_shift_days, 0.0)
        + bmi_shift
    ) * rng.lognormal(0.0, 0.155, size=n_subj)
    base_f_days = np.clip(base_f_days, 10.0, 34.0)

    # Convert to log-normal location parameter mu_F and within-subject log-std sigma_F
    # Healthy within-subject SD anchored to Bull 2019 (2.6 d)
    sigma_f_within = np.clip(
        rng.lognormal(np.log(0.092), 0.32, size=n_subj) * _age_variance_mult(age_entry),
        0.04,
        0.34,
    )
    # East Asian slightly higher variability (+8.9% per AWHS)
    sigma_f_within = np.where(is_east_asian, sigma_f_within * 1.045, sigma_f_within)

    # PCOS long-tail shift & variance amplification
    pcos_log_shift = rng.normal(cfg.pcos_log_mu_shift, cfg.pcos_log_mu_shift_sd, size=n_subj)
    mu_f_log = np.log(base_f_days) - 0.5 * (sigma_f_within**2)
    mu_f_log = np.where(is_pcos, mu_f_log + pcos_log_shift, mu_f_log)
    sigma_f_within = np.where(
        is_pcos,
        np.clip(sigma_f_within * cfg.pcos_within_sd_mult, 0.15, 0.50),
        sigma_f_within,
    )

    # Latent luteal parameters (Bull 2019: 12.4 +/- 2.4; Soumpasis 2020: 12.77 +/- 1.86)
    u_luteal = np.clip(rng.normal(cfg.luteal_mean, cfg.luteal_between_sd, size=n_subj), 8.5, 16.5)
    sigma_luteal = np.clip(
        rng.normal(cfg.luteal_within_sd_mean, cfg.luteal_within_sd_sd, size=n_subj), 0.55, 2.40
    )

    # Period duration baseline (Bull 2019: 4.0 +/- 1.5 d; 4.2 -> 3.7 from 18-24 to 40-45)
    u_bleed = np.clip(4.2 - 0.022 * (age_entry - 20.0) + rng.normal(0.0, 1.05, size=n_subj), 2.0, 8.5)

    # Modality regime assignment (40% skeleton, 45% Regime A, 15% Regime B)
    reg_draw = rng.random(n_subj)
    regime_arr = np.where(
        reg_draw < cfg.regime_skeleton_prob,
        "skeleton_only",
        np.where(reg_draw < cfg.regime_skeleton_prob + cfg.regime_a_prob, "regime_a", "regime_b"),
    )

    # Individual skip-rate heterogeneity around population categorical probs (~12% total skip)
    skip_base = np.array(cfg.skip_probs, dtype=np.float64)
    skip_base /= skip_base.sum()
    subj_skip_scale = np.clip(rng.lognormal(0.0, 0.45, size=n_subj), 0.2, 2.5)

    # Generate variable number of TRUE cycles per subject so post-skip counts stay realistic
    n_true_per_subj = rng.integers(
        cfg.min_cycles_per_subject,
        cfg.max_cycles_per_subject + 1,
        size=n_subj,
    )
    total_true = int(n_true_per_subj.sum())

    # Build latent cycle arrays efficiently
    rho1 = cfg.ar1_rho
    ar_scale = np.sqrt(max(0.0, 1.0 - rho1 * rho1))
    start_anchor = date(2020, 1, 1)

    audit_records: dict[str, list[Any]] = {
        "global_subject_id": [],
        "true_cycle_idx": [],
        "age_entry": [],
        "is_east_asian": [],
        "is_pcos": [],
        "latent_height_m": [],
        "latent_bmi": [],
        "weight_kg": [],
        "follicular_days": [],
        "luteal_days": [],
        "true_cycle_length": [],
        "true_period_days": [],
        "is_acute_anomaly": [],
        "regime": [],
    }

    obs_rows: list[dict[str, Any]] = []
    daily_rows: list[dict[str, Any]] = []

    # Vectorize raw innovations for speed
    z_f_all = rng.standard_normal(total_true)
    z_l_all = rng.standard_normal(total_true)
    z_b_all = rng.standard_normal(total_true)
    anom_draw_all = rng.random(total_true)
    anom_shift_all = rng.choice([-1.0, 1.0], size=total_true) * rng.uniform(7.0, 16.0, size=total_true)
    skip_draw_all = rng.random(total_true)

    offset = 0
    for s in range(n_subj):
        k = int(n_true_per_subj[s])
        sid = f"syn_{s:06d}"
        zf = z_f_all[offset : offset + k]
        zl = z_l_all[offset : offset + k]
        zb = z_b_all[offset : offset + k]
        ad = anom_draw_all[offset : offset + k]
        ash = anom_shift_all[offset : offset + k]
        sd_raw = skip_draw_all[offset : offset + k]
        offset += k

        # AR(1) negative lag-1 autocorrelation on follicular innovation
        eps = np.empty(k, dtype=np.float64)
        eps[0] = zf[0]
        for t in range(1, k):
            eps[t] = rho1 * eps[t - 1] + ar_scale * zf[t]

        f_days = np.exp(mu_f_log[s] + sigma_f_within[s] * eps)
        f_days = np.clip(f_days, 7.0, 75.0)
        f_bar = float(np.exp(mu_f_log[s] + 0.5 * sigma_f_within[s] ** 2))

        l_days = (
            u_luteal[s]
            + cfg.luteal_follicular_coupling * (f_days - f_bar)
            + sigma_luteal[s] * zl
        )
        l_days = np.clip(l_days, 6.0, 19.0)

        y_true = np.rint(f_days + l_days)
        is_anom = ad < cfg.acute_anomaly_prob
        y_true = np.where(is_anom, np.clip(y_true + np.rint(ash), 14.0, 90.0), y_true)
        y_true = np.clip(y_true, 12.0, 90.0)

        # Period days with weak cycle-length effect (Bull 2019)
        cl_bleed_adj = np.where(y_true <= 20.0, -0.5, np.where(y_true >= 36.0, 0.2, 0.0))
        p_days = np.rint(np.clip(u_bleed[s] + cl_bleed_adj + 0.75 * zb, 2.0, 10.0)).astype(int)

        # Store latent audit rows (never exported to training!)
        audit_records["global_subject_id"].extend([sid] * k)
        audit_records["true_cycle_idx"].extend(range(k))
        audit_records["age_entry"].extend([float(age_entry[s])] * k)
        audit_records["is_east_asian"].extend([bool(is_east_asian[s])] * k)
        audit_records["is_pcos"].extend([bool(is_pcos[s])] * k)
        audit_records["latent_height_m"].extend([float(latent_height_m[s])] * k)
        audit_records["latent_bmi"].extend([float(latent_bmi[s])] * k)
        audit_records["weight_kg"].extend([float(weight_kg[s])] * k)
        audit_records["follicular_days"].extend(f_days.tolist())
        audit_records["luteal_days"].extend(l_days.tolist())
        audit_records["true_cycle_length"].extend(y_true.tolist())
        audit_records["true_period_days"].extend(p_days.tolist())
        audit_records["is_acute_anomaly"].extend(is_anom.tolist())
        audit_records["regime"].extend([str(regime_arr[s])] * k)

        # Individual SkipTrack probabilities
        p_skip_total = float(np.clip((1.0 - skip_base[0]) * subj_skip_scale[s], 0.02, 0.30))
        tail_weights = skip_base[1:] / skip_base[1:].sum()
        p_vec = np.array(
            [1.0 - p_skip_total, *(p_skip_total * tail_weights)], dtype=np.float64
        )
        cdf = np.cumsum(p_vec)

        # Merge c consecutive true cycles into observed client spans
        cur_date = start_anchor + timedelta(days=int(rng.integers(0, 60)))
        t_ptr = 0
        obs_idx = 0
        subj_has_daily = str(regime_arr[s]) != "skeleton_only"
        subj_collect_daily = subj_has_daily and (s < cfg.max_daily_subjects)
        subj_age_out = np.nan if age_missing_mask[s] else round(float(age_entry[s]), 2)
        subj_wt_out = np.nan if weight_missing_mask[s] else float(weight_kg[s])

        # Subject-level daily check-in logit intercept (40-70% MNAR missingness)
        alpha_log = float(rng.normal(-0.55 if regime_arr[s] == "regime_a" else -1.15, 0.65))
        n_menses_days_total = 0
        n_menses_days_logged = 0

        while t_ptr < k:
            u = float(sd_raw[t_ptr])
            c = int(np.searchsorted(cdf, u) + 1)
            c = min(c, k - t_ptr)
            y_obs = float(np.sum(y_true[t_ptr : t_ptr + c]))
            pd_obs = int(p_days[t_ptr])
            anom_obs = bool(is_anom[t_ptr])
            p_end = cur_date + timedelta(days=pd_obs - 1)

            # Apply G1 hard legal range [7, 90]
            cl_out = y_obs if (7.0 <= y_obs <= 90.0) else np.nan

            # Optional MNAR daily symptom generation for bounded subset
            if subj_collect_daily:
                cycle_len_days = int(round(y_obs))
                is_reg_a = regime_arr[s] == "regime_a"
                for d in range(cycle_len_days):
                    is_menses = d < pd_obs
                    is_pms = (cycle_len_days - 4) <= d < cycle_len_days
                    is_ov = abs(d - int(round(f_days[t_ptr]))) <= 1
                    # Regime A (v4.0.0 DailyPutGate): only menses days (+ yesterday/today window)
                    if is_reg_a and not is_menses:
                        continue
                    # Flow (menses only)
                    if is_menses:
                        flow_mu = 7.2 * np.exp(-0.42 * max(0, d - 0.5))
                        flow_val = int(np.clip(round(flow_mu + rng.normal(0.0, 1.3)), 1, 10))
                    else:
                        flow_val = 1
                    # Pain probability by phase
                    p_pain = 0.78 if is_menses else (0.42 if is_pms else (0.22 if is_ov else 0.08))
                    pain_present = bool(rng.random() < p_pain)
                    if pain_present:
                        pain_base = 5.8 if (is_menses and d <= 1) else (4.2 if is_menses else 3.6)
                        pain_lvl: int | None = int(
                            np.clip(round(pain_base + rng.normal(0.0, 1.7)), 1, 10)
                        )
                    else:
                        pain_lvl = None
                    # Mood phase wave (Pierson 2021) + high day-to-day noise (sigma=1.6)
                    phase_wave = (
                        -0.8 if (is_pms or (is_menses and d <= 1)) else (0.5 if is_ov else 0.0)
                    )
                    mood_val = int(np.clip(round(6.0 + phase_wave + rng.normal(0.0, 1.6)), 1, 10))
                    # MNAR logit logging probability
                    pain_term = (pain_lvl if pain_lvl is not None else 0) * 0.14
                    flow_term = (flow_val if is_menses else 0) * 0.09
                    logit = (
                        alpha_log
                        + (1.05 if is_menses else 0.0)
                        + (0.45 if is_pms else 0.0)
                        + flow_term
                        + pain_term
                        + 0.08 * (5.5 - mood_val)
                    )
                    logged = bool(rng.random() < _sigmoid(np.array([logit]))[0])
                    if is_menses:
                        n_menses_days_total += 1
                        if logged:
                            n_menses_days_logged += 1
                    if logged:
                        daily_rows.append(
                            {
                                "global_subject_id": sid,
                                "record_date": cur_date + timedelta(days=d),
                                "pain_present": pain_present,
                                "pain_level": float(pain_lvl) if pain_lvl is not None else np.nan,
                                "flow_level": flow_val,
                                "mood_level": mood_val,
                                "regime": str(regime_arr[s]),
                                "is_menses_day": is_menses,
                            }
                        )

            obs_rows.append(
                {
                    "global_subject_id": sid,
                    "cohort_id": "synthetic_biphasic_v1",
                    "run_id": f"{sid}_r0",
                    "cycle_idx_in_run": obs_idx,
                    "cycle_number_raw": obs_idx + 1,
                    "period_start": cur_date,
                    "period_end": p_end,
                    "cycle_length": cl_out,
                    "period_days": float(pd_obs),
                    "is_anomalous_raw": anom_obs,
                    "is_anomalous_causal": False,
                    "age_at_entry": subj_age_out,
                    "age_missing": int(age_missing_mask[s]),
                    "weight_kg": subj_wt_out,
                    "weight_missing": int(weight_missing_mask[s]),
                    "is_synthetic": True,
                    "provenance_tier": "cleanroom_allowed",
                    "conception_cycle": False,
                    "right_censored": bool(np.isnan(cl_out)),
                    "has_daily_history": int(subj_has_daily),
                    "menses_checkin_rate": np.nan,
                    "g5_period_days_anomaly": False,
                }
            )
            cur_date = cur_date + timedelta(days=int(round(y_obs)))
            obs_idx += 1
            t_ptr += c

        if subj_collect_daily and n_menses_days_total > 0:
            rate = n_menses_days_logged / n_menses_days_total
            for idx_back in range(len(obs_rows) - 1, -1, -1):
                if obs_rows[idx_back]["global_subject_id"] != sid:
                    break
                obs_rows[idx_back]["menses_checkin_rate"] = round(rate, 4)

    cycles_df = pd.DataFrame(obs_rows, columns=list(ALLOWED_CYCLE_COLUMNS))
    cycles_df["is_anomalous_causal"] = _compute_causal_anomalies_fast(
        cycles_df["global_subject_id"].to_numpy(),
        cycles_df["cycle_length"].to_numpy(dtype=np.float64),
    )
    assert_clean_schema(cycles_df, allow_quarantine=False)

    daily_df = pd.DataFrame(daily_rows)
    audit_df = pd.DataFrame(audit_records)

    return SyntheticCorpus(
        cycles_df=cycles_df,
        daily_df=daily_df,
        audit_df=audit_df,
        config=cfg,
    )
