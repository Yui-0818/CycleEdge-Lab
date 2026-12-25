# CycleEdge-Lab — Empirical Exploration of On-Device Physiological Cycle Forecasting & Zero-Dependency Edge Deployment

[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm_NC_1.0.0-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](pyproject.toml)
[![Dart 3.14.2 (Zero Runtime Deps)](https://img.shields.io/badge/Dart-3.14.2_Zero_Runtime_Deps-0175C2.svg)](dart_runtime/pubspec.yaml)
[![Tests](https://img.shields.io/badge/Tests-82_Python_+_35_Dart_PASS-brightgreen.svg)](#quick-reproduction)

**English** | **[简体中文](README_zh.md)**

> **NON-MEDICAL & NON-CONTRACEPTIVE DISCLAIMER**: This repository is an independent personal research & engineering exploration for statistical estimation and on-device ML systems study. It is **NOT a medical device** and **MUST NOT** be used for contraception, fertility/conception planning, heart-rate diagnostics, or clinical decision-making.

**CycleEdge-Lab** documents an end-to-end empirical study of building a **100% offline, zero-network, zero-wearable** menstrual cycle forecasting engine targeting **4 GB RAM entry-level smartphones**. Rather than cherry-picking a single best ML run, this project ran **1,301 multi-seed experiments** (5 seeds per config across `CatBoost MultiQuantile`, `LightGBM`, `Linear`, `MLP`, and closed-form Bayesian models), caught three subtle real-world ML bugs on validation before touching blind test data, and shipped a bit-exact, zero-dependency pure-Dart inference & PPG signal-processing runtime.

---

## Why This Exploration & 6 Hard-Won Engineering Lessons

1. **Why 4 ML Residual Families Lost to a 0 KB Closed-Form Bayesian Engine on Real Blind Data**
   - Across 849 v1.0.0 runs (3 iterations) and 452 v2.0.0 runs, biological cycle length exhibits ~74% irreducible within-subject variance. Our closed-form hierarchical Bayesian core (**Age-Stratified Log-NIG + Discounted Huber Welford + Fenton-Wilkinson SkipTrack + Hawkins Dual-Channel CUSUM**, `0 KB` weights, `<= 688 B` state JSON) cut blind real-cohort MAE by **`-0.423 d [-0.644, -0.215]`** and Overdue `+5/+7 d` MAE by **`-40.3%`** vs a standard EMA/Bayesian baseline (`stat_v1`).
   - Meanwhile, all 4 always-on ML residual families (`CatBoost`, `LightGBM`, `Linear`, `MLP`) added `+0.004..+0.009 d` overall error and **`+0.114..+0.133 d` regression at `n >= 6`** on real skeleton-only users. **Lesson**: When empirical blind testing favors a 0 KB closed-form model, ship the simpler winner instead of forcing complexity.

2. **Catching a Silent Quantile Double-Counting Bug Before Unlocking Test Data**
   - In Iteration 1, residual models were trained on `delta_y = y - q50_stat`, but the guardrail added `raw_q[k]` onto `(q_lo_stat, q_50_stat, q_hi_stat)`—double-counting the base interval width and triggering **70% spurious OOD fallbacks (`145/208`)** on `CatBoost`.
   - Re-aligning `delta_offset[k] = raw_q[k] - (q_k_stat - q_50_stat)` inside a type-locked 6-step sequential pipeline eliminated double-counting and dropped OOD trips from **`145/208 -> 0/208`**.

3. **The Selection-Bias Overfitting Trap (`real_only` vs General Population)**
   - Tuning purely on a small NFP clinical cohort (`M = 581`, age 21–39, which under-represents `<24 d` short cycles and PCOS compared to general populations) plus aggressive negative cold-start conformal scaling looked great on validation, but crashed general-population cold-start coverage to **`71.85%`** and degraded PCOS CRPS from `+8.3%` to `-7.7%`.
   - Switching to Joint Sim+Real training with Modality Dropout, preserving Level 0-B cold-start bypass, and adding a sparse-bucket non-shrinking floor (`M_b <= 15`) resolved the trap cleanly.

4. **Integer Calendar Lattice Paradoxes & Automated Zero-Leakage CI Guards**
   - Evaluating `±3 d` hit rate on continuous floats gave a paradox: a worse integer baseline (`28.0`) captured 7 integer calendar bins (`25..31`) while a better continuous predictor (`29.61`) captured only 6 (`27..32`). Evaluating on `round_half_even(pred)` integer dates resolved the artifact completely (`69.8%` vs `67.9%`).
   - Every experiment is gated by **6 automated leakage CI guards** (strict subject disjointness, temporal monotonicity, ongoing-period masking, forbidden post-hoc/BMI column bans, 100% real eval splits, and a **within-subject Permutation Canary**).

5. **Breaking the Calendar Floor Without Wearables: Dual-Regime (`n < 6` vs `n >= 6`) + `signal_aware_only` + 8 Missingness Stress Suites**
   - Pure calendar history hits an information ceiling. We explored **6 zero-hardware / phone-only optional signals** (all skippable or default-OFF Opt-in): `S1` 2-second onboarding prior, `#1` one-tap cycle disruptors, `#3` height-free 90-day relative weight change (`ΔW/W₀`), `#4` zero-permission passive local timezone jump, `#5` Opt-in 3-tier cervical mucus Peak Day, and `#6` Opt-in rear-camera + flash morning PPG RHR (`SQI >= 0.75` Fail-Closed gate).
   - Routing `n < 6` strictly to closed-form Layer 1+2 and gating mature `n >= 6` `PIQB v1 (F=14)` ML with **`signal_aware_only = true`** achieves **exact `0.000 d` real zero-regression** when optional signals are absent, while delivering **`-0.129 d` MAE / `-18.9%` CRPS / `-0.294 d` Irregular & PCOS** on realistic mixed missingness (`M7`).

6. **Zero-Dependency Bit-Exact Edge Deployment (`PIQB v1` + Pure-Dart PPG)**
   - Custom 8-byte aligned Little-Endian `PIQB v1` binary format (`24.21 KB` for `F=7`, `46.69 KB` for `F=14`) + 5-gate Fail-Closed pure-Dart loader (size, SemVer/schema, FIPS 180-4 SHA-256, alignment/finiteness, canary `<= 1e-12`) + Oblivious Cube-Fold exact TreeSHAP + pure-math 30 fps PPG processor.
   - Verified across **1,600 cross-language golden vectors** (`500` v1 adaptive + `500` v1 hybrid + `500` v2 multimodal + `100` PPG waveforms): **`0.000e+0` bit-exact parity** on hybrid trees & PPG BPM, **`0.22–1.34 ms` AOT p99** single inference, **`0.55 ms` AOT p99** for a full 30s (900-sample) PPG trace, and **`16.96 MB` process RSS**.

---

## Empirical Benchmark Tables

### Track 1 — Blind Real Clean-Room Audit (`Utah Creighton`, `M = 111`, `N = 590`, All Optional Signals = `None`)

| Model | Weights | Overall MAE (d) | ΔMAE vs `stat-v1` (95% CI) | `n >= 6` MAE | ±3d Hit | CRPS | Overdue `+5/+7d` MAE | Cross Rate |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `stat_v1` (frozen EMA/Bayesian baseline) | `0 KB` | `3.984` | baseline | `3.151` | `67.9%` | `3.221` | `11.59` | `0.0000` |
| **`v1.0.0 adaptive_v2` (v1 Champion)** | **`0 KB`** | **`3.561`** | **`-0.423 [-0.644, -0.215]`** | **`2.781`** | **`69.8%`** | **`2.775`** | **`6.92 (-40.3%)`** | **`0.0000`** |
| **`v2_layer12_cqr` (v2 Default Champion)** | **`0 KB`** | **`3.561`** | **`-0.423 [-0.644, -0.215]`** | **`2.781`** | **`69.8%`** | `2.854` | `6.92` | **`0.0000`** |
| **`catboost_mq_v2_sa` (`F=14`, `signal_aware_only`)** | `46.69 KB` | **`3.561`** | **`-0.423 [-0.644, -0.215]`** | **`2.781`** | **`69.8%`** | `2.853` | `6.92` | **`0.0000`** |
| Always-on ML (`catboost`/`lgbm`/`linear`/`mlp`) | `0.2–52 KB` | `3.568–3.570` | `-0.415` to `-0.416` | `2.895–2.914` (`+0.11–0.13 d`) | `69.7%` | `2.858–2.860` | `6.92` | `0.0000` |

> **Honest `UNVERIFIED` Disclosure**: External quarantined datasets (`Marquette NFP` `CC-BY-NC-ND-4.0`, blocked by Cloudflare browser challenge; `PhysioNet mcPHASES`, credentialed DUA) are strictly excluded from all training/calibration/weights and explicitly marked **`UNVERIFIED`** (`G-C5`).

### Track 2 — Evidence-Anchored 8-Suite Missingness Benchmark (Synthetic, `M = 3,000` Held-Out Subjects / Suite)

| Suite | `v1_adaptive_v2` MAE / CRPS | `v2_layer12_cqr` MAE / ΔMAE (95% CI) | `v2_layer12_cqr` CRPS / Cov80 | `catboost_mq_v2_sa` MAE / CRPS | Regular vs Irreg/PCOS (`v2_layer12_cqr`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `M0_skeleton_only` (100% missing) | `2.792 / 2.640` | `2.792 / -0.001` | `2.616 / 85.5%` | `2.792 / 2.640` | Zero overfitting |
| `M1_onboarding_only` (`+S1`) | `2.792 / 2.640` | **`2.725 / -0.067 [-0.074, -0.060]`** | `2.560 / 84.7%` | **`2.714 / 2.522`** | `n < 6`: `-0.156 d` cold-start drop |
| `M2_disruptor_only` (`+#1`) | `2.792 / 2.640` | `2.792 / -0.001` | `2.616 / 85.5%` | `2.781 / 2.577` | `0.00 d` shock isolation in unit/golden suite |
| `M3_weight_delta_only` (`+#3`) | `2.792 / 2.640` | `2.792 / -0.001` | `2.616 / 85.5%` | `2.783 / 2.596` | Height-free `ΔW/W₀` variance protection |
| `M4_timezone_only` (`+#4`) | `2.792 / 2.640` | `2.788 / -0.005 [-0.006, -0.003]` | `2.625 / 85.4%` | `2.788 / 2.646` | Zero-permission travel shift robustness |
| `M5_mucus_optin` (`+#5`) | `2.792 / 2.640` | **`2.726 / -0.066 [-0.076, -0.057]`** | **`2.208 (-16.4%) / 82.0%`** | `2.740 / 2.220` | Regular **`-0.053 d`** (no reg.) / PCOS **`-0.140 d`** |
| `M6_ppg_rhr_optin` (`+#6`) | `2.792 / 2.640` | **`2.766 / -0.026 [-0.030, -0.023]`** | `2.528 / 85.3%` | `2.765 / 2.543` | Robust under `±1.8 bpm` noise + 25% SQI drops |
| **`M7_random_partial` (Mixed)** | `2.792 / 2.640` | **`2.663 / -0.129 [-0.140, -0.119]`** | **`2.142 (-18.9%) / 81.6%`** | `2.664 / 2.139` | Regular `-0.106 d` / Irreg & PCOS **`-0.294 d`** |

### Pure-Dart Cross-Language Parity & AOT Benchmarks (`dart_runtime/`, Windows x64)

| Component (Zero External Runtime Deps) | Python ↔ Dart Parity | AOT p50 | AOT p99 | Gate |
| :--- | :--- | ---: | ---: | :---: |
| `AdaptiveV2Engine` (500 vectors) | `max_err = 2.558e-13 d` | `0.138 ms` | **`0.220 ms`** | PASS |
| `HybridEdgeAiEngine` (`PIQB v1 F=7`, 500 + 104 TreeSHAP) | **`0.000e+0 d`** (bit-exact) | `0.960 ms` | **`1.194 ms`** | PASS |
| `PeriodiqV2Engine` (`v2_layer12_cqr` / `catboost_mq_v2_sa`) | `1.421e-14 d` / `6.673e-8 d` | `0.95 ms` | **`1.34 ms` / `1.32 ms`** | PASS |
| `PpgSignalProcessor` (100 waveforms; 30s / 900 samples) | **`bpm 0.000e+0`**, `sqi 5.55e-17` | `0.323 ms` | **`0.547 ms`** | PASS |
| 100-Cycle Replay & Memory (RSS) | Byte-exact JSON (`<= 688 B`) | `1.060 ms` | **`1.295 ms`** | **RSS `16.96 MB`** |

---

## Quick Reproduction

```bash
# 1. Python suite (internal package: periodiq_ml, Python 3.11)
conda create -n periodiq_ml python=3.11 -y
conda run -n periodiq_ml pip install -e ".[dev]"
conda run -n periodiq_ml python -m pytest -v

# 2. Pure-Dart zero-dependency runtime (runs out-of-the-box against tracked pretrained/)
cd dart_runtime
fvm dart analyze
fvm dart test -r compact
```

---

## Deep-Dive Reports & Documentation

- **Full Quantitative Reports**: [v1.0.0 Modeling & Blind Audit](reports/FINAL_QUANTITATIVE_REPORT.md) | [v2.0.0 Dual-Regime Multi-Signal Audit](reports/FINAL_V2_MULTIMODAL_REPORT.md)
- **Architecture & UX Specs**: [ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md) | [Mobile SQLite & Progressive-Disclosure UX Spec](docs/V4_1_0_INTEGRATION_AND_UX_SPEC.md)
- **Model Cards & Frozen Bundles**: [MODEL_CARD_v1.0.0.md](docs/MODEL_CARD_v1.0.0.md) | [MODEL_CARD_v2.0.0.md](docs/MODEL_CARD_v2.0.0.md) | `pretrained/{v1.0.0,v2.0.0}/` (SHA-256 verified)
- **Governance**: [LICENSE](LICENSE) (`PolyForm Noncommercial 1.0.0`) | [NOTICE](NOTICE) | [COMMERCIAL.md](COMMERCIAL.md) | [PRIVACY.md](PRIVACY.md) | [SECURITY.md](SECURITY.md) | [CHANGELOG.md](CHANGELOG.md)
