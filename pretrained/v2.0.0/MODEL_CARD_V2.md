# MODEL_CARD_V2 — PeriodIQ ML v2.0.0 (App v4.1.0 Dual-Regime Multi-Signal Engine)

> **NON-MEDICAL & NON-CONTRACEPTIVE DISCLAIMER (CRITICAL)**  
> This software, its statistical & signal-processing algorithms, and all exported weights are provided **strictly for personal menstrual cycle tracking and statistical estimation**. They are **NOT medical devices** and **MUST NOT** be used for contraception, fertility/conception planning, heart-rate diagnostics, or clinical decision-making.

## 1. Release Architecture & Champion Selection

- **License**: `PolyForm Noncommercial 1.0.0`.
- **Default Production Champion**: **`v2_layer12_cqr`** (Layer 1 `AdaptiveV2Enhanced` + Layer 2 `IntraCycleSignalFusion` + Mondrian CQR-r; **`0 KB` tree weights**, exact `0.000 d` identity fallback to v1.0.0 `statistical_adaptive_v2` when optional signals are absent).
  - Track 1 (Real Clean-Room Utah `test_real`, `M=111, N=590`): exact zero-regression (`ΔMAE = 0.000 d` vs v1.0.0 champion; beats all 4 always-on ML models on real Utah `n >= 6` by `-0.114` to `-0.133 d`).
  - Track 2 (Evidence-Anchored Multi-Modal 8-Suite Held-Out Benchmark, `M=3,000` per suite): best `M5` mucus (`-0.066 d`, `CRPS -16.4%`) and best `M7` random-partial (`-0.129 d`, `CRPS -18.9%`, `Cov80 = 81.6%`, Irregular/PCOS `-0.294 d`).
- **Optional Mature-Regime (`n >= 6`) ML Artifact**: **`catboost_mq_v2_sa`** (`PIQB v1`, `F=14`, `D=5, T=100, K=3`, pure FP32 `weights_v2.piqb` = `47808` bytes / `46.69 KB`, SHA-256 `965469bd3b0b9f519012753f34720197c75b5a99c7b2ea1c5f8493bc3b89f8a8`, `dual_regime_threshold_n = 6`, `signal_aware_only = true`).
  - Guarantees exact `0.000 d` zero-regression on skeleton-only users (`active_modality_mask == 0`) while providing verified `F=14` PIQB v1 mature-history residual inference (`M7 CRPS = 2.139`).

## 2. Clean-Room Real vs. Synthetic Provenance Separation

- **Real Clean-Room Data (Track 1)**: Utah / Creighton Model (`CrMcyclelength_share.csv`, `CC-BY-NC-3.0`, `doi:10.7278/S50d-4gxs-s4hj`, `M = 581` subjects). Strictly separated from synthetic evaluation.
- **Evidence-Anchored Multi-Modal Synthetic Data (Track 2)**: Literature-parameterized biphasic simulator (`10,000` train / `1,500` val / `1,500` cal / `3,000` held-out test subjects across `M0..M7` missingness suites). Strictly synthetic; NEVER conflated with real clinical evaluation.
- **Quarantined External Sources (`G-C5`)**: `Marquette NFP` (`CC-BY-NC-ND-4.0`) and `PhysioNet mcPHASES` (DUA) remain 100% excluded (`0` rows in training/validation/calibration/weights; `UNVERIFIED`).

## 3. On-Device Pure-Dart v2.0 + PPG Parity & Runtime Budget

- **v2.0 Multimodal 500-vector Python↔Dart max error**: `v2_layer12_cqr = 1.421e-14 d (500/500 PASS)`, `catboost_mq_v2_sa = 6.673e-8 d (500/500 PASS, active=245, feat=0.000e+0)`
- **PPG 100-waveform Python↔Dart parity**: `accepted = 100/100 exact (46 accepted, 54 rejected)`, `bpm_max_err = 0.000e+0`, `sqi_max_err = 5.551e-17`
- **AOT Latency (Windows x64)**: `v2_layer12_cqr` p99 `1.341 ms (AOT Win x64, 1000 calls)`, `catboost_mq_v2_sa` p99 `1.319 ms (AOT Win x64, 1000 calls)`, 30s (900-sample) PPG trace p99 `0.547 ms (AOT Win x64, 200 calls)`
- **Memory footprint**: `16.96 MB process RSS (delta 0.01 MB)` (targeting >= 4 GB RAM mobile devices)

