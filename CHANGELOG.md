# Changelog

All notable changes to **CycleEdge-Lab** (https://github.com/Yui-0818/CycleEdge-Lab) are documented in this file.

## [2.0.0] — 2026-12-25 (Dual-Regime Multi-Signal & PPG Release)

### Added
- **Dual-Regime Multi-Signal Architecture** (`n < 6` closed-form Layer 1+2 Bayesian fusion vs `n >= 6` mature `F=14` residual ML):
  - **6 Zero-Hardware / Phone-Only Optional Signals** (`configs/feature_schema_v2.yaml`, `contracts/schema_v2.py`): `S1` cold-start self-report prior, `#1` one-tap cycle disruptor flags bitmask, `#3` height-free 90-day relative weight change (`ΔW/W₀`), `#4` zero-permission passive local timezone jump, `#5` default-OFF opt-in 3-tier cervical mucus Peak Day detector, `#6` default-OFF opt-in rear-camera + flash morning PPG RHR processor (`SQI >= 0.75` Fail-Closed gate).
  - **Zero-Dependency Pure-Math PPG Processor** (`ppg_signal_processor.py` & `dart_runtime/lib/core/ppg_signal_processor.dart`): 100/100 Python↔Dart waveform parity (`max_bpm_err = 0.000e+0`, `max_sqi_err = 5.551e-17`, 30s trace AOT p99 `0.547 ms`).
  - **Dual-Track Evaluation & 452-Run Colab Pro 5-Seed Race**: Track 1 real Utah exact `0.000 d` zero-regression + Track 2 8-suite missingness benchmarks (`M0..M7`, `M = 3,000` held-out subjects/suite).
  - **Pretrained Release `pretrained/v2.0.0/`**: default production champion **`v2_layer12_cqr`** (`0 KB` tree weights; `M7` `ΔMAE = -0.129 d`, `CRPS -18.9%`, `Cov80 = 81.6%`, AOT p99 `1.341 ms`) + optional mature **`catboost_mq_v2_sa`** (`46.69 KB` `F=14` `PIQB v1`, `signal_aware_only = true`, 500/500 Dart parity `6.673e-8 d`, AOT p99 `1.319 ms`).
  - **App v4.1.0 Integration & UX Spec** (`docs/V4_1_0_INTEGRATION_AND_UX_SPEC.md`): SQLCipher `PRAGMA user_version = 2` DDL, Astral liquid-glass progressive-disclosure UX, Android Camera2/SQI handoff, Privacy Gate v2 checklist.

### Preserved
- **100% Zero Regression on v1.0.0**: All v1.0.0 engines, `G-V2-01..06` golden vectors, `pretrained/v1.0.0/`, 52 Python v1 tests, and 29 Dart v1 tests remain untouched and green.

---

## [1.0.0] — 2026-12-25 (Target: PeriodIQ App v4.0.1)

### Added
- **Clean-Room Foundation & Leakage Guards**: Subject-disjoint `50/15/15/20` real Utah split (`CC-BY-NC-3.0`), biphasic physiological synthetic simulator (13/13 physiological gates PASS), and 6 mandatory leakage CI assertions.
- **Adaptive Statistical Core (`statistical_adaptive_v2`)**: 9-stratum age-interpolated Log-NIG prior, discounted dual-threshold Huber Welford, Fenton-Wilkinson SkipTrack, Hawkins dual-channel CUSUM soft-reset, `< 1 KB` `AdaptiveModelState` (`schema_version = 2`), and exact 1:1 frozen `stat-v1` baseline port.
- **PIQB v1 Aligned Binary Format & Pure-Dart Runtime**: 8-byte aligned Little-Endian `weights.piqb` (`24.21 KB` FP32), 5-gate Fail-Closed SHA-256 + canary validator, locked 6-step pre-CQR clipping + Mondrian CQR-r pipeline, Oblivious Cube-Fold exact TreeSHAP (`max_err = 0.000e+0`).
- **Empirical Champion Selection (849 runs across 3 iterations)**: Promoted **`statistical_adaptive_v2`** (`ΔMAE = -0.423 d [-0.644, -0.215]` vs `stat-v1`, Overdue `+5/+7 d` MAE `-40.3%`, 500/500 Dart parity `2.558e-13 d`, AOT p99 `0.220 ms`, RSS `16.46 MB`).
