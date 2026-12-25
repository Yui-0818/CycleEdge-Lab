# MODEL_CARD — PeriodIQ On-Device Menstrual Cycle Prediction (v1.0.0)

> **NON-MEDICAL & NON-CONTRACEPTIVE DISCLAIMER (CRITICAL)**  
> This software, its statistical algorithms, and all exported model weights are provided **strictly for personal menstrual cycle tracking and statistical estimation**. They are **NOT medical devices** and **MUST NOT** be used for contraception, fertility/conception planning, or clinical diagnosis. Always consult a qualified healthcare professional for medical advice.

## 1. Release Overview & Empirical Champion Decision

- **License**: `PolyForm Noncommercial 1.0.0` (commercial use prohibited without separate written authorization).
- **Production Champion**: **`statistical_adaptive_v2`** (closed-form Age-Stratified Log-NIG + Discounted Huber Welford + Fenton-Wilkinson SkipTrack + Hawkins Dual-Channel CUSUM).
  - Model weights: **0 KB** (pure closed-form math).
  - Persistent state: `AdaptiveModelState` (`schema_version = 2`), **< 1 KB JSON** (28 scalars + <= 12-cycle ring buffer).
  - Blind `test_real` (`M = 111` subjects, `N = 590` cycles) vs frozen `stat-v1`:
    - `ΔMAE = -0.423 d` (`95% CI [-0.644, -0.215]`)
    - Discrete CRPS: `-13.9%` (`2.707 -> 2.330`)
    - Tail Pinball: `-50.5%` (`1.662 -> 0.823`)
    - Overdue `+5/+7 d` MAE: `-40.3%` (`11.275 -> 6.736`)
    - 80% Integer Coverage: `85.1%` (DR-5 small-stratum CI intersects `[77%, 83%]`; `0.0000` quantile crossings)
- **Experimental Future-Ready Hybrid Bundle**: **`hybrid_mq_residual`** (`CatBoost MultiQuantile`, `D=4, T=100, K=3, F=7, B=3`, pure FP32 `weights.piqb` = `24792` bytes / `24.21 KB`, SHA-256 `c8d9589b1e01cab01680c79c0f849f68c7da3728927d367ec5024a320a5c4222`).
  - Retained as verified end-to-end `PIQB v1` + Mondrian CQR-r + Oblivious Cube-Fold TreeSHAP + 5-gate Fail-Closed infrastructure for future larger clean-room cohorts.
  - On the current Utah clean-room cohort (`M = 581` total, `M_train = 293`), all 4 ML residual families (`CatBoost`, `LightGBM`, `Linear`, `MLP`) were slightly worse than closed-form `statistical_adaptive_v2` on blind `test_real` (`ΔMAE +0.004 to +0.009 d`, `ΔCRPS +0.044 to +0.076`), so `statistical_adaptive_v2` is promoted as the v1.0.0 champion to prevent small-sample overfitting.

## 2. Clean-Room Data Provenance & Attribution (Gate G-A1)

All training, validation, and calibration artifacts were produced strictly inside the clean-room allowlist:

| Dataset | Role | License | Attribution / Verification |
| :--- | :--- | :--- | :--- |
| **PeriodIQ Biphasic Physiological Synthetic Corpus (`synthetic_biphasic_v1`)** | `train_synthetic` only (`12,500` subj, `130,576` cycles) | `PolyForm-Noncommercial-1.0.0` | Parameterized strictly from published aggregate literature statistics (Bull et al. 2019, Soumpasis et al. 2020, Tatsumi et al. 2020, AWHS 2023). Zero individual records. |
| **Utah / Creighton Model Cycle Length Dataset (`CrMcyclelength_share.csv`)** | Subject-disjoint `50/15/15/20` (`train/val/cal/test_real`, `581` subj, `3,324` rows) | `CC-BY-NC-3.0` (live-verified on Utah Hive record `3zhb1-48n69`) | Stanford, J. B. et al., The Hive, University of Utah (`doi:10.7278/S50d-4gxs-s4hj`). SHA-256: `ad67a3eed731a038d6502a1eb42a9dcddf8f6c69a607a61b85f3798198043dac`. Compatible with `PolyForm-Noncommercial-1.0.0`. |

**Strictly Excluded / Quarantined Sources (0 rows in training/validation/calibration/weights)**:
- `Marquette NFP` (`CC-BY-NC-ND-4.0`, NoDerivatives) — physically isolated; currently `UNVERIFIED` (`G-C5`) due to Cloudflare browser challenge on `epublications.marquette.edu` (automated bypass prohibited).
- `PhysioNet mcPHASES` (credentialed DUA) — physically isolated; `UNVERIFIED` (`G-C5`).
- Personal user data (`PeriodIQ/个人数据/`) — strictly untouched.

## 3. Known Limitations & Honest Audit Verdict

- **Overall Automated P0 Gate Verdict**: **`NO-GO`** under strict un-relaxed DR-5 thresholds, specifically due to:
  1. `G-C5` quarantine blind datasets (`UNVERIFIED` — external access gates).
  2. `G-D1` adversarial stress tests `ST-03` (`PCOS false-skip rate = 18.8%` vs `<= 10%` ceiling) and `ST-05` (`unannotated +6..+13d shock drift = 0.54 d` vs `<= 0.50 d`; post-`softReset` `g(n_eff) = 0.277` vs `<= 0.20` — algebraically inherent to `rho_reset = 0.20` on steady-state `n_kish = 15.67`).
  3. Small real-cohort size (`M = 581` Utah NFP couples, age 21–39, under-representing `<24 d` short cycles and adolescents/perimenopause compared to general population).

## 4. On-Device Cross-Language Parity & Runtime Budget

- **Adaptive v2 500-vector Python↔Dart max error**: `2.558e-13 d (500/500 PASS)`
- **Hybrid PIQB v1 500-vector Python↔Dart max error**: `0.000e+0 d bit-for-bit (500/500 PASS)`
- **TreeSHAP Cube-Fold Python↔Dart max error**: `0.000e+0 (104/104 PASS, max_add_err=7.105e-15)`
- **Latency (Windows x64)**: Adaptive v2 p99 `0.220 ms (AOT Win x64, 1000 calls)`, Hybrid p99 `1.194 ms (AOT Win x64, 1000 calls)`, 100-cycle replay p99 `1.295 ms (AOT Win x64, 200 calls)`
- **Memory footprint**: `16.46 MB process RSS (delta 0.02 MB)` (targeting >= 4 GB RAM entry-level mobile devices)

