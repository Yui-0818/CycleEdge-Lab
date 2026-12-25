# Architecture Decisions — PeriodIQ ML (`v1.0.0` & `v2.0.0`)

This document summarizes the key engineering and scientific decisions governing PeriodIQ ML.

## 1. Blueprint Conflict Resolutions (#1–#9)

| # | Decision Area | Final Resolution |
| -: | :--- | :--- |
| 1 | `stat.cld_med` semantics | Strictly defined as `median(|y_k - y_{k-1}|)` in the `variability` family (canary `~2.0`, not `28.0`). |
| 2 | State class naming | v2 state is named **`AdaptiveModelState`** (`schema_version = 2`), never colliding with PeriodIQ v1's frozen `StatisticalModelState`. |
| 3 | Clean-room boundary (G-A1) | Training/val/cal strictly restricted to literature-parameterized synthetic corpora + Utah/Creighton (`CC-BY-NC-3.0`, compatible with `PolyForm-NC 1.0.0`). Non-derivative (`Marquette NFP`) and DUA (`mcPHASES`) sources are strictly quarantined (`0` rows in weights). |
| 4 | Target interval alignment | Unified 80% target interval: residual heads `[0.10, 0.50, 0.90]`, base cold-start asymmetric `[q12, q50, q92]` (`alpha_lo=0.12, alpha_hi=0.08`) or symmetric `[q10, q50, q90]`. |
| 5 | Smooth gating `g(n_eff)` | Kish effective sample size `n_eff = W1^2 / W2` driving cubic Hermite smoothstep `3u^2 - 2u^3` on `u = clip((n_eff - 2)/5, 0, 1)`. |
| 6 | Splits & small-bucket CQR-r | Subject-disjoint `50% Train / 15% Val / 15% Cal / 20% Test`; Dunn user-equal-weight CDF pooling with smooth global shrinkage (`w_b = M_b/(M_b+30)`) and non-shrinking floor for sparse buckets (`M_b <= 15`). |
| 7 | PIQB v1 precision & `lambda_var` | Default native FP32 thresholds + FP32 leaves (`leaf_dtype = 2`, 8-byte aligned); `CalibrationCQR` global slot 0 stores `lambda_var = 0.20`. |
| 8 | Versioning & 4-state fallback | Standardized `engine_id`, `model_version`, and `audit_schema: 2` across Level 0 / 0-B / 1 / 2 degradation states. |
| 9 | Deprecated approaches | Retired `m2cgen` static codegen, 5/7/14-day symptom rolling windows, and HSMM in favor of `PIQB v1` + causal features. |

## 2. Empirical Capacity Flexibility (D-10)
`PIQB v1` supports arbitrary `(T, D, K, F, B)` dimensions. Model capacity and promotion are governed strictly by multi-seed empirical generalization on blind held-out data and 4 GB RAM mobile device latency/memory budgets—never dogma.

## 3. Dual-Regime Multi-Signal Architecture (D-12, v2.0.0 / App v4.1.0)
- **Regime A (`n < 6`)**: Closed-form Layer 1 (`AdaptiveV2Enhanced`) + Layer 2 (`IntraCycleSignalFusion`) with zero tree contribution.
- **Regime B (`n >= 6`)**: Empirical comparison of Layer 1+2 vs `F=14` `PIQB v1` residual ML trained with Modality Dropout.
- **Approved 6 Zero-Hardware Signals**: `S1` onboarding prior, `#1` disruptor bitmask, `#3` height-free 90-day relative weight change, `#4` zero-permission timezone jump, `#5` default-OFF opt-in 3-tier mucus, `#6` default-OFF opt-in camera+flash PPG (`SQI >= 0.75`). (`#2 lifecycle_state` is intentionally deferred.)
- **Zero-Regression Guarantee**: When all optional signals are omitted/null, v2.0 degrades identically (`0.000 d`) to v1.0.0 `statistical_adaptive_v2`.
