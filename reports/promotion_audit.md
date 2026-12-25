# PeriodIQ ML — Phase 2 Promotion Gate Audit

- **Generated (UTC)**: `2026-12-25T07:12:13.133761+00:00`
- **Evaluation split**: `test_real` (`M_subjects = 111`, `N_cycles = 590`)
- **Empirical champion candidate**: **`adaptive_v2`**
- **Overall decision**: **`NO-GO`**

> **Scientific honesty notice**: `G-C5` external quarantine blind tests remain strictly labeled `UNVERIFIED` whenever quarantined datasets (`Marquette NFP`, `PhysioNet mcPHASES`) are unavailable. Any synthetic domain-shift OOD results are reported separately under `auxiliary_synthetic_ood` and are never conflated with `G-C5`.

## 1. Head-to-Head Comparison (Subject-Equal-Weighted, Day-1 + Overdue +5/+7d)

| Model | Day-1 MAE (d) | ΔMAE vs stat-v1 (95% CI) | ΔMAE vs v2 (95% CI) | ±3d Hit | CRPS_disc | Tail Pinball | 80% Int Cov (M, track) | PIT max-dev | Cost(1:1.5) | Cost(1:2.0) | Overdue +5/+7d MAE | Cross Rate |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `stat_v1` | 3.984 | n/a | 0.423 [0.215, 0.644] | 0.679 | 3.221 | 1.216 | 0.875 (M=111, small_sample) | 0.0954 | 0.977 | 1.254 | 11.59 | 0.0000 |
| `adaptive_v2` | 3.561 | -0.423 [-0.644, -0.215] | 0.000 [0.000, 0.000] | 0.698 | 2.775 | 1.003 | 0.851 (M=111, small_sample) | 0.0553 | 1.206 | 1.552 | 6.92 | 0.0000 |
| `adaptive_v2_cqr` | 3.561 | -0.423 [-0.644, -0.215] | 0.000 [0.000, 0.000] | 0.698 | 2.817 | 1.005 | 0.844 (M=111, small_sample) | 0.0655 | 1.206 | 1.545 | 6.92 | 0.0000 |
| `catboost_mq` | 3.567 | -0.417 [-0.636, -0.210] | 0.006 [-0.001, 0.014] | 0.697 | 2.851 | 1.018 | 0.841 (M=111, small_sample) | 0.0688 | 1.191 | 1.522 | 6.92 | 0.0000 |
| `lgbm_mq` | 3.570 | -0.414 [-0.634, -0.205] | 0.009 [0.001, 0.018] | 0.697 | 2.822 | 1.013 | 0.842 (M=111, small_sample) | 0.0593 | 1.180 | 1.508 | 6.92 | 0.0000 |
| `linear_residual` | 3.567 | -0.417 [-0.637, -0.207] | 0.006 [0.002, 0.013] | 0.697 | 2.819 | 1.017 | 0.839 (M=111, small_sample) | 0.0606 | 1.195 | 1.528 | 6.92 | 0.0000 |
| `mlp_residual` | 3.565 | -0.419 [-0.639, -0.213] | 0.004 [-0.003, 0.012] | 0.697 | 2.841 | 1.021 | 0.839 (M=111, small_sample) | 0.0615 | 1.189 | 1.518 | 6.92 | 0.0000 |

## 2. Gate Matrix (`G-A1..G-E3`)

### Champion Candidate: `adaptive_v2`

| Gate | Priority | Status | Summary |
| :--- | :---: | :---: | :--- |
| `G-A1` | P0 | **PASS** | 100% allowlisted (utah_creighton CC-BY-NC-3.0 + synthetic_biphasic_v1); zero quarantine rows in train/val/cal/test |
| `G-A2` | P0 | **PASS** | 6/6 leakage guards passing |
| `G-A3` | P0 | **UNVERIFIED** | Dart cross-language golden parity not yet run in this pipeline |
| `G-B1` | P0 | **PASS** | ΔMAE=-0.423 [-0.644, -0.215] d (req <= -0.1, CI95_hi < 0); Δ±3d=0.0186 |
| `G-B2` | P0 | **FAIL** | regular: -0.124 [-0.210, -0.045]; moderate: -0.046 [-0.587, 0.724] |
| `G-B3` | P0 | **PASS** | Overdue +5/+7d MAE reduction=0.4030 (req >= 0.4); brier=n/a (real cohort lacks latent skip count c) |
| `G-C1` | P0 | **FAIL** | overall cov=0.8508 (small_sample, M=111, boot95=[0.805,0.896]); crossing=0.0000 |
| `G-C2` | P0 | **FAIL** | Day1 CRPS red=0.1385 (req >= 0.05); Overdue CRPS red=0.3995; Tail Pinball red=0.5055 (req >= 0.3) |
| `G-C3` | P0 | **FAIL** | 10-bin PIT max_dev=0.0553 (<= 0.025), L1=0.2668 (<= 0.12) (small N=590<2000 note) |
| `G-C4` | P0 | **FAIL** | ΔCost(1:1.5)=0.229 [-0.031, 0.592]; ΔCost(1:2.0)=0.297 [-0.040, 0.781]; EUR=0.0490 (<=0.125), LFOR=0.1002 (<=0.105) |
| `G-C5` | P1 | **UNVERIFIED** | unverified (Marquette NFP blocked by Cloudflare anti-bot challenge; adapter ready); unverified (PhysioNet mcPHASES requires credentialed DUA download; adapter ready) |
| `G-D1` | P0 | **FAIL** | 2/6 stress tests passed (failed: ['ST-01', 'ST-02', 'ST-03', 'ST-05']) |
| `G-E1` | P0 | **UNVERIFIED** | no bundle metadata supplied |
| `G-E2` | P0 | **UNVERIFIED** | on-device Dart AOT latency not yet measured |
| `G-E3` | P0 | **UNVERIFIED** | 500-sample Python↔Dart parity not yet executed |

## 3. Adversarial Stress Tests (`ST-01..ST-06`)

| ID | Test | Status | Notes |
| :--- | :--- | :---: | :--- |
| `ST-01` | Cold-start cohort (n=0..2, age vs null) | **FAIL** | Evaluated on 2000 paired synthetic cold-start subjects per arm. |
| `ST-02` | Ultra-sparse pure-Cycle users & field invariance | **FAIL** |  |
| `ST-03` | High-variability / PCOS cohort (SD 7-14d) | **FAIL** |  |
| `ST-04` | Consecutive missed cycles (50-90d) & overdue t=180 | **PASS** |  |
| `ST-05` | Acute single-cycle shocks & +10d changepoint dual check | **FAIL** |  |
| `ST-06` | Backfill replay determinism & state size | **PASS** | unverified (no cross-language Dart AOT parity JSON provided) |

## 4. Quarantine External Blind Evaluation (`G-C5`, Strictly Isolated)

| Dataset | License | Status | Subjects / Cycles | Reason |
| :--- | :--- | :---: | :---: | :--- |
| `marquette_nfp` | `CC-BY-NC-ND-4.0` | **UNVERIFIED** | 0 / 0 | unverified (Marquette NFP blocked by Cloudflare anti-bot challenge; adapter ready) |
| `physionet_mcphases` | `PHYSIONET_CREDENTIALED_DUA` | **UNVERIFIED** | 0 / 0 | unverified (PhysioNet mcPHASES requires credentialed DUA download; adapter ready) |

## 5. Auxiliary Synthetic Domain-Shift OOD Suite (`auxiliary_synthetic_ood` — NOT `G-C5`)

> Auxiliary synthetic domain-shift stress suite ONLY. MUST NOT be conflated with Gate G-C5 real external quarantine blind evaluation (Marquette NFP / PhysioNet mcPHASES).

| Scenario | Model | MAE (d) | ΔMAE vs stat-v1 (95% CI) | CRPS | 80% Cov |
| :--- | :--- | ---: | :--- | ---: | ---: |
| `high_pcos_25pct` | `stat_v1` | 7.748 | n/a | 6.717 | 0.788 |
| `high_pcos_25pct` | `adaptive_v2` | 6.942 | -0.806 [-1.030, -0.588] | 5.807 | 0.766 |
| `high_pcos_25pct` | `adaptive_v2_cqr` | 6.942 | -0.806 [-1.030, -0.588] | 5.818 | 0.764 |
| `high_pcos_25pct` | `catboost_mq` | 6.939 | -0.810 [-1.034, -0.596] | 5.830 | 0.763 |
| `high_pcos_25pct` | `lgbm_mq` | 6.936 | -0.812 [-1.037, -0.599] | 5.849 | 0.758 |
| `high_pcos_25pct` | `linear_residual` | 6.945 | -0.804 [-1.026, -0.591] | 5.852 | 0.767 |
| `high_pcos_25pct` | `mlp_residual` | 6.939 | -0.809 [-1.033, -0.594] | 5.860 | 0.758 |
| `mean_shift_plus2d` | `stat_v1` | 7.516 | n/a | 6.580 | 0.796 |
| `mean_shift_plus2d` | `adaptive_v2` | 6.877 | -0.638 [-0.834, -0.462] | 5.734 | 0.781 |
| `mean_shift_plus2d` | `adaptive_v2_cqr` | 6.877 | -0.638 [-0.834, -0.462] | 5.734 | 0.776 |
| `mean_shift_plus2d` | `catboost_mq` | 6.868 | -0.648 [-0.843, -0.472] | 5.752 | 0.771 |
| `mean_shift_plus2d` | `lgbm_mq` | 6.864 | -0.652 [-0.846, -0.477] | 5.758 | 0.775 |
| `mean_shift_plus2d` | `linear_residual` | 6.883 | -0.632 [-0.827, -0.456] | 5.770 | 0.775 |
| `mean_shift_plus2d` | `mlp_residual` | 6.860 | -0.655 [-0.850, -0.480] | 5.764 | 0.771 |
| `high_missing_log_20pct` | `stat_v1` | 9.021 | n/a | 7.969 | 0.774 |
| `high_missing_log_20pct` | `adaptive_v2` | 8.267 | -0.754 [-0.975, -0.546] | 7.025 | 0.748 |
| `high_missing_log_20pct` | `adaptive_v2_cqr` | 8.267 | -0.754 [-0.975, -0.546] | 7.028 | 0.746 |
| `high_missing_log_20pct` | `catboost_mq` | 8.257 | -0.763 [-0.984, -0.558] | 7.022 | 0.741 |
| `high_missing_log_20pct` | `lgbm_mq` | 8.257 | -0.764 [-0.984, -0.559] | 7.027 | 0.744 |
| `high_missing_log_20pct` | `linear_residual` | 8.267 | -0.754 [-0.977, -0.545] | 7.058 | 0.750 |
| `high_missing_log_20pct` | `mlp_residual` | 8.251 | -0.770 [-0.989, -0.566] | 7.025 | 0.743 |
| `young_perimenopause_skew` | `stat_v1` | 7.480 | n/a | 6.542 | 0.801 |
| `young_perimenopause_skew` | `adaptive_v2` | 6.813 | -0.667 [-0.866, -0.469] | 5.656 | 0.816 |
| `young_perimenopause_skew` | `adaptive_v2_cqr` | 6.813 | -0.667 [-0.866, -0.469] | 5.684 | 0.811 |
| `young_perimenopause_skew` | `catboost_mq` | 6.804 | -0.676 [-0.873, -0.479] | 5.708 | 0.796 |
| `young_perimenopause_skew` | `lgbm_mq` | 6.798 | -0.682 [-0.878, -0.484] | 5.709 | 0.805 |
| `young_perimenopause_skew` | `linear_residual` | 6.818 | -0.663 [-0.857, -0.465] | 5.767 | 0.800 |
| `young_perimenopause_skew` | `mlp_residual` | 6.796 | -0.684 [-0.880, -0.486] | 5.718 | 0.803 |
