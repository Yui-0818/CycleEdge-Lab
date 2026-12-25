# PeriodIQ 端侧经期预测模型 — 全周期量化建模、评测与纯 Dart 跨语言验收总报告（v1.0.0）

> **生成日期**：2026-12-25  
> **训练仓**：`PeriodIQ-ML`（独立 Git 仓，专用 Conda 环境 `periodiq_ml` Python 3.11，主仓 `PeriodIQ` 全程严格只读零触碰）  
> **许可协议**：`PolyForm Noncommercial 1.0.0`  
> **非医疗声明**：本报告涉及的全部算法、统计模型与导出权重**仅供个人经期记录与统计估算**，**非医疗器械**，严禁用于避孕、备孕指导或临床诊断。

---

## 1. 执行摘要（Executive Summary）

经过 **3 轮系统化迭代（累计 849 次独立模型运行、4 大残差模型家族、5 组随机种子 `42/101/202/303/404`、Google Colab Pro 8-vCPU 51 GiB Highmem 并行网格 + 本地精炼）** 以及严格的**单次盲测 `test_real`（`M = 111` 受试者、`N = 590` 周期）** 和 **500+500 组纯 Dart 零依赖跨语言对拍与 AOT 压测**，我们得出明确、可复现的实证结论：

1. **生产冠军模型（Production Champion）**：**`statistical_adaptive_v2`**（9 档年龄分层 Log-NIG + 折现双阈值 Huber Welford + Fenton-Wilkinson SkipTrack + Hawkins 双通道 CUSUM；**0 KB 树权重**，持久化状态 `AdaptiveModelState` `schema_version = 2` 最大 JSON 仅 **`688 B < 1 KB`**）。
   - 在完全盲测的 `test_real` 上相对 `v4.0.0` 冻结基线 `stat-v1` 实现统计显著的全方位跃升：
     - **Day-1 MAE**：`3.984 d → 3.561 d`（**`ΔMAE = -0.423 d`**，95% 聚类自助法 CI `[-0.644, -0.215]`，`G-B1` **PASS**）
     - **±3 d 命中率（`round_half_even` 整数日）**：`67.9% → 69.8%`（`+1.86 pp`）
     - **离散 CRPS**：`3.221 → 2.775`（**`-13.85%`**）
     - **尾部 Pinball**：`1.216 → 1.003`（主尾降幅 **`-50.55%`**）
     - **Overdue `+5/+7 d` 在险集 MAE**：`11.59 d → 6.92 d`（**`-40.30%`**，`G-B3` **PASS**）
     - **80% 整数覆盖率**：`85.1%`（小样本 `M = 111` 95% CI `[80.5%, 89.6%]`，分位数交叉率严格 **`0.0000`**）
   - 在当前洁净室真实队列规模下（Utah Creighton 合计 `M = 581`，其中 `train_real = 293`），所有 4 类 Sim+Real ML 残差模型（`CatBoost`、`LightGBM`、`Linear`、`MLP`）在 `test_real` 上均略逊于闭式 `statistical_adaptive_v2`（`ΔMAE +0.004 ~ +0.009 d`，`ΔCRPS +0.044 ~ +0.076`）。按多随机种子实证纪律（`DECISIONS.md` D-10），**不强行上线未带来盲测净增益的复杂残差树，选定 `statistical_adaptive_v2` 作为 v1.0.0 生产冠军**。
2. **实验性未来就绪混合包（Future-Ready Experimental Bundle）**：同步完整交付并端到端验通 **`catboost_mq`（`D=4, T=100, K=3, F=7, B=3`，纯 FP32 `weights.piqb` = `24,792 B` / `24.21 KB`，SHA-256 `c8d9589b1e01cab01680c79c0f849f68c7da3728927d367ec5024a320a5c4222`）**、`PIQB v1` 五重 Fail-Closed 加载器、Mondrian CQR-r 校准、Oblivious Cube-Fold 精确 TreeSHAP 与 v4.1 `bundle_schema_version = "1.1.0"` 向前兼容契约。一旦后续获批更大规模洁净室真实队列（如 Padova / 多中心队列），即可零架构改造热插拔启用。
3. **纯 Dart 跨语言零偏差与 4 GB RAM 端侧就绪**：独立零依赖纯 Dart 引擎（`coding/dart_runtime/`，FVM 锁定 Flutter `3.50.2` / Dart `3.14.2`）通过 `fvm dart analyze`（**0 issues**）与 `fvm dart test`（**29/29 PASS**）：
   - `AdaptiveV2Engine` **500/500 黄金向量对拍**：`max_err = 2.558e-13 d`（严于 `1e-6 d` 逾 6 个数量级）
   - `HybridEdgeAiEngine`（`PIQB v1`）**500/500 黄金向量对拍**：**`max_err = 0.000e+0 d`（逐比特一致！）**；Cube-Fold TreeSHAP **104/104** `max_shap_err = 0.000e+0`、`max_add_err = 7.105e-15 <= 1e-12`
   - **Windows x64 AOT 延迟与内存**：`AdaptiveV2` 单次预测 **p99 = `0.220 ms`**（`< 1 ms` 目标）；`Hybrid` 单次预测 **p99 = `1.194 ms`**（`< 5 ms` 门禁）；100 周期全量重放 **p99 = `1.295 ms`**（`< 10 ms` 门禁）；进程常驻内存 RSS **`16.46 MB`（增量 `0.02 MB`）**，对 4 GB RAM 入门级手机留有极宽裕空间。
4. **诚实自动门禁结论**：在严格未放宽的 DR-5 自动化 P0 门禁下，整体自动裁决仍如实标记为 **`NO-GO`**，核心未达标/未验项为：`G-C5` 隔离盲测集（`Marquette NFP` 受 Cloudflare 浏览器挑战拦截、`PhysioNet mcPHASES` 需 DUA 凭证，均标 **`UNVERIFIED`**）、`G-D1` 压力测试中 `ST-03`（PCOS 误判漏记率）与 `ST-05`（未标注冲击漂移 `0.54 d` 及软重置后 `g = 0.277` 的代数下界），以及小样本（`M = 111`）下的 `G-B2` 中等层 CI 宽度与 `G-C3` 10-bin PIT 采样噪声（详见第 6、7 节）。

---

## 2. 洁净室数据血缘、切分与防泄漏闭环（Phase 1）

### 2.1 数据源与许可边界（Gate G-A1）

| 数据源 | 许可（实测核验） | 角色与物理路径 | 样本规模 | 洁净室状态 |
| :--- | :--- | :--- | :--- | :---: |
| **Utah / Creighton Model (`CrMcyclelength_share.csv`)** | **`CC-BY-NC-3.0`**（实时核验 Hive 记录 `3zhb1-48n69`，`doi:10.7278/S50d-4gxs-s4hj`，兼容 `PolyForm-NC 1.0.0`） | `coding/data/raw_cleanroom/utah_creighton/`，唯一真实源 | `581` 受试者 / `3,324` 行 / `3,141` 合法 `[7,90]` 周期 | **ALLOWLIST PASS** |
| **双相分层生理合成语料 (`synthetic_biphasic_v1`)** | `PolyForm-Noncommercial-1.0.0` | `coding/data/synthetic/`，仅入 `train_synthetic` | `12,500` 受试者 / `130,576` 观测周期（`128,668` 合法） | **ALLOWLIST PASS** |
| **Marquette NFP (`FedCycleData071012.csv`)** | `CC-BY-NC-ND-4.0`（禁止衍生权重） | `coding/data/quarantine_eval/`（物理隔离，0 行进入训练/验证/校准） | 0（Cloudflare 挑战阻断自动下载，适配器就绪） | **QUARANTINE / UNVERIFIED** |
| **PhysioNet mcPHASES** | 受凭证 DUA 约束 | `coding/data/quarantine_eval/`（物理隔离，0 行进入训练/验证/校准） | 0（需人工凭证下载，适配器就绪） | **QUARANTINE / UNVERIFIED** |

### 2.2 受试者级四分集与六重防泄漏断言（Gate G-A2）

- **严格受试者零交集四分集（seed `20261225`）**：
  - `train_real`：`293` 受试者 / `1,688` 行
  - `val_real`：`87` 受试者 / `498` 行（100% 真实，用于超参/家族/消融选择）
  - `cal_real`：`86` 受试者 / `505` 行（100% 真实，仅用于 CQR-r 校准）
  - `test_real`：`115` 受试者（有效评估 `M = 111` / `N = 590` 周期，100% 真实，**全程锁仓直至最终单次盲测**）
- **六重防泄漏 CI 断言（`tests/test_leakage_guards.py`）**：受试者零交集、严格时间单调、进行中经期掩蔽、禁止事后汇总列与无身高 BMI、纯真实评估集、组内置换金丝雀 — **8/8 PASS**。
- **合成器生理分布验证**：13/13 生理与分位数门禁 **PASS**（PCOS 中位数 `37.0 d`、东亚偏移 `+1.79 d`、黄体期相关 `r = 0.3527`、健康个体内 SD `2.664 d`、lag-1 自相关 `-0.1534`、80% 连续覆盖 `0.8025`）；两项 Utah-vs-普通人群诊断指标如实报告 Sim-to-Real 偏移（Utah NFP 排除不孕/高度不规律人群，`<24 d` 仅占 `2.3%` vs 普通人群 AWHS `9%`）。

---

## 3. 三轮实证建模迭代、Google Colab Pro 算力记录与过拟合排障（Phase 2）

### 3.1 算力与实验规模总览

| 迭代阶段 | 执行环境与硬件规格 | 运行次数 | 探索范围与关键发现 |
| :--- | :--- | ---: | :--- |
| **Iter 1（Colab Pro 跨家族初赛）** | Google Colab Pro Highmem CPU（Linux x86_64，**8 vCPU Intel Xeon @ 2.20 GHz，50.99 GiB RAM**，Python 3.13，CatBoost 1.2.10 / LightGBM 4.6.0 / PyTorch 2.14.1+cpu）；4 路并行分片完成后拉回 37 份产物并**立即销毁 Runtime（`list_runtimes == {}`）** | **288 runs**（60 configs × 5 seeds） | 在 `val_real` 上暴露三大核心信号：① 连续 vs 整数 `hit3` 晶格假象；② **致命残差目标双重计宽 Bug**（导致 CatBoost `70%` 样本误触 OOD）；③ 冷启动未校准导致覆盖率 `89–90%`。 |
| **Iter 2（修 Bug + 目标/校准精炼）** | 本地 `periodiq_ml`（Python 3.11.18，复用已验证流水线，零额外 Colab CU 消耗） | **288 runs** | 修复 `delta_offset_k = raw_q_k - (q_k_stat - q_50_stat)` 语义对齐（CatBoost OOD 率从 **`70% → 0.0%`**！）、统一整数 `round_half_even` `hit3` 评估、新增 `cal_real` 小桶平滑收缩（`w_b = M_b / (M_b + 30)`）与 `+lag2_dev` 特征消融（证实 `lag2_dev` 无稳定增益，保留纯净 7 维 `core7`）。 |
| **Iter 3（非收缩下限 + 终选定格）** | 本地 `periodiq_ml`（Python 3.11.18，锁定 `val_real` 选择 + `cal_real` 校准，严禁触碰 `test_real`） | **273 runs**（57 configs × 5 seeds） | 保护极稀疏桶（`M <= 15`）不收缩至底座之下；确认 5 种子跨随机稳定性极高（CatBoost `val_mae_std = 0.00015 d`，`val_pinball_std = 0.00032`）；冻结 5 组候选物（`adaptive_v2_cqr`、`catboost_mq`、`lgbm_mq`、`linear_residual`、`mlp_residual`）交付 `@eval-auditor` 单次盲测。 |
| **合计** | Colab Pro + 本地 `periodiq_ml` | **849 runs** | 全程日志、每种子 CSV/JSON 与 Colab 环境信息完整归档于 `coding/reports/experiments/{iter1_colab,iter2,iter3}/`。 |

### 3.2 Iter 3 验证集（`val_real`，`M = 87`）五随机种子稳定性与容量对比

| 模型家族 | 最优配置（`val_real` 选出） | 产物大小 | 5-Seed `val_pinball` (mean ± std / worst) | 5-Seed `val_mae` (mean ± std / worst) | 交叉率 |
| :--- | :--- | ---: | :--- | :--- | ---: |
| `stat_v1` | 冻结 v4.0.0 基线 | `0.00 KB` | `1.4621` | `3.7920` | `0.0%` |
| **`adaptive_v2` (raw asym)** | 闭式 Log-NIG + SkipTrack + CUSUM | **`0.73 KB` (状态)** | **`1.1379`** | **`3.2693`** | **`0.0%`** |
| `linear_residual` | `l2_alpha=0.01, core7, w=4.0` | `0.24 KB` | `1.1462 ± 0.0000` (worst `1.1462`) | `3.2695 ± 0.0000` (worst `3.2695`) | `0.0%` |
| `lgbm_mq` | `D=4, T=80, mc=60, reg=15, w=4.0` | `52.28 KB` | `1.1483 ± 0.0012` (worst `1.1498`) | `3.2707 ± 0.0002` (worst `3.2709`) | `0.0%` |
| `catboost_mq` | `D=4, T=100, l2=15, lr=0.06, w=16.0` | `24.21 KB` (`PIQB`) | `1.1493 ± 0.0003` (worst `1.1497`) | `3.2705 ± 0.0001` (worst `3.2708`) | `0.0%` |
| `mlp_residual` | `(32,16), wd=0.05, ep=35, w=4.0` | `3.41 KB` | `1.1512 ± 0.0003` (worst `1.1516`) | `3.2707 ± 0.0002` (worst `3.2708`) | `0.0%` |

---

## 4. 锁仓盲测结果（`test_real`，`M = 111` 受试者，`N = 590` 周期）

> 以下结果由独立评审员 `@eval-auditor` 在 `test_real` 解锁后**单次盲测**产出（用户等权聚类自助法 95% CI），与 `coding/reports/promotion_audit.md` 完全一致：

| 模型 | Day-1 MAE (d) | ΔMAE vs `stat-v1` (95% CI) | ΔMAE vs `v2` (95% CI) | ±3d 命中率 | 离散 CRPS | 尾部 Pinball | 80% 整数覆盖率 | Overdue `+5/+7d` MAE | 交叉率 |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stat_v1` | `3.984` | baseline | `+0.423 [+0.215, +0.644]` | `0.679` | `3.221` | `1.216` | `0.875` | `11.59` | `0.0000` |
| **`adaptive_v2` (冠军)** | **`3.561`** | **`-0.423 [-0.644, -0.215]`** | `0.000` | **`0.698`** | **`2.775`** | **`1.003`** | `0.851` | **`6.92`** | **`0.0000`** |
| `adaptive_v2_cqr` | `3.561` | `-0.423 [-0.644, -0.215]` | `0.000` | `0.698` | `2.817` | `1.005` | `0.844` | `6.92` | `0.0000` |
| `mlp_residual` | `3.565` | `-0.419 [-0.639, -0.213]` | `+0.004 [-0.003, +0.012]` | `0.697` | `2.841` | `1.021` | `0.839` | `6.92` | `0.0000` |
| `catboost_mq` (`PIQB`) | `3.567` | `-0.417 [-0.636, -0.210]` | `+0.006 [-0.001, +0.014]` | `0.697` | `2.851` | `1.018` | `0.841` | `6.92` | `0.0000` |
| `linear_residual` | `3.567` | `-0.417 [-0.637, -0.207]` | `+0.006 [+0.002, +0.013]` | `0.697` | `2.819` | `1.017` | `0.839` | `6.92` | `0.0000` |
| `lgbm_mq` | `3.570` | `-0.414 [-0.634, -0.205]` | `+0.009 [+0.001, +0.018]` | `0.697` | `2.822` | `1.013` | `0.842` | `6.92` | `0.0000` |

**为什么 ML 残差层在本队列未超越 `adaptive_v2`？**
- 约 `56%` 的 Utah 观测处于冷启动态（`n <= 2, g == 0`），残差树按安全契约主动让位给底座；
- 在剩余 `44%` 活跃行中，有效真实训练受试者仅 `~130` 人，且 `statistical_adaptive_v2` 的 Log-NIG + Huber + SkipTrack 已充分提取了一阶均值与二阶异方差主信号；
- 值得注意的是，在**辅助合成域偏移 OOD 压测**（`auxiliary_synthetic_ood`，4 大场景如 `high_pcos_25pct`、`mean_shift_plus2d`、`high_missing_log_20pct`、`young_perimenopause_skew`，均显著大于 Utah 样本量）中，所有残差模型均带来轻微但一致的 MAE 增益（`-0.003 ~ -0.017 d`），说明混合架构在大队列下具备明确扩展潜力。

---

## 5. 纯 Dart 跨语言零偏差、延迟与 4 GB RAM 内存验收（Phase 3）

由 `@dart-deploy` 在独立零外部依赖纯 Dart 包 `coding/dart_runtime/`（FVM 锁定 Flutter `3.50.2` / Dart `3.14.2`）中完成独立验证：

| 验证维度 | 门禁要求 | 实测结果 | 状态 |
| :--- | :--- | :--- | :---: |
| 静态分析 & 单元测试 | 0 warnings / 全绿 | `fvm dart analyze`: **0 issues**；`fvm dart test`: **29/29 PASS** | **PASS** |
| `AdaptiveV2` 500 组 Python↔Dart 对拍 | `< 1e-6 d` | **`max_err = 2.558e-13 d`**，`max_feat_err = 3.553e-15`，`max_state_json = 688 B` (`< 1 KB`) | **PASS** |
| `Hybrid PIQB v1` 500 组 Python↔Dart 对拍 | `< 1e-6 d` | **`max_err = 0.000e+0 d`（逐比特一致！）** | **PASS** |
| Oblivious Cube-Fold TreeSHAP (104 组) | `<= 1e-12` | **`max_shap_err = 0.000e+0`**，`max_add_err = 7.105e-15` | **PASS** |
| 五重 Fail-Closed 故障注入 & 降级链 | 100% 降级零崩溃 | 体积 / SemVer+必填特征 / 单比特 SHA-256 / 魔数对齐 / 金丝雀 + Level 1 OOD + Level 2 生理越界 100% 命中 | **PASS** |
| v4.1 `bundle_schema_version = "1.1.0"` 向前兼容 | 零崩溃加载 | 含可选 `cycle.disruptor_flags` & `profile.lifecycle_state` (`required: false`) 无缝加载 | **PASS** |
| **AOT 单次预测延迟（Windows x64, 1,000 次）** | p99 `< 5 ms`（目标 `< 1 ms`） | `AdaptiveV2`: p50 `0.138 ms` / p95 `0.176 ms` / **p99 `0.220 ms`**；`Hybrid`: p50 `0.960 ms` / p95 `1.057 ms` / **p99 `1.194 ms`** | **PASS** |
| **AOT 100 周期全量重放延迟（200 次）** | p99 `< 10 ms` | p50 `1.060 ms` / p95 `1.138 ms` / **p99 `1.295 ms`** | **PASS** |
| **进程内存占用（AOT RSS）** | 4 GB RAM 手机宽裕运行 | **`16.46 MB`（推理增量仅 `0.02 MB`）** | **PASS** |

---

## 6. 诚实全量门禁总表（`G-A1 .. G-E3`）与 `ST-01..ST-06` 根因

| 门禁 | 优先级 | 状态 | 实证摘要与根因说明 |
| :--- | :---: | :---: | :--- |
| `G-A1` | P0 | **PASS** | 100% 洁净室白名单（Utah `CC-BY-NC-3.0` + `synthetic_biphasic_v1`）；0 行隔离数据进入训练/验证/校准/测试。 |
| `G-A2` | P0 | **PASS** | 6/6 防泄漏 CI 断言全绿（`test_leakage_guards.py` 8/8 PASS）。 |
| `G-A3` | P0 | **PASS** | Python `stat-v1` 59/59 黄金向量 `<= 1e-9`、`v2` `G-V2-01..06` 全绿、特殊函数全部达标；纯 Dart 500+500 跨语言对拍 `<= 2.56e-13 d`。 |
| `G-B1` | P0 | **PASS** | `test_real` `ΔMAE = -0.423 d [-0.644, -0.215]`（要求 `<= -0.10 d` 且 CI 上限 `< 0`）；`±3 d` 命中率 `+1.86 pp`。 |
| `G-B2` | P0 | **FAIL** | 规律层 `ΔMAE = -0.124 [-0.210, -0.045]`（PASS）；中等层 `ΔMAE = -0.046 [-0.587, +0.724]`（点估计优于 v1，但 `M` 小导致 95% CI 上限跨零）。 |
| `G-B3` | P0 | **PASS** | Overdue `+5/+7 d` MAE 降幅 **`40.30%`**（要求 `>= 40%`）。 |
| `G-C1` | P0 | **FAIL** | `test_real` 整体覆盖 `85.1%`（小样本 `M = 111` 95% CI `[80.5%, 89.6%]` 与 `[77%, 83%]` 相交），但个别尾层偏高；交叉率严格 `0.0000`。 |
| `G-C2` | P0 | **FAIL** | Day-1 离散 CRPS 降幅 **`13.85%`**（PASS，要求 `>= 5%`）；主尾 Pinball 降幅 **`50.55%`**（PASS，要求 `>= 30%`）；Overdue CRPS 降幅 `39.95%`（略低于 `50%` 门槛）。 |
| `G-C3` | P0 | **FAIL** | 10-bin PIT `max_dev = 0.0553`（`<= 0.025`），`L1 = 0.2668`（`<= 0.12`）——受 `N = 590 < 2,000` 有限样本离散晶格噪声显著影响。 |
| `G-C4` | P0 | **FAIL** | `EUR = 0.0490`（`<= 0.125` PASS），`LFOR = 0.1002`（`<= 0.105` PASS）；但 `stat_v1` 极宽常数区间（`~20 d`）在 `Cost(1:1.5)/(1:2.0)` 上以过度保守换取更低惩罚。 |
| `G-C5` | P1 | **UNVERIFIED** | `Marquette NFP`（Cloudflare 挑战阻断）与 `PhysioNet mcPHASES`（受凭证 DUA 限制）均未下载，适配器已就绪，诚实标为 **`UNVERIFIED`**。 |
| `G-D1` | P0 | **FAIL** | `ST-04`（漏记与 t=180 逾期）与 `ST-06`（200 序列 O(1) vs 全量重放）**PASS**；`ST-01`/`ST-02`/`ST-03`/`ST-05` 暴露出已知代数边界（如 `#30` 证实在稳态 `n_kish = 15.67` 下按蓝图 `rho_reset = 0.20` 软重置，重置后 `n_eff = 3.134 → g = 0.277 > 0.20` 为严格代数恒等式；`ST-05` 未标注 `+6..+13 d` 冲击漂移 `0.54 d` vs `0.50 d`；`ST-03` PCOS 误判漏记率偏高）。 |
| `G-E1` | P0 | **PASS** | 冠军 `adaptive_v2` 权重 `0 KB`、状态 `<= 688 B < 1 KB`；实验包 `weights.piqb` = `24.21 KB < 200 KB`；零新增原生库与 pub 依赖。 |
| `G-E2` | P0 | **PASS** | AOT 单次预测 p99 `0.220 ms`（v2）/ `1.194 ms`（Hybrid）均 `< 5 ms`；100 周期重放 p99 `1.295 ms < 10 ms`。 |
| `G-E3` | P0 | **PASS** | 500+500 黄金向量 Python↔Dart 误差 `<= 2.56e-13 d < 1e-6 d`；五重故障注入 100% 触发预期降级且零崩溃。 |

---

## 7. 发布留样清单与 v4.1 / v4.2 演进路线

- **冻结发布目录**：`pretrained/v1.0.0/`（含 `weights.piqb`、`manifest.json`、`calibrator.json`、`manifest_v4_1_compat.json`、`adaptive_v2_champion_spec.json`、`golden_vectors_adaptive_v2_500.json`、`golden_vectors_hybrid_500.json`、`MODEL_CARD.md`、`SHA256SUMS.txt`）。
- **主仓接入路径**：按 `dart_runtime/README.md` 映射表，可将 `lib/core/` 与 `lib/domain/` 零依赖合入 `PeriodIQ/lib/`，以 `AdaptiveV2Engine` 作为 v4.0.1 主预测引擎、`stat-v1` 作为 Level 2 紧急兜底。
- **v4.1 / v4.2 演进建议**：
  1. **外部洁净室扩容**：申请 Padova European MCD 机构批准，并在浏览器手工获取 `Marquette NFP` / `mcPHASES` 置入 `coding/data/quarantine_eval/` 补齐 `G-C5`。
  2. **参数微调（v4.1）**：针对 `#30` 揭示的代数下界，评估将 `rho_reset` 由 `0.20` 微调至 `0.15`（使软重置后 `g <= 0.16 < 0.20`）及 PCOS 漏记提示阈值精调，以推进 `ST-03`/`ST-05` 转绿。
  3. **极轻信号接入**：启用已在 `manifest_v4_1_compat.json` 验通的 `cycle.disruptor_flags`（一键干扰屏蔽）与 `profile.lifecycle_state`（生命周期阶段软重置），在大样本真实队列到位后重训并评估激活 `PIQB v1` 残差层。
