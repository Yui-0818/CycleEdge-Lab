# PeriodIQ ML v2.0.0（App v4.1.0 双体制多信号架构）— 全周期量化建模、双轨盲测与纯 Dart 跨语言验收总报告

> **生成日期**：2026-12-25  
> **训练仓**：`PeriodIQ-ML`（独立 Git 仓，专用 Conda 环境 `periodiq_ml` Python 3.11，主仓 `PeriodIQ` 全程严格只读零触碰）  
> **版本兼容性**：`v1.0.0`（`statistical_adaptive_v2`、`G-V2-01..06`、`releases/v1.0.0/`、52 项 Python 单测、29 项 Dart 单测）**100% 冻结零回归**。  
> **许可与非医疗声明**：`PolyForm Noncommercial 1.0.0`。本软件、PPG 信号处理算法与导出模型**仅供个人经期记录与统计估算**，**非医疗器械**，严禁用于避孕、备孕指导、心率临床诊断或任何医疗用途。

---

## 1. 执行摘要（Executive Summary）

PeriodIQ ML v2.0.0 面向 App v4.1.0，围绕**「零外部穿戴硬件、纯手机端侧可采集、渐进式披露、缺失绝对不退化」**原则，设计并实证验证了**双体制多信号预测架构（Dual-Regime Multi-Signal Architecture）**：

- **Regime A（冷启动与早中期，`n < 6`）**：运行纯闭式贝叶斯 **Layer 1（`AdaptiveV2Enhanced`）+ Layer 2（`IntraCycleSignalFusion`）**，零树模型贡献，杜绝小样本过拟合。
- **Regime B（成熟期，`n >= 6`）**：在 Google Colab Pro 8-vCPU 51 GiB Highmem 上执行 **452 次独立多随机种子运行（4 大家族 × 5 种子 + Modality Dropout 训练 + `hard_n6` vs `smooth_n4_6`）**，并在独立双轨盲测（**Track 1 真实洁净室 Utah `test_real`** + **Track 2 八套缺失压力基准 `M0..M7`，每套 `M = 3,000` 受试者**）上给出明确实证裁决：

1. **App v4.1.0 默认生产冠军（Default Production Champion）**：**`v2_layer12_cqr`**（Layer 1 `AdaptiveV2Enhanced` + Layer 2 `IntraCycleSignalFusion` + Mondrian CQR-r；**`0 KB` 树权重**）。
   - **Track 1 真实 Utah 零回归**：在全可选信号缺省时，原始 Layer 1+2 与 v1.0.0 冠军 `max |diff| == 0.0`（逐比特一致），`v2_layer12_cqr` 总体 `ΔMAE = 0.000 d`、`n >= 6` MAE **`2.781 d`**，**领先全部 4 个常开（always-on）ML 残差模型 `-0.114 ~ -0.133 d`**。
   - **Track 2 多信号综合收益（`M7_random_partial`）**：`ΔMAE = -0.129 d [-0.140, -0.119]`、离散 CRPS **`-18.9%`**（`2.640 → 2.142`）、80% 覆盖率 **`81.6%`**（精准锚定 `[77%, 83%]`）、不规律/PCOS 群体 **`-0.294 d`**、分位数交叉率严格 **`0.0000`**。
2. **可选成熟期多模态 ML 产物（Optional Mature-Regime Artifact）**：**`catboost_mq_v2_sa`**（`PIQB v1`，`F = 14, D = 5, T = 100, K = 3`，纯 FP32 `weights_v2.piqb` = **`47,808 B` / `46.69 KB`**，SHA-256 `965469bd3b0b9f519012753f34720197c75b5a99c7b2ea1c5f8493bc3b89f8a8`，锁定 `dual_regime_threshold_n = 6` + **`signal_aware_only = true`**）。
   - 当用户未提供任何可选信号（`active_modality_mask == 0`）时严格自动旁路，实现真实 Utah **严格 `0.000 d` 零回归**；当用户提供多信号且 `n >= 6` 时提供完整验证的 `F = 14` PIQB v1 残差推理（`M7 CRPS = 2.139`）。
3. **纯 Dart 跨语言零偏差与 4 GB RAM 端侧就绪**：`coding/dart_runtime/`（零外部运行时依赖，FVM Flutter `3.50.2` / Dart `3.14.2`）通过 `fvm dart analyze`（**0 issues**）与 `fvm dart test`（**35/35 PASS**）：
   - **PPG 100 组波形 Python↔Dart 对拍**：`accepted` 100/100 完全一致（46 接受 / 54 拒绝），**`max_bpm_err = 0.000e+0`**，**`max_sqi_err = 5.551e-17`**；
   - **v2.0 多信号 500 组 Python↔Dart 对拍**：`v2_layer12_cqr` **`max_err = 1.421e-14 d`**、`catboost_mq_v2_sa` **`max_err = 6.673e-8 d < 1e-6 d`**、`max_feat_err = 0.000e+0`；
   - **Windows x64 AOT 延迟与内存**：`v2_layer12_cqr` p99 **`1.341 ms`**、`catboost_mq_v2_sa` p99 **`1.319 ms`**、30 秒（900 采样）原始 PPG 解算 p99 **`0.547 ms`**、进程 RSS **`16.96 MB`（增量 `0.01 MB`）**。

---

## 2. 六项批准零硬件/纯手机信号边界与缺失退化矩阵

> 经用户裁决，`#2 lifecycle_state` 暂缓不纳入 v2.0.0/v4.1.0 活跃范围；`v1.0.0` `ST-03/ST-05` 常数保持冻结。完整 SQLCipher `PRAGMA user_version = 2` DDL 与 Astral 液态玻璃渐进式披露 UX 规范见 [V4_1_0_INTEGRATION_AND_UX_SPEC.md](../docs/V4_1_0_INTEGRATION_AND_UX_SPEC.md)。

| 信号代号 | 特征槽位（`feature_schema_v2.yaml`） | 采集方式与 UX 门槛 | 缺失/低质量时的 Fail-Closed 退化行为 |
| :--- | :--- | :--- | :--- |
| **S1** | `slot 7`: `profile.self_regularity_code` (+ `typical_cycle_days`) | 首次引导 2 秒可选卡片（一键跳过） | 缺失 → 退化为精确年龄分层 Log-NIG 先验（逐比特等价 v1.0.0） |
| **#1** | `slot 8`: `cycle.recent_disruptor_rate` (+ `disruptor_flags` 位掩码) | 经期编辑折叠药丸 / 逾期轻提示 / 历史标尺微徽章 | `flags == 0` → 常规更新；`flags != 0` → Welford/CUSUM 权重置 `0.0`（零污染）并抑制误漏记弹窗 |
| **#3** | `slot 9`: `weight.delta_90d_pct` | 个人档案体重更新自动记入时间戳 `weight_logs`（**严禁身高/BMI**） | `< 2` 条记录或无变化 → `NaN` 恒等退化；`\|ΔW/W₀\| >= 5%` → 温和放宽预测方差保护覆盖率 |
| **#4** | `slot 10`: `phone.tz_shift_hours` | 冷启动读取 `DateTime.now().timeZoneOffset`（**零权限/零 GPS/零联网**） | 跳变 `< 4 h` → 静默恒等；`>= 4 h` → 温和放宽卵泡延迟不确定度 + 首页单次可划掉轻横幅 |
| **#5** | `slot 11`: `signal.mucus_peak_cd` | **默认关闭 Opt-in**，三档胶囊（`偏干 / 黏稠 / 蛋清拉丝`） | 未确认过渡或 PCOS 多峰歧义 → Fail-Closed 拒绝，回退 Layer 1 |
| **#6** | `slot 12`: `signal.ppg_rhr_luteal_delta` | **默认关闭 Opt-in**，后置镜头+闪光灯 20–30s 实时 SQI 质量环 | `SQI < 0.75` 或超出 `40–110 bpm` → Fail-Closed 拒绝不污染基线；基线 `< 5` 天或无连续 3 天 `+1.8 bpm` → 回退 Layer 1 |

---

## 3. Colab Pro 452-Run 五随机种子建模与双轨盲测结果

### 3.1 算力与实验 provenance
- **Colab Pro 环境**：Google Colab Pro Highmem CPU（8 vCPU Intel Xeon @ 2.20 GHz，51.0 GiB RAM，Python 3.13，CatBoost 1.2.10 / LightGBM 4.6.0 / PyTorch 2.14.1+cpu）。运行 4 路并行分片（`baselines`, `catboost`, `lgbm`, `linear_mlp` + `finalize`，合计 **452 runs**），拉回完整日志与候选产物至 `coding/reports/experiments_v2/` 与 `coding/artifacts/candidates_v2/` 后**立即销毁 Runtime**。
- **Modality-Dropout 训练语料**：`coding/data/multimodal_sim/`（10,000 train / 1,500 val / 1,500 cal / 3,000 test 受试者，与真实 Utah 严格物理隔离、受试者零交集，`skeleton_only_fraction = 46.83%`）。

### 3.2 Track 1 — 真实洁净室零回归审计（Utah `test_real`，`M = 111`, `N = 590`，全可选信号 = `None`）

| 模型 | Overall MAE (d) | ΔMAE vs v1 `adaptive_v2` (95% CI) | `n < 6` MAE | `n >= 6` MAE | ±3d Hit | CRPS | Cov80 | 交叉率 |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stat_v1` | `3.984` | `+0.423 [+0.215, +0.644]` | `3.936` | `3.151` | `0.679` | `3.221` | `0.879` | `0.0000` |
| `v1_adaptive_v2` | `3.561` | `0.000` | `3.551` | `2.781` | `0.698` | `2.853` | `0.851` | `0.0000` |
| **`v2_layer12` (raw)** | **`3.561`** | **`0.000` (`max\|diff\| == 0.0`)** | **`3.551`** | **`2.781`** | **`0.698`** | **`2.853`** | `0.851` | **`0.0000`** |
| **`v2_layer12_cqr` (默认冠军)** | **`3.561`** | **`0.000 [0.000, 0.000]`** | **`3.551`** | **`2.781`** | **`0.698`** | `2.854` | `0.846` | **`0.0000`** |
| **`catboost_mq_v2_sa` (可选 ML)** | **`3.561`** | **`0.000 [0.000, 0.000]`** | **`3.551`** | **`2.781`** | **`0.698`** | `2.853` | `0.851` | **`0.0000`** |
| `catboost_mq_v2` (常开) | `3.570` | `+0.009 [-0.002, +0.023]` | `3.551` | `2.914` (`+0.133`) | `0.697` | `2.860` | `0.844` | `0.0000` |
| `lgbm_mq_v2` (常开) | `3.569` | `+0.008 [-0.004, +0.022]` | `3.551` | `2.905` (`+0.124`) | `0.697` | `2.858` | `0.846` | `0.0000` |
| `linear_residual_v2` (常开) | `3.569` | `+0.009 [-0.001, +0.021]` | `3.551` | `2.895` (`+0.114`) | `0.697` | `2.860` | `0.847` | `0.0000` |
| `mlp_residual_v2` (常开) | `3.568` | `+0.008 [-0.004, +0.021]` | `3.551` | `2.900` (`+0.119`) | `0.697` | `2.859` | `0.846` | `0.0000` |

> **关键发现**：在真实 Utah `n >= 6` 切片上，4 个常开（always-on）ML 模型因在合成多模态语料上训练，面对纯骨架真实用户全部出现 `+0.114 ~ +0.133 d` 的域偏移退化；而 **`v2_layer12_cqr`** 与 **`catboost_mq_v2_sa`（`signal_aware_only = true`）** 均保持严格 **`0.000 d` 零回归**！

### 3.3 Track 2 — 八套多信号缺失压力基准（`M0..M7`，合成独立盲测集，每套 `M = 3,000` 受试者）

> 严格声明：Track 2 为基于公开文献参数构造的合成多信号评估，与 Track 1 真实临床数据物理分离，绝不混淆。

| 评估套件 | `v1_adaptive_v2` MAE / CRPS | `v2_layer12_cqr` MAE / ΔMAE (95% CI) | `v2_layer12_cqr` CRPS / Cov80 | `catboost_mq_v2_sa` MAE / CRPS | Regular vs Irreg/PCOS (`v2_layer12_cqr`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`M0_skeleton_only`**（100% 缺失） | `2.792 / 2.640` | `2.792 / -0.001` | `2.616 / 85.5%` | `2.792 / 2.640` | `2.512` vs `4.996`（零过拟合） |
| **`M1_onboarding_only`**（`+S1`） | `2.792 / 2.640` | **`2.725 / -0.067 [-0.074, -0.060]`** (`n<6: -0.156 d`) | `2.560 / 84.7%` | **`2.714 / 2.522`** | `2.457` (`-0.056`) vs `4.817` (`-0.180`) |
| **`M2_disruptor_only`**（`+#1`）* | `2.792 / 2.640` | `2.792 / -0.001` | `2.616 / 85.5%` | `2.781 / 2.577` | 见下方诚实披露注释 * |
| **`M3_weight_delta_only`**（`+#3`） | `2.792 / 2.640` | `2.792 / -0.001` | `2.616 / 85.5%` | `2.783 / 2.596` | 稳健保覆盖，无身高/BMI 零污染 |
| **`M4_timezone_only`**（`+#4`） | `2.792 / 2.640` | `2.788 / -0.005 [-0.006, -0.003]` | `2.625 / 85.4%` | `2.788 / 2.646` | 4% 跨时区发生率下稳定正向收益 |
| **`M5_mucus_optin`**（`+#5`） | `2.792 / 2.640` | **`2.726 / -0.066 [-0.076, -0.057]`** | **`2.208 (-16.4%) / 82.0%`** | `2.740 / 2.220` | Regular `2.460` (**`-0.053` 无退化！**) vs Irreg/PCOS **`4.857 (-0.140)`** |
| **`M6_ppg_rhr_optin`**（`+#6`） | `2.792 / 2.640` | **`2.766 / -0.026 [-0.030, -0.023]`** | `2.528 / 85.3%` | `2.765 / 2.543` | 含 `±1.8 bpm` 噪声 + 25% SQI 拒收 + 40% 漏测下仍稳健正向 |
| **`M7_random_partial`**（混合部分缺失） | `2.792 / 2.640` | **`2.663 / -0.129 [-0.140, -0.119]`** | **`2.142 (-18.9%) / 81.6%`** | `2.664 / 2.139` | Regular `2.407 (-0.106)` vs Irreg/PCOS **`4.703 (-0.294)`** |

*\* **关于 `M2_disruptor_only` 的诚实披露**：在 `multimodal_sim` 快照表中，`post_disruptor_active` 专项切片行数为 0（因仿真器将干扰周期标记后在统计更新阶段即时降权隔离，在全体平均上稀释）；单周期干扰隔离（`0.00 d` 漂移与误漏记抑制）已在 `test_multimodal_and_ppg.py` 与 500 组黄金向量 `S1_disruptor_flags` 中逐条严格验证。*

---

## 4. 纯 Dart v2.0 + PPG 跨语言零偏差、延迟与内存验收（Phase C）

由 `@dart-deploy` 在零外部依赖纯 Dart 运行时 `coding/dart_runtime/`（FVM Flutter `3.50.2` / Dart `3.14.2`）中完成全量验证：

| 验证项 | 验收门槛 | 实测结果 | 状态 |
| :--- | :--- | :--- | :---: |
| `fvm dart analyze` & `fvm dart test` | 0 warnings / 全部通过 | **0 issues**；**35/35 PASS**（29 项 v1.0.0 零回归 + 6 项 v2/PPG 新增） | **PASS** |
| **PPG 100 组波形 Python↔Dart 对拍** | `accepted` 100%、`<= 1e-6` | `accepted` 100/100（46/54）、**`max_bpm_err = 0.000e+0`**、**`max_sqi_err = 5.551e-17`**、`reject_reason` 全等 | **PASS** |
| **v2.0 多信号 500 组 Python↔Dart 对拍** | `< 1e-6 d` | `v2_layer12_cqr`: **`1.421e-14 d`**；`catboost_mq_v2_sa` (`F=14`, `46.69 KB`): **`6.673e-8 d`**；特征向量 `0.000e+0` | **PASS** |
| 五重 Fail-Closed & 单比特篡改降级 | 100% 降级零崩溃 | `weights_v2.piqb` (`47,808 B`) 校验 + 单比特篡改安全回退 + 零样板单行调用等价 `AdaptiveV2Engine` | **PASS** |
| **Windows x64 AOT 延迟** | 单次 `< 5 ms` | `v2_layer12_cqr` p99 **`1.341 ms`**；`catboost_mq_v2_sa` p99 **`1.319 ms`**；30s PPG（900 采样）p99 **`0.547 ms`** | **PASS** |
| **Windows x64 AOT 内存占用** | 4 GB RAM 手机宽裕 | 进程常驻 RSS **`16.96 MB`（推理增量 `0.01 MB`）** | **PASS** |

---

## 5. 发布产物与主仓接入索引

- **v1.0.0 冻结留样（100% 未改动）**：`pretrained/v1.0.0/`
- **v2.0.0 冻结留样**：`pretrained/v2.0.0/`（`weights_v2.piqb`、`manifest_v2.json`、`calibrator_v2.json`、`calibrator_catboost_v2.json`、`golden_vectors_v2_multimodal_500.json`、`golden_vectors_ppg_100.json`、`MODEL_CARD_V2.md`、`SHA256SUMS.txt`）
- **App v4.1.0 SQLCipher 迁移 & Astral UX 规范**：[V4_1_0_INTEGRATION_AND_UX_SPEC.md](../docs/V4_1_0_INTEGRATION_AND_UX_SPEC.md)
- **纯 Dart 接入文档**：[dart_runtime/README.md](../dart_runtime/README.md)
