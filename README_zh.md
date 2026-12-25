# CycleEdge-Lab — 端侧纯离线生理周期预测的实证探索与零依赖部署实践

[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm_NC_1.0.0-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](pyproject.toml)
[![Dart 3.14.2 (Zero Runtime Deps)](https://img.shields.io/badge/Dart-3.14.2_Zero_Runtime_Deps-0175C2.svg)](dart_runtime/pubspec.yaml)
[![Tests](https://img.shields.io/badge/Tests-82_Python_+_35_Dart_PASS-brightgreen.svg)](#快速复现)

**[English](README.md)** | **简体中文**

> **非医疗与非避孕声明**：本项目为个人独立的端侧机器学习与统计建模实证探索，**非医疗器械**，严禁用于避孕、备孕指导、心率临床诊断或任何医疗用途。

**CycleEdge-Lab** 完整记录了一次面向 **4 GB RAM 入门级手机、100% 纯离线、零联网、零外部穿戴硬件** 的生理周期预测端侧建模实证研究。不同于只展示单次最优分数的项目，本仓累计运行 **1,301 次多随机种子实验**（`CatBoost MultiQuantile`、`LightGBM`、`Linear`、`MLP` 与闭式贝叶斯底座，5 组随机种子），完整公开了我们在锁仓盲测前捕获并修复的三类典型 ML 工程陷阱，以及跨语言逐比特一致的零依赖纯 Dart 推理与手机 PPG 信号解算运行时。

---

## 核心收获与 6 条反直觉工程经验

1. **为什么 4 大 ML 残差家族在真实盲测中输给了 0 KB 闭式贝叶斯模型**
   - 经期长度存在约 74% 不可约减的个体内生理随机波动。在 `M = 111` 真实洁净室单次盲测中，纯闭式分层贝叶斯底座（**9 档年龄插值 Log-NIG + 折现双阈值 Huber Welford + Fenton-Wilkinson 漏记识别 + Hawkins 双通道 CUSUM**，`0 KB` 权重，`<= 688 B` 状态 JSON）相对经典 EMA/贝叶斯基线（`stat_v1`）实现 **`ΔMAE = -0.423 d [-0.644, -0.215]`** 与逾期 `+5/+7 d` MAE **`-40.3%`** 跃升。
   - 反观 4 个常开 ML 残差家族，在真实盲测总体上反而劣化 `+0.004..+0.009 d`，在 `n >= 6` 切片上劣化 **`+0.114..+0.133 d`**。**经验**：当严格盲测支持 0 KB 闭式模型时，果断交付更简稳的实证赢家，拒绝为复杂度买单。

2. **在解锁测试集前揪出一个静默的「分位双重计宽」Bug**
   - Iter 1 中残差树拟合 `delta_y = y - q50_stat`，但融合层把 `raw_q[k]` 直接叠加到 `(q_lo_stat, q_50_stat, q_hi_stat)` 上，重复计入了底座区间宽度，导致 CatBoost 出现 **70% 误触 OOD 熔断（`145/208`）**。
   - 通过在类型锁死的 6 步串行管道中对齐偏移量 `delta_offset[k] = raw_q[k] - (q_k_stat - q_50_stat)`，误触 OOD 瞬间从 **`145/208 → 0/208`**。

3. **小样本选择偏差过拟合陷阱（`real_only` vs 普通人群）**
   - 仅在小规模 NFP 临床队列（`M = 581`，21–39 岁，极少 `<24 d` 短周期与 PCOS）上微调并启用负向冷启动保形缩放，虽在验证集上好看，却导致普通人群冷启动覆盖率暴跌至 **`71.85%`**、PCOS CRPS 从 `+8.3%` 恶化到 `-7.7%`。
   - 改用 Sim+Real 联合训练（含 Modality Dropout）、保留 Level 0-B 冷启动直通、并对稀疏桶（`M_b <= 15`）施加非收缩下限后彻底根除。

4. **整数日历晶格悖论与 6 重自动化防泄漏 CI 门禁**
   - 连续浮点预测值直接算 `±3 d` 命中率会产生 6 格 vs 7 格晶格偏差，统一改用 `round_half_even` 整数日评估后悖论消除（`69.8%` vs `67.9%`）。
   - 全流程强制通过 **6 重防泄漏 CI 断言**（受试者零交集、严格时间单调、进行中经期掩蔽、禁止事后汇总列与无身高 BMI、100% 纯真实评估集、以及**受试者内置换金丝雀**）。

5. **不靠穿戴设备突破纯日历天花板：双体制（`n < 6` vs `n >= 6`）+ `signal_aware_only` + 8 套缺失基准**
   - 引入 **6 项零硬件/纯手机可选信号**（全部可跳过或默认关闭 Opt-in）：`S1` 2 秒冷启动先验、`#1` 一键干扰标记、`#3` 无身高 90 天相对体重变化（`ΔW/W₀`）、`#4` 零权限本地时区跳变、`#5` Opt-in 三档宫颈黏液、`#6` Opt-in 后置摄像头+闪光灯晨起 PPG 静息心率（`SQI >= 0.75` Fail-Closed 门禁）。
   - `n < 6` 严格走纯闭式 Layer 1+2，`n >= 6` 的 `PIQB v1 (F=14)` 残差树启用 **`signal_aware_only = true`**：无可选信号时保持真实队列 **严格 `0.000 d` 零回归**，在混合缺失（`M7`）下实现 **`-0.129 d` MAE / `-18.9%` CRPS / 不规律与 PCOS `-0.294 d`**。

6. **零外部依赖的逐比特一致端侧部署（`PIQB v1` + 纯 Dart PPG 解算器）**
   - 自研 8 字节对齐小端二进制格式 `PIQB v1`（`F=7` 仅 `24.21 KB`，`F=14` 仅 `46.69 KB`）+ 五重 Fail-Closed 纯 Dart 加载器（体积、SemVer、纯 Dart FIPS 180-4 SHA-256、对齐有限性、金丝雀 `<= 1e-12`）+ Cube-Fold 精确 TreeSHAP + 纯数学 30 fps PPG 解算器。
   - 全量 **1,600 组跨语言黄金向量对拍**（v1 500+500 + v2 500 + PPG 100）：混合树与 PPG BPM **`0.000e+0` 逐比特一致**，Windows x64 AOT 单次预测 p99 **`0.22–1.34 ms`**，30 秒（900 采样）PPG 解算 p99 **`0.55 ms`**，进程常驻内存 RSS **`16.96 MB`**。

---

## 核心实证基准表

### Track 1 — 真实洁净室单次盲测（Utah Creighton，`M = 111`, `N = 590`，全可选信号 = `None`）

| 模型 | 权重体积 | Overall MAE | ΔMAE vs `stat-v1` (95% CI) | `n >= 6` MAE | ±3d 命中率 | CRPS | 逾期 `+5/+7d` MAE | 交叉率 |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `stat_v1`（冻结基线） | `0 KB` | `3.984 d` | baseline | `3.151 d` | `67.9%` | `3.221` | `11.59 d` | `0.0000` |
| **`v1.0.0 adaptive_v2`（v1 冠军）** | **`0 KB`** | **`3.561 d`** | **`-0.423 [-0.644, -0.215]`** | **`2.781 d`** | **`69.8%`** | **`2.775`** | **`6.92 d (-40.3%)`** | **`0.0000`** |
| **`v2_layer12_cqr`（v2 默认冠军）** | **`0 KB`** | **`3.561 d`** | **`-0.423 [-0.644, -0.215]`** | **`2.781 d`** | **`69.8%`** | `2.854` | `6.92 d` | **`0.0000`** |
| **`catboost_mq_v2_sa`（`F=14`, 信号感知）** | `46.69 KB` | **`3.561 d`** | **`-0.423 [-0.644, -0.215]`** | **`2.781 d`** | **`69.8%`** | `2.853` | `6.92 d` | **`0.0000`** |
| 常开 ML（`catboost`/`lgbm`/`linear`/`mlp`） | `0.2–52 KB` | `3.568–3.570 d` | `-0.415 ~ -0.416` | `2.895–2.914 d`（`+0.11~0.13 d`） | `69.7%` | `2.858–2.860` | `6.92 d` | `0.0000` |

> **诚实 `UNVERIFIED` 声明**：受 Cloudflare 拦截的 `Marquette NFP`（`CC-BY-NC-ND-4.0`）与需 DUA 凭证的 `PhysioNet mcPHASES` 严格隔离排除，在审计报告中如实标为 **`UNVERIFIED`**（`G-C5`）。

### Track 2 — 八套多信号缺失压力基准（合成独立盲测集，每套 `M = 3,000` 受试者）

| 评估套件 | `v1_adaptive_v2` MAE / CRPS | `v2_layer12_cqr` MAE / ΔMAE (95% CI) | `v2_layer12_cqr` CRPS / Cov80 | `catboost_mq_v2_sa` MAE / CRPS | 规律 vs 不规律/PCOS 表现 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `M0_skeleton_only`（100% 缺失） | `2.792 / 2.640` | `2.792 / -0.001` | `2.616 / 85.5%` | `2.792 / 2.640` | 零过拟合 |
| `M1_onboarding_only`（`+S1`） | `2.792 / 2.640` | **`2.725 / -0.067 [-0.074, -0.060]`** | `2.560 / 84.7%` | **`2.714 / 2.522`** | `n < 6` 冷启动下降 `-0.156 d` |
| `M2_disruptor_only`（`+#1`） | `2.792 / 2.640` | `2.792 / -0.001` | `2.616 / 85.5%` | `2.781 / 2.577` | `0.00 d` 冲击隔离经单测/黄金集验证 |
| `M3_weight_delta_only`（`+#3`） | `2.792 / 2.640` | `2.792 / -0.001` | `2.616 / 85.5%` | `2.783 / 2.596` | 无身高 `ΔW/W₀` 覆盖率保护 |
| `M4_timezone_only`（`+#4`） | `2.792 / 2.640` | `2.788 / -0.005 [-0.006, -0.003]` | `2.625 / 85.4%` | `2.788 / 2.646` | 零权限跨时区跳变稳健性 |
| `M5_mucus_optin`（`+#5`） | `2.792 / 2.640` | **`2.726 / -0.066 [-0.076, -0.057]`** | **`2.208 (-16.4%) / 82.0%`** | `2.740 / 2.220` | 规律 **`-0.053 d`**（不退化）/ PCOS **`-0.140 d`** |
| `M6_ppg_rhr_optin`（`+#6`） | `2.792 / 2.640` | **`2.766 / -0.026 [-0.030, -0.023]`** | `2.528 / 85.3%` | `2.765 / 2.543` | 含 `±1.8 bpm` 噪声 + 25% 低 SQI 拒收仍稳健 |
| **`M7_random_partial`（混合）** | `2.792 / 2.640` | **`2.663 / -0.129 [-0.140, -0.119]`** | **`2.142 (-18.9%) / 81.6%`** | `2.664 / 2.139` | 规律 `-0.106 d` / 不规律与 PCOS **`-0.294 d`** |

### 纯 Dart 跨语言对拍与 AOT 性能实测（`dart_runtime/`，Windows x64）

| 模块（零外部运行时依赖） | Python ↔ Dart 最大误差 | AOT p50 | AOT p99 | 门禁 |
| :--- | :--- | ---: | ---: | :---: |
| `AdaptiveV2Engine`（500 组） | `2.558e-13 d` | `0.138 ms` | **`0.220 ms`** | PASS |
| `HybridEdgeAiEngine`（`PIQB v1 F=7`, 500 + 104 TreeSHAP） | **`0.000e+0 d`**（逐比特一致） | `0.960 ms` | **`1.194 ms`** | PASS |
| `PeriodiqV2Engine`（`v2_layer12_cqr` / `catboost_mq_v2_sa`） | `1.421e-14 d` / `6.673e-8 d` | `0.95 ms` | **`1.34 ms` / `1.32 ms`** | PASS |
| `PpgSignalProcessor`（100 波形；30s / 900 采样） | **`bpm 0.000e+0`**, `sqi 5.55e-17` | `0.323 ms` | **`0.547 ms`** | PASS |
| 100 周期全量重放 & 进程常驻内存（RSS） | JSON 逐字节等价（`<= 688 B`） | `1.060 ms` | **`1.295 ms`** | **RSS `16.96 MB`** |

---

## 快速复现

```bash
# 1. Python 测试套件（内部包名：periodiq_ml，Python 3.11）
conda create -n periodiq_ml python=3.11 -y
conda run -n periodiq_ml pip install -e ".[dev]"
conda run -n periodiq_ml python -m pytest -v

# 2. 纯 Dart 零依赖运行时（开箱直接对拍仓内 pretrained/ 冻结包）
cd dart_runtime
fvm dart analyze
fvm dart test -r compact
```

## 深度报告与文档索引

- **量化实证总报告**：[v1.0.0 建模与盲测审计](reports/FINAL_QUANTITATIVE_REPORT.md) | [v2.0.0 双体制多信号双轨审计](reports/FINAL_V2_MULTIMODAL_REPORT.md)
- **架构与交互规范**：[ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md) | [移动端 SQLite 迁移与渐进式 UX 规范](docs/V4_1_0_INTEGRATION_AND_UX_SPEC.md)
- **模型卡与冻结权重**：[MODEL_CARD_v1.0.0.md](docs/MODEL_CARD_v1.0.0.md) | [MODEL_CARD_v2.0.0.md](docs/MODEL_CARD_v2.0.0.md) | `pretrained/{v1.0.0,v2.0.0}/`（SHA-256 全量校验）
- **治理与许可**：[LICENSE](LICENSE)（`PolyForm Noncommercial 1.0.0`） | [NOTICE](NOTICE) | [COMMERCIAL.md](COMMERCIAL.md) | [PRIVACY.md](PRIVACY.md) | [SECURITY.md](SECURITY.md) | [CHANGELOG.md](CHANGELOG.md)
