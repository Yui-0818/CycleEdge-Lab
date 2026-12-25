# PeriodIQ v4.1.0 多信号端侧集成、SQLite 迁移与 Astral 液态玻璃 UX 规范

> **文档定位**：本规范定义 `PeriodIQ ML v2.0.0`（双体制多信号预测架构）接入 `PeriodIQ v4.1.0` 主仓的完整工程契约，涵盖 SQLCipher `schema_v2` 向前迁移 DDL、6 项零硬件可选信号的渐进式披露（Progressive Disclosure）Astral 液态玻璃交互规范、Android Camera2 / PPG SQI 握手协议与 Privacy Gate v2 零联网/零 GPS 验证清单。  
> **核心原则**：**死守 3 秒极简主流程**——所有新增输入均为**可选 / 可折叠 / 可一键跳过**；`#5` 宫颈黏液与 `#6` 摄像头 PPG 严格**默认关闭（Opt-in）**；零医疗器械/非避孕克制文案；零新增网络/位置权限。

---

## 1. SQLCipher 数据库向前迁移 DDL（`PRAGMA user_version = 2`）

本迁移在既有 `schema_v1` 基础上严格执行**纯增量向前兼容迁移**（不删除或重命名任何 v1 列，确保旧备份可平滑升级，且 `cycles` / `daily_records` 零破坏）：

```sql
-- PeriodIQ v4.1.0 Forward Migration: user_version 1 -> 2
-- Executed inside a single SQLCipher transaction; idempotent check via PRAGMA user_version.

BEGIN IMMEDIATE TRANSACTION;

-- 1) #1 One-Tap Cycle Disruptor Flags bitmask (0 = none)
--    bit0=illness(1), bit1=emergency_contraception(2), bit2=travel_jetlag(4),
--    bit3=high_stress(8), bit4=medication(16)
ALTER TABLE cycles ADD COLUMN disruptor_flags INTEGER NOT NULL DEFAULT 0;

-- 2) S1 Optional Cold-Start Self-Report Prior on vault_profile (nullable, skippable)
--    typical_cycle_days: NULL or [18, 60]
--    self_regularity: NULL or 'regular' | 'moderate' | 'irregular'
ALTER TABLE vault_profile ADD COLUMN typical_cycle_days REAL;
ALTER TABLE vault_profile ADD COLUMN self_regularity TEXT
    CHECK (self_regularity IS NULL OR self_regularity IN ('regular', 'moderate', 'irregular'));

-- 3) #3 Multi-Point Timestamped Weight Logs (relative ΔW/W_0 only; ZERO height/BMI columns!)
CREATE TABLE IF NOT EXISTS weight_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_date TEXT NOT NULL UNIQUE, -- ISO-8601 YYYY-MM-DD (one canonical entry per day)
    weight_kg REAL NOT NULL CHECK (weight_kg >= 25.0 AND weight_kg <= 250.0),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_weight_logs_date ON weight_logs(recorded_date DESC);

-- 4) Unified Causal Multi-Signal Table for #4 Timezone, #5 Mucus (Opt-in), #6 PPG RHR (Opt-in)
--    signal_type: 'tz_offset_min' | 'cervical_mucus' | 'ppg_rhr'
--    value_num:   utc_offset_minutes (for tz) or bpm (for ppg_rhr)
--    value_text:  'dry' | 'sticky' | 'eggwhite' (for cervical_mucus)
--    sqi:         [0.0, 1.0] (for ppg_rhr; NULL for non-sensor signals)
--    accepted:    1 if passed Fail-Closed gate (sqi >= 0.75 & 40 <= bpm <= 110), else 0
CREATE TABLE IF NOT EXISTS cycle_signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_date TEXT NOT NULL,        -- ISO-8601 YYYY-MM-DD
    signal_type TEXT NOT NULL CHECK (signal_type IN ('tz_offset_min', 'cervical_mucus', 'ppg_rhr')),
    value_num REAL,
    value_text TEXT,
    sqi REAL CHECK (sqi IS NULL OR (sqi >= 0.0 AND sqi <= 1.0)),
    accepted INTEGER NOT NULL DEFAULT 1 CHECK (accepted IN (0, 1)),
    created_at TEXT NOT NULL,
    UNIQUE(recorded_date, signal_type)
);
CREATE INDEX IF NOT EXISTS idx_cycle_signals_type_date
    ON cycle_signals(signal_type, recorded_date DESC);

PRAGMA user_version = 2;

COMMIT;
```

### 1.1 迁移与隐私边界不变量
- **零身高/BMI 列**：`weight_logs` 与 `vault_profile` 严禁引入 `height_cm` 或 `bmi`。
- **零精确地理坐标**：`tz_offset_min` 仅存储整数分钟偏移（如 `+480`、`-300`），严禁存储城市名、经纬度或 IANA 位置历史。
- **备份加密一致性**：新增两表自动随 SQLCipher 主库加密导出/导入，不产生独立明文文件。

---

## 2. Astral 液态玻璃渐进式披露 UX 规范（Progressive Disclosure）

设计基调延续 PeriodIQ v4.x **Astral 液态玻璃（Liquid Glass）**克制美学：**首页保持 3 秒打卡纯净态，不堆叠表单，零医学术语，零焦虑措辞**。

| 信号 | 默认开关 | 交互入口与 3 秒体验设计 | 视觉反馈与非医疗文案 |
| :--- | :---: | :--- | :--- |
| **S1 冷启动自报先验** | 首次引导可见（**可一键跳过**） | 首次初始化 Vault 时弹出单页轻卡片：**“通常间隔几天？”**（默认未选，滑块/快捷芯片 `26 / 28 / 30 / 32`）+ **“平时规律吗？”**（`较规律 / 偶有波动 / 波动较大`），右上角显著 **“跳过”**（2 秒完成或 0 秒跳过）。 | 跳过时完全不打扰；填写后在首周期预测卡片角落淡显 `基于初始参考，随记录自动校准`（无百分比/技术词）。 |
| **#1 一键周期干扰标记** | 默认可用（**折叠药丸**） | ① **经期编辑/新增面板**：底部折叠行“本周期有特殊情况吗？”展开 5 枚 1-tap 液态玻璃药丸（`生病发热` / `紧急避孕` / `跨时区差旅` / `重大压力` / `药物影响`）；② **逾期提醒卡**：当 `current_cycle_day > q85` 时附带 1 枚轻提示按钮 `标记特殊情况`；③ **历史标尺（History Ruler）**：已标记周期在刻度下方展示极小柔和星点徽章。 | 标记后在 Insights 解释层温柔提示：`已将该周期标为特殊干扰，避免影响后续常规节律推算`（底层权重自动置 `0.0`）。 |
| **#3 多点体重相对变化** | 默认可用（**设置/个人档案折叠项**） | 仅在用户主动更新 Vault Profile 体重时，自动追加一条带日期的 `weight_logs` 记录（**零额外弹窗、零每日提醒、零身高输入**）。 | 若 90 天内无明显变化则完全静默；若 `|ΔW/W₀| >= 5%`，在窗口说明中温和提示：`近期身体状态变化较大，预测窗口已适当放宽`。 |
| **#4 本地时区被动跳变** | 默认开启（**零权限静默检测**） | 应用冷启动时读取 `DateTime.now().timeZoneOffset.inMinutes` 与上次记录比对；若差值 `< 4 小时` 完全静默；若 `>= 4 小时` 且本周期尚未提示，首页顶部展示**单次可划掉柔光横幅**：`检测到跨时区变化，需要为本周期标记“差旅/倒时差”吗？`（`标记` / `忽略`）。 | 100% 离线，**不请求定位/GPS/网络权限**；用户点击忽略后本周期不再重复弹出。 |
| **#5 宫颈黏液（3 档）** | **默认关闭（Opt-in）** | 仅当用户在 `设置 → 进阶记录（可选）` 手动打开后，日常记录面板才浮现一行极简三段胶囊：**`偏干` / `黏稠` / `蛋清拉丝`**（1-tap 选中，再次点击取消）。 | 检测到有效峰值日过渡（`蛋清拉丝 → 偏干/黏稠`）时，静默融合进当期预测并在 Insights 显示：`结合近期自然观察，预测窗口已进一步收窄`（严禁出现“排卵受孕/安全期”字样）。 |
| **#6 摄像头+闪光灯晨起 PPG** | **默认关闭（Opt-in）** | 仅当用户在 `设置 → 进阶记录（可选）` 手动开启并授予**仅使用期间相机权限**后，首页工具栏出现轻量心率图标。点击进入全屏 Astral 柔光采集页：顶部 1 行引导 `轻覆后置镜头与闪光灯，保持静止约 20–30 秒`，中央液态玻璃**实时 SQI 质量环**（红=未贴合/抖动，琥珀=稳定中，柔绿=`SQI >= 0.75` 达标），倒计时结束自动关闭闪光灯并显示结果。 | 若 `SQI < 0.75` 或超出 `40–110 bpm`，温和提示 `信号抖动较大，本次未计入统计，可稍后重试`（**Fail-Closed 绝不污染基线**）；连续多日达标后仅作个人趋势统计参考，不作心率医疗诊断。 |

---

## 3. Android Camera2 / 闪光灯 PPG 与纯 Dart 领域层握手契约

为死守 `lib/domain/` **纯 Dart 零平台依赖**红线，摄像头采集与信号解算严格分层解耦：

1. **平台采集层（`lib/platform/ppg/`，Android Kotlin Camera2 / Windows 不可用自动隐藏）**：
   - 使用 `Camera2` 低分辨率 `YUV_420_888`（`176×144` 或 `320×240`）`30 fps` 固定帧率，锁定 `CONTROL_AE_LOCK = true`、`CONTROL_AWB_LOCK = true` 并开启 `FLASH_MODE_TORCH`。
   - **安全热保护**：单次采集硬上限 `35 秒` 自动关闭闪光灯；应用退后台（`onPause`）立即释放相机与闪光灯。
   - 每帧仅在原生侧计算中心 ROI（`64×64`）的红通道均值（`double`）与饱和像素占比（`double`），通过 `EventChannel` 以 `30 Hz` 仅流式吐出 `(timestampMs, redMean, saturatedRatio)` 标量流——**图像帧 0 落盘、0 缓存、0 上传**。
2. **纯 Dart 信号处理层（`lib/domain/algo/ppg_signal_processor.dart`）**：
   - 1:1 复现 Python `ppg_signal_processor.py`（线性/滑窗去趋势 → 二阶 Butterworth `0.65–3.0 Hz` 带通滤波 → 归一化自相关 + 抛物线亚采样插值 → 四维 `SQI` 评分）。
   - 采集结束时仅将 `(recorded_date, bpm, sqi, accepted)` 写入 SQLCipher `cycle_signals` 表，原始 30 秒波形即刻释放不落盘。

---

## 4. 开发者接入与零样板调用契约（Ergonomics）

- **单入口自动双体制路由**：上层 `PredictionRepository` 只需构造 `MultiModalPredictionContext`（任意缺省信号传 `null` 或空列表即可，零额外样板代码），调用统一入口 `predict(context)`：
  - 所有可选信号为空时 → 自动退化为与 `v1.0.0` `statistical_adaptive_v2` **逐比特等价**；
  - `n_valid_cycles < 6` → 自动执行 **Layer 1（`AdaptiveV2Enhanced`）+ Layer 2（`IntraCycleSignalFusion`）**；
  - `n_valid_cycles >= 6` → 若启用了经实证晋升的 `PIQB v1 (F=14)` 残差包则走安全 6 步管道，否则直通 Layer 1+2；任意异常按五重 Fail-Closed 逐级回退至 `AdaptiveV2` / `stat-v1`。

---

## 5. Privacy Gate v2 核验清单（v4.1.0 发版必检）

- [ ] `AndroidManifest.xml` Release 清单**严格不含** `INTERNET`、`ACCESS_FINE_LOCATION`、`ACCESS_COARSE_LOCATION`、`ACCESS_BACKGROUND_LOCATION`。
- [ ] `CAMERA` 权限声明 `android:required="false"`（支持无摄像头设备正常安装），且仅在用户主动开启 `#6` Opt-in 开关后动态申请。
- [ ] `layer_dependency_test.dart` 验证 `lib/domain/` 零 `package:flutter`、零 `dart:io`、零平台插件导入。
- [ ] `weight_logs` / `cycle_signals` 全量落入 SQLCipher 加密库，零明文临时文件、零相机帧落盘。
- [ ] 三语文案（中/英/西）全量通过非医疗/非避孕合规审查。
