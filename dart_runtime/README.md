# PeriodIQ Pure-Dart On-Device Inference Runtime (`dart_runtime`)

Zero-dependency pure-Dart inference runtime (`dependencies:` empty in `pubspec.yaml`) supporting **both v1.0.0 (App v4.0.x)** and **v2.0.0 Dual-Regime Multi-Signal (App v4.1.0)**.

## Engines Included

### v1.0.0 (Frozen & Regression-Free)
1. **`AdaptiveV2Engine` (`statistical_adaptive_v2`)** — v1.0.0 Production Champion (`AdaptiveModelState` `schemaVersion = 2`, `< 1 KB` JSON, Log-NIG + Huber Welford + SkipTrack + Hawkins CUSUM).
2. **`HybridEdgeAiEngine` (`hybrid_edge_ai_v1`)** — PIQB v1 oblivious-tree residual engine (`24.21 KB`, `F=7`, 5-gate Fail-Closed SHA-256 + canary self-test `<= 1e-12`, Cube-Fold exact TreeSHAP, 4-state degradation).

### v2.0.0 / App v4.1.0 Dual-Regime Multi-Signal (New)
3. **`PeriodiqV2Engine`** — Single ergonomic zero-boilerplate facade:
   - **Default Champion (`v2_layer12_cqr`)**: Layer 1 (`AdaptiveV2Enhanced`: `S1` cold-start prior, `#1` disruptor immunity, `#3` height-free `ΔW/W₀`, `#4` zero-perm timezone jump) + Layer 2 (`IntraCycleSignalFusion`: `#5` opt-in cervical mucus Peak Day, `#6` opt-in camera+flash PPG RHR luteal shift) + Mondrian CQR-r (`calibrator_v2.json`). Exact `0.0` regression when all optional signals are omitted.
   - **Optional Mature ML (`catboost_mq_v2_sa`)**: Dual-Regime `n < 6` vs `n >= 6` `F=14` `PIQB v1` (`weights_v2.piqb`, `46.69 KB`, `signalAwareOnly: true`, 5-gate Fail-Closed verified, 4-state fallback to `stat_v1_emergency`).
4. **`PpgSignalProcessor`** — Zero-dependency pure-Dart rear-camera + flash 30 fps PPG processor (detrend, zero-phase 2nd-order Butterworth bandpass `0.65–3.0 Hz`, autocorrelation + parabolic sub-sample interpolation, Goertzel SNR, Fail-Closed `sqi >= 0.75 && 40 <= bpm <= 110`).

## Quickstart (App v4.1.0 — 1-Call Zero-Boilerplate API)

```dart
import 'package:periodiq_dart_runtime/core/calendar_date.dart';
import 'package:periodiq_dart_runtime/core/ppg_signal_processor.dart';
import 'package:periodiq_dart_runtime/domain/v2/contracts_v2.dart';
import 'package:periodiq_dart_runtime/domain/v2/periodiq_v2_engine.dart';

// 1. Default production engine (v2_layer12_cqr): works with zero optional signals!
final engine = PeriodiqV2Engine.fromCalibratorJson(calibratorV2Json);
final result = engine.predict(
  MultiModalPredictionContext(
    referenceDate: CalendarDate(2026, 6, 1),
    cycles: cyclesV2,
  ),
);

// 2. Optional mature ML (F=14 PIQB v1, signal-aware only, 5-gate Fail-Closed):
final mlEngine = PeriodiqV2Engine.withMatureMlAssets(
  manifestJson: manifestV2Json,
  weightsBytes: weightsV2Bytes,
  fallbackCalibrator: parseCalibratorV2Json(calibratorV2Json),
);

// 3. Process a 30-second (900-sample @ 30fps) rear-camera red-channel trace:
final ppg = PpgSignalProcessor.processTrace(redChannelSamples, fsHz: 30.0);
if (ppg.accepted) {
  final reading = PpgRhrReading(
    recordedDate: CalendarDate(2026, 6, 1),
    bpm: ppg.bpm!,
    sqi: ppg.sqi,
  );
  // Persist locally in SQLCipher cycle_signals — never leaves the device!
}
```

## Drop-In Integration Map into `PeriodIQ`

Keep the host `PeriodIQ` repository strictly decoupled during standalone modeling. When promoting into the host Flutter app, copy files as follows (zero external runtime dependencies required):

| Source in `dart_runtime/lib/` | Destination in `PeriodIQ/lib/` | Notes |
| :--- | :--- | :--- |
| `core/sha256_pure.dart` | `lib/core/sha256_pure.dart` | New zero-dependency FIPS 180-4 SHA-256 |
| `core/special_math.dart` | `lib/core/special_math.dart` | New zero-dependency special functions |
| `core/ppg_signal_processor.dart` | `lib/core/ppg_signal_processor.dart` | New zero-dependency 30fps PPG processor |
| `core/calendar_date.dart`, `core/py_math.dart` | Already present in `lib/core/` | Reuse existing host files (identical semantics) |
| `domain/contracts.dart` | Reuse host entities | Add `AdaptiveModelState` (`schemaVersion = 2`) & `extractFeaturesV1` — **never** modify v1 `StatisticalModelState` |
| `domain/adaptive_v2/*` | `lib/domain/algo/adaptive_v2/` | Update relative imports to `package:periodiq/...` |
| `domain/hybrid/*` | `lib/domain/algo/hybrid/` | Update relative imports to `package:periodiq/...` |
| `domain/v2/*` | `lib/domain/algo/v2/` | v4.1.0 multi-signal contracts, fusion, & `PeriodiqV2Engine` |

Asset placement (Privacy Gate v2):
- `pretrained/v1.0.0/{weights.piqb,manifest.json}` → `PeriodIQ/assets/models/hybrid_mq_residual/`
- `pretrained/v2.0.0/{calibrator_v2.json,weights_v2.piqb,manifest_v2.json}` → `PeriodIQ/assets/models/hybrid_mq_v2_sa/`
- Golden vector JSON fixtures → `PeriodIQ/test/fixtures/models/` (never inside `assets/`)

## Local Verification Commands (always via `fvm dart`)

Tests automatically resolve bundles from `../pretrained/{v1.0.0,v2.0.0}` (with fallback to `../artifacts/release_{v1.0.0,v2.0.0}`), so a fresh clone runs immediately out of the box:

```powershell
cd dart_runtime
fvm dart pub get --offline
fvm dart analyze
fvm dart test -r compact
```

License: `PolyForm-Noncommercial-1.0.0`. Non-medical statistical estimation only.
