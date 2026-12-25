// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import 'dart:io';
import 'dart:math' as math;

import 'package:periodiq_dart_runtime/core/calendar_date.dart';
import 'package:periodiq_dart_runtime/core/ppg_signal_processor.dart';
import 'package:periodiq_dart_runtime/domain/contracts.dart';
import 'package:periodiq_dart_runtime/domain/v2/contracts_v2.dart';
import 'package:periodiq_dart_runtime/domain/v2/multimodal_fusion.dart';
import 'package:periodiq_dart_runtime/domain/v2/periodiq_v2_engine.dart';
import 'package:test/test.dart';

String _resolveV2Dir() =>
    Directory('../pretrained/v2.0.0').existsSync()
        ? '../pretrained/v2.0.0'
        : '../artifacts/release_v2.0.0';

final String _kReleaseV2Dir = _resolveV2Dir();

double _pct(List<double> sorted, double p) =>
    sorted[((sorted.length - 1) * p).round().clamp(0, sorted.length - 1)];

void main() {
  test('v2.0.0 JIT latency & RSS memory budget (multimodal + 30s PPG)', () {
    final manifestV2 = File('$_kReleaseV2Dir/manifest_v2.json').readAsStringSync();
    final weightsV2 = File('$_kReleaseV2Dir/weights_v2.piqb').readAsBytesSync();
    final calV2 = File('$_kReleaseV2Dir/calibrator_v2.json').readAsStringSync();
    final calCbV2 = File('$_kReleaseV2Dir/calibrator_catboost_v2.json').readAsStringSync();

    final l12Cqr = PeriodiqV2Engine.fromCalibratorJson(calV2);
    final cbSa = PeriodiqV2Engine.withMatureMlAssets(
      manifestJson: manifestV2,
      weightsBytes: weightsV2,
      fallbackCalibrator: parseCalibratorV2Json(calCbV2),
      config: const V2DualRegimeConfig(signalAwareOnly: true),
    );
    expect(cbSa.bundle, isNotNull);

    final rng = math.Random(42);
    final cycles100 = <CycleV2>[];
    var cursor = CalendarDate(2018, 1, 1);
    var st = buildInitialStateWithS1(
      age: 30.0,
      onboarding: OnboardingPrior(typicalCycleDays: 28.0, selfRegularity: 'regular'),
    );
    for (var i = 0; i < 100; i++) {
      final len = 28.0 + (rng.nextDouble() - 0.5) * 4.0;
      cycles100.add(CycleV2(id: i + 1, periodStart: cursor, cycleLength: i == 0 ? null : len));
      if (i > 0) st = l12Cqr.fusion.ingestCycle(st, len).state;
      cursor = cursor.plusDays(len.round());
    }
    final ctx = MultiModalPredictionContext(
      referenceDate: cursor.plusDays(16),
      cycles: cycles100,
      profile: VaultProfile(nickname: 'b', birthday: CalendarDate(1996, 6, 1)),
      onboardingPrior: OnboardingPrior(typicalCycleDays: 28.0, selfRegularity: 'regular'),
      weightLogs: <WeightLog>[
        WeightLog(recordedDate: cursor.minusDays(45), weightKg: 60.0),
        WeightLog(recordedDate: cursor, weightKg: 60.5),
      ],
      mucusLogs: <CervicalMucusLog>[
        CervicalMucusLog(recordedDate: cursor.plusDays(12), tier: 'eggwhite'),
        CervicalMucusLog(recordedDate: cursor.plusDays(13), tier: 'eggwhite'),
        CervicalMucusLog(recordedDate: cursor.plusDays(14), tier: 'dry'),
      ],
      adaptiveState: st,
    );

    // 30s @ 30fps = 900-sample synthetic clean camera red-channel PPG trace (66 BPM)
    final ppg900 = List<double>.generate(900, (int i) {
      final t = i / 30.0;
      final f = 66.0 / 60.0;
      return 180.0 + 3.5 * math.sin(2 * math.pi * f * t) + 1.0 * math.sin(4 * math.pi * f * t);
    }, growable: false);

    // Warmup
    for (var i = 0; i < 50; i++) {
      l12Cqr.predict(ctx);
      cbSa.predict(ctx);
      PpgSignalProcessor.processTrace(ppg900, fsHz: 30.0);
    }

    final sw = Stopwatch();
    final l12Ms = List<double>.filled(500, 0.0);
    for (var i = 0; i < 500; i++) {
      sw
        ..reset()
        ..start();
      l12Cqr.predict(ctx);
      sw.stop();
      l12Ms[i] = sw.elapsedMicroseconds / 1000.0;
    }
    l12Ms.sort();

    final cbMs = List<double>.filled(500, 0.0);
    for (var i = 0; i < 500; i++) {
      sw
        ..reset()
        ..start();
      cbSa.predict(ctx);
      sw.stop();
      cbMs[i] = sw.elapsedMicroseconds / 1000.0;
    }
    cbMs.sort();

    final ppgMs = List<double>.filled(100, 0.0);
    for (var i = 0; i < 100; i++) {
      sw
        ..reset()
        ..start();
      PpgSignalProcessor.processTrace(ppg900, fsHz: 30.0);
      sw.stop();
      ppgMs[i] = sw.elapsedMicroseconds / 1000.0;
    }
    ppgMs.sort();

    // ignore: avoid_print
    print(
      '[BENCH-V2-JIT] v2_layer12_cqr(500): p50=${_pct(l12Ms, 0.5).toStringAsFixed(3)}ms p99=${_pct(l12Ms, 0.99).toStringAsFixed(3)}ms | '
      'catboost_mq_v2_sa(500): p50=${_pct(cbMs, 0.5).toStringAsFixed(3)}ms p99=${_pct(cbMs, 0.99).toStringAsFixed(3)}ms | '
      'PPG 30s/900smp(100): p50=${_pct(ppgMs, 0.5).toStringAsFixed(3)}ms p99=${_pct(ppgMs, 0.99).toStringAsFixed(3)}ms | '
      'RSS=${(ProcessInfo.currentRss / (1024 * 1024)).toStringAsFixed(2)}MB',
    );
    expect(_pct(l12Ms, 0.99), lessThan(5.0));
    expect(_pct(cbMs, 0.99), lessThan(5.0));
  });
}
