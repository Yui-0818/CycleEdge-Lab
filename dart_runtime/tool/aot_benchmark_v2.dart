// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import 'dart:io';
import 'dart:math' as math;

import 'package:periodiq_dart_runtime/core/calendar_date.dart';
import 'package:periodiq_dart_runtime/core/ppg_signal_processor.dart';
import 'package:periodiq_dart_runtime/domain/contracts.dart';
import 'package:periodiq_dart_runtime/domain/v2/contracts_v2.dart';
import 'package:periodiq_dart_runtime/domain/v2/multimodal_fusion.dart';
import 'package:periodiq_dart_runtime/domain/v2/periodiq_v2_engine.dart';

double _pct(List<double> sorted, double p) =>
    sorted[((sorted.length - 1) * p).round().clamp(0, sorted.length - 1)];

void main(List<String> args) {
  final dir = args.isNotEmpty
      ? args.first
      : (Directory('../pretrained/v2.0.0').existsSync()
          ? '../pretrained/v2.0.0'
          : '../artifacts/release_v2.0.0');
  final manifestV2 = File('$dir/manifest_v2.json').readAsStringSync();
  final weightsV2 = File('$dir/weights_v2.piqb').readAsBytesSync();
  final calV2 = File('$dir/calibrator_v2.json').readAsStringSync();
  final calCbV2 = File('$dir/calibrator_catboost_v2.json').readAsStringSync();

  final l12Cqr = PeriodiqV2Engine.fromCalibratorJson(calV2);
  final cbSa = PeriodiqV2Engine.withMatureMlAssets(
    manifestJson: manifestV2,
    weightsBytes: weightsV2,
    fallbackCalibrator: parseCalibratorV2Json(calCbV2),
    config: const V2DualRegimeConfig(signalAwareOnly: true),
  );
  if (cbSa.bundle == null) {
    stderr.writeln('Failed to load weights_v2.piqb: ${cbSa.bundleLoadError}');
    exit(1);
  }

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

  final ppg900 = List<double>.generate(900, (int i) {
    final t = i / 30.0;
    final f = 66.0 / 60.0;
    return 180.0 + 3.5 * math.sin(2 * math.pi * f * t) + 1.0 * math.sin(4 * math.pi * f * t);
  }, growable: false);

  for (var i = 0; i < 100; i++) {
    l12Cqr.predict(ctx);
    cbSa.predict(ctx);
    PpgSignalProcessor.processTrace(ppg900, fsHz: 30.0);
  }

  final rssBefore = ProcessInfo.currentRss;
  final sw = Stopwatch();

  final l12Ms = List<double>.filled(1000, 0.0);
  for (var i = 0; i < 1000; i++) {
    sw
      ..reset()
      ..start();
    l12Cqr.predict(ctx);
    sw.stop();
    l12Ms[i] = sw.elapsedMicroseconds / 1000.0;
  }
  l12Ms.sort();

  final cbMs = List<double>.filled(1000, 0.0);
  for (var i = 0; i < 1000; i++) {
    sw
      ..reset()
      ..start();
    cbSa.predict(ctx);
    sw.stop();
    cbMs[i] = sw.elapsedMicroseconds / 1000.0;
  }
  cbMs.sort();

  final ppgMs = List<double>.filled(200, 0.0);
  for (var i = 0; i < 200; i++) {
    sw
      ..reset()
      ..start();
    PpgSignalProcessor.processTrace(ppg900, fsHz: 30.0);
    sw.stop();
    ppgMs[i] = sw.elapsedMicroseconds / 1000.0;
  }
  ppgMs.sort();

  final rssAfter = ProcessInfo.currentRss;
  print(
    '[BENCH-V2-AOT] v2_layer12_cqr(1000):    p50=${_pct(l12Ms, 0.5).toStringAsFixed(3)}ms p95=${_pct(l12Ms, 0.95).toStringAsFixed(3)}ms p99=${_pct(l12Ms, 0.99).toStringAsFixed(3)}ms',
  );
  print(
    '[BENCH-V2-AOT] catboost_mq_v2_sa(1000): p50=${_pct(cbMs, 0.5).toStringAsFixed(3)}ms p95=${_pct(cbMs, 0.95).toStringAsFixed(3)}ms p99=${_pct(cbMs, 0.99).toStringAsFixed(3)}ms',
  );
  print(
    '[BENCH-V2-AOT] PPG 30s/900smp(200):     p50=${_pct(ppgMs, 0.5).toStringAsFixed(3)}ms p95=${_pct(ppgMs, 0.95).toStringAsFixed(3)}ms p99=${_pct(ppgMs, 0.99).toStringAsFixed(3)}ms',
  );
  print(
    '[BENCH-V2-AOT] RSS=${(rssAfter / (1024 * 1024)).toStringAsFixed(2)}MB '
    '(delta=${((rssAfter - rssBefore) / (1024 * 1024)).toStringAsFixed(2)}MB)',
  );
}
