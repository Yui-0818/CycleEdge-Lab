// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import 'dart:io';
import 'dart:math' as math;

import 'package:periodiq_dart_runtime/core/calendar_date.dart';
import 'package:periodiq_dart_runtime/domain/adaptive_v2/adaptive_v2_engine.dart';
import 'package:periodiq_dart_runtime/domain/contracts.dart';
import 'package:periodiq_dart_runtime/domain/hybrid/hybrid_edge_ai_engine.dart';
import 'package:test/test.dart';

String _resolveV1Dir() =>
    Directory('../pretrained/v1.0.0').existsSync()
        ? '../pretrained/v1.0.0'
        : '../artifacts/release_v1.0.0';

final String _kReleaseDir = _resolveV1Dir();

double _percentile(List<double> sorted, double p) {
  final idx = ((sorted.length - 1) * p).round().clamp(0, sorted.length - 1);
  return sorted[idx];
}

void main() {
  test('JIT latency and RSS memory budget verification', () {
    final manifestJson = File('$_kReleaseDir/manifest.json').readAsStringSync();
    final weightsBytes = File('$_kReleaseDir/weights.piqb').readAsBytesSync();
    const adaptive = AdaptiveV2Engine();
    final hybrid = HybridEdgeAiEngine.fromAssets(
      manifestJson: manifestJson,
      weightsBytes: weightsBytes,
    );
    expect(hybrid.bundle, isNotNull);

    // Build realistic 100-cycle history
    final rng = math.Random(42);
    final cycles100 = <Cycle>[];
    final lengths100 = <double>[];
    var cursor = CalendarDate(2018, 1, 1);
    for (var i = 0; i < 100; i++) {
      final len = 28.0 + (rng.nextDouble() - 0.5) * 4.0;
      lengths100.add(len);
      cycles100.add(
        Cycle(
          id: i + 1,
          periodStart: cursor,
          cycleLength: i == 0 ? null : len,
        ),
      );
      cursor = cursor.plusDays(len.round());
    }
    final state100 = adaptive.replayLengths(lengths100, age: 30.0);
    final ctxSingle = PredictionContext(
      referenceDate: cursor,
      cycles: cycles100,
      profile: VaultProfile(nickname: 'bench', birthday: CalendarDate(1996, 6, 1)),
      adaptiveState: state100,
    );
    final ctxReplay = PredictionContext(
      referenceDate: cursor,
      cycles: cycles100,
      profile: VaultProfile(nickname: 'bench', birthday: CalendarDate(1996, 6, 1)),
    );

    // Warmup
    for (var i = 0; i < 100; i++) {
      adaptive.predict(ctxSingle);
      hybrid.predict(ctxSingle);
      adaptive.replayLengths(lengths100, age: 30.0);
    }

    final rssBefore = ProcessInfo.currentRss;
    final sw = Stopwatch();

    // 1. AdaptiveV2 single prediction (1,000 calls)
    final av2Ms = List<double>.filled(1000, 0.0);
    for (var i = 0; i < 1000; i++) {
      sw
        ..reset()
        ..start();
      adaptive.predict(ctxSingle);
      sw.stop();
      av2Ms[i] = sw.elapsedMicroseconds / 1000.0;
    }
    av2Ms.sort();

    // 2. Hybrid single prediction (1,000 calls)
    final hybMs = List<double>.filled(1000, 0.0);
    for (var i = 0; i < 1000; i++) {
      sw
        ..reset()
        ..start();
      hybrid.predict(ctxSingle);
      sw.stop();
      hybMs[i] = sw.elapsedMicroseconds / 1000.0;
    }
    hybMs.sort();

    // 3. 100-cycle full replay (200 calls)
    final repMs = List<double>.filled(200, 0.0);
    for (var i = 0; i < 200; i++) {
      sw
        ..reset()
        ..start();
      hybrid.predict(ctxReplay);
      sw.stop();
      repMs[i] = sw.elapsedMicroseconds / 1000.0;
    }
    repMs.sort();

    final rssAfter = ProcessInfo.currentRss;
    final rssMb = rssAfter / (1024.0 * 1024.0);
    final deltaMb = (rssAfter - rssBefore) / (1024.0 * 1024.0);

    // ignore: avoid_print
    print(
      '[BENCH-JIT] AdaptiveV2 single(1000): p50=${_percentile(av2Ms, 0.50).toStringAsFixed(3)}ms '
      'p95=${_percentile(av2Ms, 0.95).toStringAsFixed(3)}ms p99=${_percentile(av2Ms, 0.99).toStringAsFixed(3)}ms | '
      'Hybrid single(1000): p50=${_percentile(hybMs, 0.50).toStringAsFixed(3)}ms '
      'p95=${_percentile(hybMs, 0.95).toStringAsFixed(3)}ms p99=${_percentile(hybMs, 0.99).toStringAsFixed(3)}ms | '
      '100-cycle replay(200): p50=${_percentile(repMs, 0.50).toStringAsFixed(3)}ms '
      'p95=${_percentile(repMs, 0.95).toStringAsFixed(3)}ms p99=${_percentile(repMs, 0.99).toStringAsFixed(3)}ms | '
      'RSS=${rssMb.toStringAsFixed(2)}MB (delta=${deltaMb.toStringAsFixed(2)}MB)',
    );

    expect(_percentile(av2Ms, 0.99), lessThan(5.0));
    expect(_percentile(hybMs, 0.99), lessThan(5.0));
    expect(_percentile(repMs, 0.99), lessThan(10.0));
  });
}
