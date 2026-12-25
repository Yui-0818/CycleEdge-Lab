// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import 'dart:convert';
import 'dart:math' as math;

import '../core/calendar_date.dart';
import '../core/py_math.dart';
import 'adaptive_v2/cusum_hawkins.dart';
import 'adaptive_v2/log_nig_welford.dart';
import 'adaptive_v2/skiptrack_fw.dart';
import '../core/special_math.dart';

/// Open, immutable capability key matching PeriodIQ `FeatureRequirement`.
final class FeatureRequirement {
  final String key;

  const FeatureRequirement._(this.key);

  static const FeatureRequirement cycles = FeatureRequirement._('cycles');
  static const FeatureRequirement dailyRecords =
      FeatureRequirement._('daily_records');
  static const FeatureRequirement profile = FeatureRequirement._('profile');
  static const FeatureRequirement statisticalState =
      FeatureRequirement._('statistical_state');
  static const FeatureRequirement adaptiveState =
      FeatureRequirement._('adaptive_state');

  const FeatureRequirement.signal(String signalKey)
      : key = 'signal:$signalKey';

  const FeatureRequirement.custom(this.key);

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is FeatureRequirement && key == other.key;

  @override
  int get hashCode => key.hashCode;

  @override
  String toString() => 'FeatureRequirement($key)';
}

/// Strongly-typed value carried by a [TimedSignal].
sealed class SignalValue {
  const SignalValue();
}

final class NumericSignal extends SignalValue {
  final double value;
  final String? unit;

  const NumericSignal(this.value, {this.unit});

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is NumericSignal && value == other.value && unit == other.unit;

  @override
  int get hashCode => Object.hash(value, unit);

  @override
  String toString() =>
      unit == null ? 'NumericSignal($value)' : 'NumericSignal($value $unit)';
}

final class CategorySignal extends SignalValue {
  final String label;

  const CategorySignal(this.label);

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is CategorySignal && label == other.label;

  @override
  int get hashCode => label.hashCode;

  @override
  String toString() => 'CategorySignal($label)';
}

final class FlagSignal extends SignalValue {
  final bool value;

  const FlagSignal(this.value);

  @override
  bool operator ==(Object other) =>
      identical(this, other) || other is FlagSignal && value == other.value;

  @override
  int get hashCode => value.hashCode;

  @override
  String toString() => 'FlagSignal($value)';
}

/// Time-anchored feature observation for extensible multimodal signals.
final class TimedSignal {
  final CalendarDate date;
  final SignalValue value;
  final int? timestampUtcMillis;
  final String? source;

  const TimedSignal({
    required this.date,
    required this.value,
    this.timestampUtcMillis,
    this.source,
  });

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is TimedSignal &&
          date == other.date &&
          value == other.value &&
          timestampUtcMillis == other.timestampUtcMillis &&
          source == other.source;

  @override
  int get hashCode => Object.hash(date, value, timestampUtcMillis, source);

  @override
  String toString() =>
      'TimedSignal(date: $date, value: $value, '
      'timestampUtcMillis: $timestampUtcMillis, source: $source)';
}

/// Immutable cycle entity matching PeriodIQ `Cycle`.
final class Cycle {
  final int? id;
  final CalendarDate periodStart;
  final CalendarDate? periodEnd;
  final double? cycleLength;
  final int? periodDays;
  final bool isAnomalous;
  final String? note;
  final String? createdAtUtc;

  Cycle({
    this.id,
    required this.periodStart,
    this.periodEnd,
    this.cycleLength,
    this.periodDays,
    this.isAnomalous = false,
    this.note,
    this.createdAtUtc,
  }) {
    if (periodEnd == null && periodDays != null) {
      throw ArgumentError.value(
        periodDays,
        'periodDays',
        'periodDays must be null when periodEnd is null',
      );
    }
    if (periodEnd != null && periodEnd! < periodStart) {
      throw ArgumentError.value(
        periodEnd,
        'periodEnd',
        'periodEnd ($periodEnd) cannot precede periodStart ($periodStart)',
      );
    }
  }

  Cycle copyWith({
    int? id,
    bool clearId = false,
    CalendarDate? periodStart,
    CalendarDate? periodEnd,
    bool clearPeriodEnd = false,
    double? cycleLength,
    bool clearCycleLength = false,
    int? periodDays,
    bool clearPeriodDays = false,
    bool? isAnomalous,
    String? note,
    bool clearNote = false,
    String? createdAtUtc,
    bool clearCreatedAtUtc = false,
  }) {
    return Cycle(
      id: clearId ? null : (id ?? this.id),
      periodStart: periodStart ?? this.periodStart,
      periodEnd: clearPeriodEnd ? null : (periodEnd ?? this.periodEnd),
      cycleLength: clearCycleLength ? null : (cycleLength ?? this.cycleLength),
      periodDays: clearPeriodDays ? null : (periodDays ?? this.periodDays),
      isAnomalous: isAnomalous ?? this.isAnomalous,
      note: clearNote ? null : (note ?? this.note),
      createdAtUtc:
          clearCreatedAtUtc ? null : (createdAtUtc ?? this.createdAtUtc),
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is Cycle &&
          id == other.id &&
          periodStart == other.periodStart &&
          periodEnd == other.periodEnd &&
          cycleLength == other.cycleLength &&
          periodDays == other.periodDays &&
          isAnomalous == other.isAnomalous &&
          note == other.note &&
          createdAtUtc == other.createdAtUtc;

  @override
  int get hashCode => Object.hash(
        id,
        periodStart,
        periodEnd,
        cycleLength,
        periodDays,
        isAnomalous,
        note,
        createdAtUtc,
      );
}

/// Immutable daily record matching PeriodIQ `DailyRecord`.
final class DailyRecord {
  final CalendarDate recordDate;
  final bool painPresent;
  final int? painLevel;
  final int flowLevel;
  final int moodLevel;
  final List<String> moodTags;
  final String? createdAtUtc;
  final String? updatedAtUtc;

  DailyRecord({
    required this.recordDate,
    required this.painPresent,
    this.painLevel,
    required this.flowLevel,
    required this.moodLevel,
    List<String> moodTags = const <String>[],
    this.createdAtUtc,
    this.updatedAtUtc,
  }) : moodTags = List<String>.unmodifiable(moodTags) {
    if (!painPresent && painLevel != null) {
      throw ArgumentError.value(
        painLevel,
        'painLevel',
        'painLevel must be null when painPresent is false',
      );
    }
    final level = painLevel;
    if (painPresent && (level == null || level < 1 || level > 10)) {
      throw ArgumentError.value(
        painLevel,
        'painLevel',
        'painLevel must be in 1..10 when painPresent is true',
      );
    }
    if (flowLevel < 1 || flowLevel > 10) {
      throw ArgumentError.value(flowLevel, 'flowLevel', 'must be in 1..10');
    }
    if (moodLevel < 1 || moodLevel > 10) {
      throw ArgumentError.value(moodLevel, 'moodLevel', 'must be in 1..10');
    }
  }
}

/// Immutable local vault profile matching PeriodIQ `VaultProfile`.
final class VaultProfile {
  final String nickname;
  final CalendarDate? birthday;
  final double? weightKg;
  final String? createdAtUtc;

  const VaultProfile({
    required this.nickname,
    this.birthday,
    this.weightKg,
    this.createdAtUtc,
  });

  /// Point-in-time age in years strictly from `referenceDate - birthday`.
  double? ageYearsAsOf(CalendarDate referenceDate) {
    final b = birthday;
    if (b == null) return null;
    final days = b.daysUntil(referenceDate);
    if (days < 0) return null;
    return days / 365.2425;
  }
}

/// Frozen v1 `StatisticalModelState` (7 fields, unchanged for Level 2 fallback).
final class StatisticalModelState {
  final double? prevEma;
  final double? meanCycle;
  final double? stdCycle;
  final int? nRecords;
  final double? priorMean;
  final double? priorStd;
  final double? priorWeight;

  const StatisticalModelState({
    this.prevEma,
    this.meanCycle,
    this.stdCycle,
    this.nRecords,
    this.priorMean,
    this.priorStd,
    this.priorWeight,
  });
}

/// Minimal persisted state for `statistical_adaptive_v2` (Conflict #2).
///
/// Named `AdaptiveModelState` (`schemaVersion = 2`) to never collide with
/// PeriodIQ's frozen v1 `StatisticalModelState`.
/// Holds 28 scalar fields + ring buffer capped at 12 log cycle lengths (< 1 KB JSON).
final class AdaptiveModelState {
  static const int recentBufferMax = 12;
  static const double lutealMuInit = 12.4;
  static const double lutealKappaInit = 0.50;
  static const double lutealAlphaInit = 2.5;
  static const double lutealBetaInit = 8.64; // 1.5 * 2.4^2
  static const double lutealDecay = 0.90;
  static const double lutealMinDays = 6.0;
  static const double lutealMaxDays = 20.0;

  // Metadata & sync (3)
  final int schemaVersion;
  final int? ageBucketUsed;
  final String? lastProcessedStartIso;
  // Log-NIG prior anchors (4)
  final double mu0;
  final double kappa0;
  final double alpha0;
  final double beta0;
  // Discounted robust Welford sufficient stats (5)
  final double w1;
  final double w2;
  final double xBar;
  final double m2;
  final int validCount;
  // SkipTrack Beta adherence posterior (2)
  final double skipAlpha;
  final double skipBeta;
  // Hawkins self-starting CUSUM state (9)
  final int cpN;
  final double cpXbar;
  final double cpM2;
  final double cpSPos;
  final double cpSNeg;
  final double cpSVar;
  final int cpCooldown;
  final int cpResetCount;
  final int cpState;
  // Hot-pluggable luteal-phase NIG sub-state (5)
  final double lutealMu;
  final double lutealKappa;
  final double lutealAlpha;
  final double lutealBeta;
  final int lutealAnchoredCount;
  // Ring buffer (<= 12)
  final List<double> recentLogCycles;

  AdaptiveModelState({
    this.schemaVersion = 2,
    this.ageBucketUsed,
    this.lastProcessedStartIso,
    this.mu0 = 3.367295829986474,
    this.kappa0 = 0.5036420395421436,
    this.alpha0 = 2.5,
    this.beta0 = 0.01815,
    this.w1 = 0.0,
    this.w2 = 0.0,
    this.xBar = 3.367295829986474,
    this.m2 = 0.0,
    this.validCount = 0,
    this.skipAlpha = SkipTrackFw.skipAlphaInit,
    this.skipBeta = SkipTrackFw.skipBetaInit,
    this.cpN = 0,
    this.cpXbar = 3.367295829986474,
    this.cpM2 = 0.0,
    this.cpSPos = 0.0,
    this.cpSNeg = 0.0,
    this.cpSVar = 0.0,
    this.cpCooldown = 0,
    this.cpResetCount = 0,
    this.cpState = 0,
    this.lutealMu = lutealMuInit,
    this.lutealKappa = lutealKappaInit,
    this.lutealAlpha = lutealAlphaInit,
    this.lutealBeta = lutealBetaInit,
    this.lutealAnchoredCount = 0,
    List<double> recentLogCycles = const <double>[],
  }) : recentLogCycles = List<double>.unmodifiable(recentLogCycles) {
    if (schemaVersion != 2) {
      throw ArgumentError.value(
        schemaVersion,
        'schemaVersion',
        'AdaptiveModelState requires schemaVersion == 2',
      );
    }
    if (this.recentLogCycles.length > recentBufferMax) {
      throw ArgumentError.value(
        this.recentLogCycles.length,
        'recentLogCycles.length',
        'Exceeds max buffer length $recentBufferMax',
      );
    }
  }

  factory AdaptiveModelState.initial({
    double? age,
    bool interpolatePrior = true,
  }) {
    final prior = LogNigWelford.lookupAgePrior(
      age,
      interpolate: interpolatePrior,
    );
    final ageBucket = (age == null || !age.isFinite) ? null : age.floor();
    return AdaptiveModelState(
      schemaVersion: 2,
      ageBucketUsed: ageBucket,
      mu0: prior.mu0,
      kappa0: prior.kappa0,
      alpha0: prior.alpha0,
      beta0: prior.beta0,
      xBar: prior.mu0,
      cpXbar: prior.mu0,
    );
  }

  LogNigPosterior get posterior => LogNigWelford.computePosterior(
        mu0: mu0,
        kappa0: kappa0,
        alpha0: alpha0,
        beta0: beta0,
        w1: w1,
        w2: w2,
        xBar: xBar,
        m2: m2,
      );

  double get muN => posterior.muN;
  double get kappaN => posterior.kappaN;
  double get alphaN => posterior.alphaN;
  double get betaN => posterior.betaN;
  double get sScale => posterior.sScale;
  double get predictiveLogSd => posterior.sPred;
  double get sigmaPost => posterior.sigmaPost;
  double get nKish => posterior.nKish;
  double get nEff => posterior.nKish;
  double get mlHermiteGate =>
      SpecialMath.hermiteSmoothstep(nKish, low: 2.0, high: 7.0);

  double get lutealExpectedSd =>
      math.sqrt(lutealBeta / math.max(lutealAlpha - 1.0, 0.5));

  double get lutealPredictiveSd {
    final k = math.max(lutealKappa, 1e-12);
    final aDenom = math.max(lutealAlpha - 1.0, 0.5);
    return math.sqrt(lutealBeta * (k + 1.0) / (aDenom * k));
  }

  List<double> skipPriorProbs({bool activeMidCycleLog = false}) =>
      SkipTrackFw.skipPriorProbs(
        skipAlpha,
        skipBeta,
        activeMidCycleLog: activeMidCycleLog,
      );

  ChangepointState get changepointStateEnum =>
      ChangepointState.fromCode(cpState);

  AdaptiveModelState copyWith({
    String? lastProcessedStartIso,
    bool keepLastProcessedStartIso = true,
    double? w1,
    double? w2,
    double? xBar,
    double? m2,
    int? validCount,
    double? skipAlpha,
    double? skipBeta,
    int? cpN,
    double? cpXbar,
    double? cpM2,
    double? cpSPos,
    double? cpSNeg,
    double? cpSVar,
    int? cpCooldown,
    int? cpResetCount,
    int? cpState,
    double? lutealMu,
    double? lutealKappa,
    double? lutealAlpha,
    double? lutealBeta,
    int? lutealAnchoredCount,
    List<double>? recentLogCycles,
  }) =>
      AdaptiveModelState(
        schemaVersion: schemaVersion,
        ageBucketUsed: ageBucketUsed,
        lastProcessedStartIso: lastProcessedStartIso ??
            (keepLastProcessedStartIso ? this.lastProcessedStartIso : null),
        mu0: mu0,
        kappa0: kappa0,
        alpha0: alpha0,
        beta0: beta0,
        w1: w1 ?? this.w1,
        w2: w2 ?? this.w2,
        xBar: xBar ?? this.xBar,
        m2: m2 ?? this.m2,
        validCount: validCount ?? this.validCount,
        skipAlpha: skipAlpha ?? this.skipAlpha,
        skipBeta: skipBeta ?? this.skipBeta,
        cpN: cpN ?? this.cpN,
        cpXbar: cpXbar ?? this.cpXbar,
        cpM2: cpM2 ?? this.cpM2,
        cpSPos: cpSPos ?? this.cpSPos,
        cpSNeg: cpSNeg ?? this.cpSNeg,
        cpSVar: cpSVar ?? this.cpSVar,
        cpCooldown: cpCooldown ?? this.cpCooldown,
        cpResetCount: cpResetCount ?? this.cpResetCount,
        cpState: cpState ?? this.cpState,
        lutealMu: lutealMu ?? this.lutealMu,
        lutealKappa: lutealKappa ?? this.lutealKappa,
        lutealAlpha: lutealAlpha ?? this.lutealAlpha,
        lutealBeta: lutealBeta ?? this.lutealBeta,
        lutealAnchoredCount: lutealAnchoredCount ?? this.lutealAnchoredCount,
        recentLogCycles: recentLogCycles ?? this.recentLogCycles,
      );

  Map<String, Object?> toJsonMap() => <String, Object?>{
        'v': schemaVersion,
        'ab': ageBucketUsed,
        'lp': lastProcessedStartIso,
        'mu0': mu0,
        'k0': kappa0,
        'a0': alpha0,
        'b0': beta0,
        'w1': w1,
        'w2': w2,
        'xb': xBar,
        'm2': m2,
        'vc': validCount,
        'sa': skipAlpha,
        'sb': skipBeta,
        'cn': cpN,
        'cx': cpXbar,
        'cm': cpM2,
        'cp': cpSPos,
        'cg': cpSNeg,
        'cv': cpSVar,
        'cc': cpCooldown,
        'cr': cpResetCount,
        'cs': cpState,
        'lm': lutealMu,
        'lk': lutealKappa,
        'la': lutealAlpha,
        'lb': lutealBeta,
        'lc': lutealAnchoredCount,
        'rl': List<double>.of(recentLogCycles),
      };

  /// Deterministic compact JSON guaranteed `< 1 KB` even at full 12-cycle buffer.
  String toJson() => jsonEncode(toJsonMap());

  factory AdaptiveModelState.fromJson(String payload) {
    final d = jsonDecode(payload) as Map<String, Object?>;
    final rlRaw = d['rl'] as List<Object?>;
    return AdaptiveModelState(
      schemaVersion: (d['v'] as num).toInt(),
      ageBucketUsed: (d['ab'] as num?)?.toInt(),
      lastProcessedStartIso: d['lp'] as String?,
      mu0: (d['mu0'] as num).toDouble(),
      kappa0: (d['k0'] as num).toDouble(),
      alpha0: (d['a0'] as num).toDouble(),
      beta0: (d['b0'] as num).toDouble(),
      w1: (d['w1'] as num).toDouble(),
      w2: (d['w2'] as num).toDouble(),
      xBar: (d['xb'] as num).toDouble(),
      m2: (d['m2'] as num).toDouble(),
      validCount: (d['vc'] as num).toInt(),
      skipAlpha: (d['sa'] as num).toDouble(),
      skipBeta: (d['sb'] as num).toDouble(),
      cpN: (d['cn'] as num).toInt(),
      cpXbar: (d['cx'] as num).toDouble(),
      cpM2: (d['cm'] as num).toDouble(),
      cpSPos: (d['cp'] as num).toDouble(),
      cpSNeg: (d['cg'] as num).toDouble(),
      cpSVar: (d['cv'] as num).toDouble(),
      cpCooldown: (d['cc'] as num).toInt(),
      cpResetCount: (d['cr'] as num).toInt(),
      cpState: (d['cs'] as num).toInt(),
      lutealMu: (d['lm'] as num).toDouble(),
      lutealKappa: (d['lk'] as num).toDouble(),
      lutealAlpha: (d['la'] as num).toDouble(),
      lutealBeta: (d['lb'] as num).toDouble(),
      lutealAnchoredCount: (d['lc'] as num).toInt(),
      recentLogCycles:
          rlRaw.map((Object? v) => (v as num).toDouble()).toList(growable: false),
    );
  }
}

/// Point-in-time prediction input snapshot matching PeriodIQ `PredictionContext`.
final class PredictionContext {
  final CalendarDate referenceDate;
  final List<Cycle>? cycles;
  final List<DailyRecord>? dailyRecords;
  final VaultProfile? profile;
  final StatisticalModelState? statisticalState;
  final AdaptiveModelState? adaptiveState;
  final Map<String, List<TimedSignal>>? extraSignals;

  const PredictionContext({
    required this.referenceDate,
    this.cycles,
    this.dailyRecords,
    this.profile,
    this.statisticalState,
    this.adaptiveState,
    this.extraSignals,
  });

  bool get hasFutureLeakage {
    final cycleList = cycles;
    if (cycleList != null) {
      for (final cycle in cycleList) {
        if (cycle.periodStart > referenceDate) return true;
        if (cycle.periodEnd != null && cycle.periodEnd! > referenceDate) {
          return true;
        }
        if (_cycleLengthCrossesReferenceDate(cycle)) return true;
      }
    }
    final recordList = dailyRecords;
    if (recordList != null) {
      for (final record in recordList) {
        if (record.recordDate > referenceDate) return true;
      }
    }
    final signalsMap = extraSignals;
    if (signalsMap != null) {
      for (final list in signalsMap.values) {
        for (final signal in list) {
          if (signal.date > referenceDate) return true;
        }
      }
    }
    return false;
  }

  /// Immutable point-in-time copy containing zero data strictly after [referenceDate].
  PredictionContext asOfReferenceDate() {
    List<Cycle>? safeCycles;
    if (cycles != null) {
      final filtered = <Cycle>[];
      for (final cycle in cycles!) {
        if (cycle.periodStart > referenceDate) continue;
        final clearEnd =
            cycle.periodEnd != null && cycle.periodEnd! > referenceDate;
        final clearLength = _cycleLengthCrossesReferenceDate(cycle);
        if (!clearEnd && !clearLength) {
          filtered.add(cycle);
        } else {
          filtered.add(
            cycle.copyWith(
              clearPeriodEnd: clearEnd,
              clearPeriodDays: clearEnd,
              clearCycleLength: clearLength,
              isAnomalous: clearLength ? false : cycle.isAnomalous,
            ),
          );
        }
      }
      safeCycles = List<Cycle>.unmodifiable(filtered);
    }

    List<DailyRecord>? safeDailyRecords;
    if (dailyRecords != null) {
      safeDailyRecords = List<DailyRecord>.unmodifiable(
        dailyRecords!.where(
          (DailyRecord record) => record.recordDate <= referenceDate,
        ),
      );
    }

    Map<String, List<TimedSignal>>? safeSignals;
    if (extraSignals != null) {
      final filteredMap = <String, List<TimedSignal>>{};
      for (final entry in extraSignals!.entries) {
        final kept = entry.value
            .where((TimedSignal signal) => signal.date <= referenceDate)
            .toList();
        if (kept.isNotEmpty) {
          filteredMap[entry.key] = List<TimedSignal>.unmodifiable(kept);
        }
      }
      safeSignals = Map<String, List<TimedSignal>>.unmodifiable(filteredMap);
    }

    return PredictionContext(
      referenceDate: referenceDate,
      cycles: safeCycles,
      dailyRecords: safeDailyRecords,
      profile: profile,
      statisticalState: statisticalState,
      adaptiveState: adaptiveState,
      extraSignals: safeSignals,
    );
  }

  bool _cycleLengthCrossesReferenceDate(Cycle cycle) {
    final len = cycle.cycleLength;
    if (len == null) return false;
    return cycle.periodStart.plusDays(PyMath.roundHalfEven(len)) >
        referenceDate;
  }
}

/// Strongly-typed value stored in a [PredictionTraceStep].
sealed class TraceStepValue {
  const TraceStepValue();
  Object toJsonValue();
}

final class NumericTraceStepValue extends TraceStepValue {
  final double value;
  const NumericTraceStepValue(this.value);

  @override
  Object toJsonValue() => value;
}

final class TextTraceStepValue extends TraceStepValue {
  final String value;
  const TextTraceStepValue(this.value);

  @override
  Object toJsonValue() => value;
}

final class PredictionTraceStep {
  final int step;
  final String name;
  final TraceStepValue value;
  final String formula;
  final String description;

  const PredictionTraceStep({
    required this.step,
    required this.name,
    required this.value,
    required this.formula,
    required this.description,
  });

  Map<String, Object?> toJsonMap() => <String, Object?>{
        'step': step,
        'name': name,
        'value': value.toJsonValue(),
        'formula': formula,
        'description': description,
      };
}

final class PredictionTraceSummary {
  final double predictedCycleLength;
  final double confidence;
  final double std;
  final double interval;

  const PredictionTraceSummary({
    required this.predictedCycleLength,
    required this.confidence,
    required this.std,
    required this.interval,
  });

  Map<String, Object?> toJsonMap() => <String, Object?>{
        'predicted_cycle_length': predictedCycleLength,
        'confidence': confidence,
        'std': std,
        'interval': interval,
      };
}

final class PredictionTrace {
  final List<PredictionTraceStep> steps;
  final PredictionTraceSummary finalPrediction;
  final String algorithmStage;
  final bool bayesApplied;
  final int n;
  final String modelVersion;

  const PredictionTrace({
    required this.steps,
    required this.finalPrediction,
    required this.algorithmStage,
    required this.bayesApplied,
    required this.n,
    required this.modelVersion,
  });

  Map<String, Object?> toJsonMap() => <String, Object?>{
        'steps': steps
            .map((PredictionTraceStep s) => s.toJsonMap())
            .toList(growable: false),
        'final_prediction': finalPrediction.toJsonMap(),
        'algorithm_stage': algorithmStage,
        'bayes_applied': bayesApplied,
        'n': n,
        'model_version': modelVersion,
      };
}

/// Strategy-agnostic output returned by [CyclePredictionEngine.predict].
final class PredictionResult {
  final CalendarDate predictedDate;
  final CalendarDate windowLower;
  final CalendarDate windowUpper;
  final double confidence;
  final String modelVersion;
  final String modelParamsJson;
  final PredictionTrace? trace;
  final Map<String, Object?> metadata;

  const PredictionResult({
    required this.predictedDate,
    required this.windowLower,
    required this.windowUpper,
    required this.confidence,
    required this.modelVersion,
    required this.modelParamsJson,
    this.trace,
    this.metadata = const <String, Object?>{},
  });
}

/// Strategy contract matching PeriodIQ `CyclePredictionEngine`.
abstract interface class CyclePredictionEngine {
  String get engineId;
  Set<FeatureRequirement> get requiredFeatures;
  PredictionResult? predict(PredictionContext context);
  PredictionTrace? explain(PredictionContext context);
}

/// Canonical 7-dim causal feature contract keys (Blueprint §2.2 & Conflict #1).
const List<String> kFeatureKeysV1 = <String>[
  'stat.lag1_dev',
  'stat.sd_raw_eb',
  'stat.cld_med',
  'stat.n_eff',
  'stat.anom_rate',
  'profile.age_years',
  'profile.age_is_missing',
];

const Map<String, String> kDefaultFeatureFamilies = <String, String>{
  'stat.lag1_dev': 'recent_rhythm',
  'stat.sd_raw_eb': 'variability',
  'stat.cld_med': 'variability',
  'stat.n_eff': 'history_depth',
  'stat.anom_rate': 'variability',
  'profile.age_years': 'age_prior',
  'profile.age_is_missing': 'age_prior',
};

double _clip(double v, double lo, double hi) =>
    v < lo ? lo : (v > hi ? hi : v);

/// Exact 1:1 port of Python `extract_features_v1`.
///
/// Strictly uses only [pastLegalCycles] (`cycles[:t-1]`).
/// `stat.cld_med` is `median(|y_k - y_{k-1}|)` (variability family, Conflict #1).
Map<String, double> extractFeaturesV1(
  List<double> pastLegalCycles,
  AdaptiveModelState state, {
  double? ageYears,
}) {
  final n = pastLegalCycles.length;
  final muStat = math.exp(state.muN);

  // Slot 0: stat.lag1_dev
  final lag1Dev = n >= 1
      ? _clip(pastLegalCycles.last - muStat, -15.0, 20.0)
      : double.nan;

  // Slot 1: stat.sd_raw_eb — mildly Winsorized ([-20, +25] around median) SD with df=1.5 EB shrinkage
  final priorSd = math.exp(state.mu0) *
      math.sqrt(
        math.max(
          0.0,
          SpecialMath.expm1(state.beta0 / math.max(state.alpha0 - 1.0, 0.5)),
        ),
      );
  double sdRawEb;
  if (n >= 2) {
    final med = PyMath.median(pastLegalCycles);
    var sumW = 0.0;
    final wins = List<double>.filled(n, 0.0);
    for (var i = 0; i < n; i++) {
      final w = _clip(pastLegalCycles[i], med - 20.0, med + 25.0);
      wins[i] = w;
      sumW += w;
    }
    final meanW = sumW / n;
    var ss = 0.0;
    for (var i = 0; i < n; i++) {
      final d = wins[i] - meanW;
      ss += d * d;
    }
    const dfPrior = 1.5;
    final dfData = n - 1;
    final varEb = (dfPrior * priorSd * priorSd + ss) / (dfPrior + dfData);
    sdRawEb = _clip(math.sqrt(varEb), 0.5, 25.0);
  } else {
    sdRawEb = double.nan;
  }

  // Slot 2: stat.cld_med — median(|y_k - y_{k-1}|) (Conflict #1)
  double cldMed;
  if (n >= 2) {
    final absDiffs = List<double>.generate(
      n - 1,
      (int i) => (pastLegalCycles[i + 1] - pastLegalCycles[i]).abs(),
      growable: false,
    );
    cldMed = _clip(PyMath.median(absDiffs), 0.0, 30.0);
  } else {
    cldMed = double.nan;
  }

  // Slot 3: stat.n_eff — Kish effective sample size W1^2 / W2
  final nEff = _clip(state.nKish, 0.0, 20.0);

  // Slot 4: stat.anom_rate — strictly causal anomaly fraction |y_k - med_past_k| > 14
  double anomRate;
  if (n >= 3) {
    var anom = 0;
    for (var i = 2; i < n; i++) {
      final pastMed = PyMath.median(pastLegalCycles.sublist(0, i));
      if ((pastLegalCycles[i] - pastMed).abs() > 14.0) {
        anom++;
      }
    }
    anomRate = _clip(anom / n, 0.0, 1.0);
  } else if (n >= 1) {
    anomRate = 0.0;
  } else {
    anomRate = double.nan;
  }

  // Slots 5 & 6: profile.age_years & profile.age_is_missing
  final ageValid = ageYears != null && ageYears.isFinite;
  final ageVal = ageValid ? _clip(ageYears, 12.0, 60.0) : double.nan;
  final ageMissing = ageValid ? 0.0 : 1.0;

  return <String, double>{
    'stat.lag1_dev': lag1Dev,
    'stat.sd_raw_eb': sdRawEb,
    'stat.cld_med': cldMed,
    'stat.n_eff': nEff,
    'stat.anom_rate': anomRate,
    'profile.age_years': ageVal,
    'profile.age_is_missing': ageMissing,
  };
}
