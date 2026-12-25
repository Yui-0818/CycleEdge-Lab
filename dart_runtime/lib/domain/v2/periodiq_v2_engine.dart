// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import '../../core/calendar_date.dart';
import '../../core/py_math.dart';
import '../../core/sha256_pure.dart';
import '../adaptive_v2/adaptive_v2_engine.dart';
import '../adaptive_v2/log_nig_welford.dart';
import '../contracts.dart';
import '../hybrid/cqr_mondrian.dart';
import '../hybrid/hybrid_edge_ai_engine.dart';
import '../hybrid/piqb_v1_reader.dart';
import '../hybrid/stat_v1_emergency.dart';
import 'contracts_v2.dart';
import 'multimodal_fusion.dart';

/// Configuration for the PeriodIQ v2.0.0 / App v4.1.0 Dual-Regime Multi-Modal Engine.
final class V2DualRegimeConfig {
  final String gateMode; // 'hard_n6' | 'smooth_n4_6'
  final String alphaMode; // 'asymmetric' | 'symmetric'
  final bool signalAwareOnly;
  final double oodSigmaMult;
  final double oodAbsCapDays;
  final double clipSigmaMult;
  final double lambdaVar;
  final double sigmaFloorAbs;
  final double sigmaFloorRatio;
  final bool enforcePhysiologicalLevel2;

  const V2DualRegimeConfig({
    this.gateMode = 'hard_n6',
    this.alphaMode = 'asymmetric',
    this.signalAwareOnly = true,
    this.oodSigmaMult = 4.0,
    this.oodAbsCapDays = 25.0,
    this.clipSigmaMult = 1.5,
    this.lambdaVar = 0.20,
    this.sigmaFloorAbs = 1.2,
    this.sigmaFloorRatio = 0.55,
    this.enforcePhysiologicalLevel2 = true,
  });

  FusionConfig toFusionConfig() => FusionConfig(
        nLow: 0.0,
        nHigh: 1.0,
        oodSigmaMult: oodSigmaMult,
        oodAbsCapDays: oodAbsCapDays,
        clipSigmaMult: clipSigmaMult,
        lambdaVar: lambdaVar,
        sigmaFloorAbs: sigmaFloorAbs,
        sigmaFloorRatio: sigmaFloorRatio,
        alphaMode: alphaMode,
        residualMode: 'relative_to_q50',
        enforcePhysiologicalLevel2: enforcePhysiologicalLevel2,
      );
}

/// Parses a `calibrator_v2.json` payload into a pure-Dart [CalibrationCqr].
CalibrationCqr parseCalibratorV2Json(String rawJson) {
  final d = jsonDecode(rawJson) as Map<String, Object?>;
  final bList = (d['buckets'] as List<Object?>).map((Object? item) {
    final m = item as Map<String, Object?>;
    return CalibrationBucket(
      center: (m['center'] as num).toDouble(),
      cScale: (m['c_scale'] as num).toDouble(),
      qLo: (m['q_lo'] as num).toDouble(),
      qHi: (m['q_hi'] as num).toDouble(),
    );
  }).toList(growable: false);
  final g = d['globals'] as Map<String, Object?>;
  final cs = d['coldstart_cqr'] as Map<String, Object?>?;
  return CalibrationCqr(
    buckets: bList,
    lambdaVar: (g['lambda_var'] as num).toDouble(),
    sigmaFloorRatio: (g['sigma_floor_ratio'] as num).toDouble(),
    clampSigmaMult: (g['clamp_sigma_mult'] as num).toDouble(),
    nLow: (g['n_low'] as num).toDouble(),
    nHigh: (g['n_high'] as num).toDouble(),
    zAlpha: (g['z_alpha'] as num).toDouble(),
    gatingMode: (g['gating_mode'] as num).toDouble(),
    reserved: (g['reserved'] as num).toDouble(),
    hasColdstartCqr: (cs?['enabled'] as bool?) ?? false,
    qLoCold: (cs?['q_lo_cold'] as num?)?.toDouble() ?? 0.0,
    qHiCold: (cs?['q_hi_cold'] as num?)?.toDouble() ?? 0.0,
  );
}

/// Single ergonomic facade for **PeriodIQ ML v2.0.0 / App v4.1.0**.
///
/// Zero-boilerplate ergonomics:
/// ```dart
/// final engine = PeriodiqV2Engine(); // default production v2_layer12_cqr mode
/// final result = engine.predict(
///   MultiModalPredictionContext(referenceDate: today, cycles: cycles),
/// );
/// ```
/// - When all optional signals are omitted/null, matches `AdaptiveV2Engine`
///   bit-for-bit on raw point/quantile predictions.
/// - Pass `calibrator` to enable `v2_layer12_cqr` (default production champion).
/// - Use `PeriodiqV2Engine.withMatureMlAssets(...)` to enable optional
///   `catboost_mq_v2_sa` (`F=14` `PIQB v1`, 5-gate Fail-Closed verified,
///   `signalAwareOnly: true`, automatic 4-state fallback to `stat_v1_emergency`).
final class PeriodiqV2Engine {
  static const String staticEngineId = 'periodiq_v2_dual_regime';
  static const String defaultChampionModelId = 'v2_layer12_cqr';
  static const String matureMlModelId = 'hybrid_mq_v2_signal_aware';

  static final Set<String> registeredFeatureKeysV2 = Set<String>.unmodifiable(
    kFeatureKeysV2,
  );

  final MultiModalFusion fusion;
  final CalibrationCqr? calibrator;
  final FrozenResidualBundle? bundle;
  final String? bundleLoadError;
  final V2DualRegimeConfig config;
  late final FusionConfig _fusionCfg = config.toFusionConfig();
  final Float64List _rawQScratch = Float64List(3);

  PeriodiqV2Engine({
    this.fusion = const MultiModalFusion(),
    this.calibrator,
    this.bundle,
    this.bundleLoadError,
    this.config = const V2DualRegimeConfig(),
  });

  /// Constructs a `v2_layer12_cqr` engine from `calibrator_v2.json`.
  factory PeriodiqV2Engine.fromCalibratorJson(
    String calibratorJson, {
    V2DualRegimeConfig config = const V2DualRegimeConfig(),
  }) =>
      PeriodiqV2Engine(
        calibrator: parseCalibratorV2Json(calibratorJson),
        config: config,
      );

  /// Executes all 5 Fail-Closed verification gates allowing bundle schema major
  /// `1` or `2` (without modifying frozen v1.0.0 `PiqbV1Reader.verifyAndLoad`).
  static FrozenResidualBundle verifyAndLoadV2({
    required String manifestJson,
    required Uint8List weightsBytes,
    Set<String>? registeredFeatureKeys,
    int maxBundleBytes = kDefaultMaxBundleBytes,
  }) {
    // Gate 1: Size gate
    final nBytes = weightsBytes.length;
    if (nBytes < kPiqbHeaderSize || nBytes > maxBundleBytes) {
      throw PiqbVerificationException(
        'size_out_of_bounds',
        'weights size $nBytes B outside [$kPiqbHeaderSize, $maxBundleBytes]',
      );
    }

    final manifest = BundleManifest.fromJsonString(manifestJson);
    final expectedSize =
        (manifest.artifacts['weights_size_bytes'] as num?)?.toInt();
    if (expectedSize != null && expectedSize != nBytes) {
      throw PiqbVerificationException(
        'size_mismatch',
        'manifest weights_size_bytes=$expectedSize != actual=$nBytes',
      );
    }

    // Gate 2: SemVer (major 1 or 2) & required feature contract gate
    final parts = manifest.bundleSchemaVersion.trim().split('.');
    final major = parts.length == 3 ? int.tryParse(parts[0]) : null;
    if (major == null || (major != 1 && major != 2)) {
      throw PiqbVerificationException(
        'unsupported_schema_major',
        'bundle_schema_version="${manifest.bundleSchemaVersion}" not in supported majors {1, 2}',
      );
    }
    final reg = registeredFeatureKeys ?? registeredFeatureKeysV2;
    for (final entry in manifest.featureSchema) {
      if (entry.required && !reg.contains(entry.key)) {
        throw PiqbVerificationException(
          'missing_required_feature',
          'Required feature "${entry.key}" (slot ${entry.slot}) not registered',
        );
      }
    }

    // Gate 3: Pure-Dart FIPS 180-4 SHA-256 constant-time gate
    final expectedSha = (manifest.artifacts['weights_sha256'] as String?) ?? '';
    final actualSha = Sha256Pure.digestHex(weightsBytes);
    if (expectedSha.trim().length != 64 ||
        !Sha256Pure.constantTimeHexEquals(actualSha, expectedSha)) {
      throw const PiqbVerificationException(
        'sha256_mismatch',
        'weights_v2.piqb SHA-256 verification failed',
      );
    }

    // Gate 4: Structural & numerical PIQB gate + manifest cross-check
    final bundle = PiqbV1Reader.parseBytes(
      weightsBytes,
      precomputedSha256: actualSha,
      manifest: manifest,
    );
    if (manifest.featureSchema.length < bundle.numFeatures) {
      throw PiqbVerificationException(
        'feature_count_mismatch',
        'manifest has ${manifest.featureSchema.length} features < PIQB ${bundle.numFeatures}',
      );
    }
    for (var i = bundle.numFeatures; i < manifest.featureSchema.length; i++) {
      if (manifest.featureSchema[i].required) {
        throw PiqbVerificationException(
          'feature_count_mismatch',
          'Extra feature "${manifest.featureSchema[i].key}" beyond PIQB F=${bundle.numFeatures} is required',
        );
      }
    }
    final ts = manifest.treeSpec;
    final expT = (ts['num_trees'] as num?)?.toInt();
    final expD = (ts['depth'] as num?)?.toInt();
    final expQ = ts['quantiles'] as List<Object?>?;
    if ((expT != null && expT != bundle.numTrees) ||
        (expD != null && expD != bundle.depth) ||
        (expQ != null && expQ.length != bundle.numHeads)) {
      throw const PiqbVerificationException(
        'tree_spec_mismatch',
        'manifest tree_spec != PIQB header',
      );
    }

    // Gate 5: Canary self-test (<= tolerance)
    final canary = manifest.canarySelfTest;
    if (canary.inputF32.length != bundle.numFeatures ||
        canary.expectedRawQ.length != bundle.numHeads) {
      throw const PiqbVerificationException(
        'canary_shape_mismatch',
        'canary input/output shape mismatch',
      );
    }
    final canaryIn = Float32List.fromList(canary.inputF32);
    final actualQ = Float64List(bundle.numHeads);
    bundle.evalRaw(canaryIn, actualQ);
    var maxErr = 0.0;
    for (var k = 0; k < bundle.numHeads; k++) {
      final err = (actualQ[k] - canary.expectedRawQ[k]).abs();
      if (!err.isFinite) {
        throw const PiqbVerificationException(
          'canary_failed',
          'Non-finite canary output',
        );
      }
      if (err > maxErr) maxErr = err;
    }
    if (maxErr > canary.tolerance) {
      throw PiqbVerificationException(
        'canary_failed',
        'canary max_abs_err=$maxErr > tolerance=${canary.tolerance}',
      );
    }
    return bundle;
  }

  /// Constructs an optional Dual-Regime engine loading `F=14` `PIQB v1` assets
  /// through all 5 Fail-Closed verification gates (never throws).
  factory PeriodiqV2Engine.withMatureMlAssets({
    required String manifestJson,
    required Uint8List weightsBytes,
    CalibrationCqr? fallbackCalibrator,
    V2DualRegimeConfig config = const V2DualRegimeConfig(
      signalAwareOnly: true,
    ),
    Set<String>? registeredFeatureKeys,
    int maxBundleBytes = kDefaultMaxBundleBytes,
  }) {
    try {
      final verified = verifyAndLoadV2(
        manifestJson: manifestJson,
        weightsBytes: weightsBytes,
        registeredFeatureKeys: registeredFeatureKeys ?? registeredFeatureKeysV2,
        maxBundleBytes: maxBundleBytes,
      );
      return PeriodiqV2Engine(
        calibrator: fallbackCalibrator ?? verified.calibration,
        bundle: verified,
        config: config,
      );
    } on PiqbVerificationException catch (e) {
      return PeriodiqV2Engine(
        calibrator: fallbackCalibrator,
        bundleLoadError: e.reasonCode,
        config: config,
      );
    } on Object catch (e) {
      return PeriodiqV2Engine(
        calibrator: fallbackCalibrator,
        bundleLoadError: 'unexpected_load_error:$e',
        config: config,
      );
    }
  }

  /// Exact v2.0 Stage 1 construction matching Python `v2_mature_hybrid._make_v2_stage1`.
  static Stage1BaseOutput makeV2Stage1({
    required double qLoL12,
    required double q50L12,
    required double qHiL12,
    required double sigmaL12,
    required int nValid,
    required double nEff,
    required double sdRawEb,
    required int activeModalityMask,
    V2DualRegimeConfig config = const V2DualRegimeConfig(),
    CalendarDate? periodStartDate,
    CalendarDate? referenceDate,
  }) {
    final baseValid = qLoL12.isFinite &&
        q50L12.isFinite &&
        qHiL12.isFinite &&
        sigmaL12.isFinite &&
        sigmaL12 > 0.0 &&
        nEff.isFinite &&
        nEff >= 0.0;
    double g;
    if (!baseValid) {
      g = 0.0;
    } else if (config.signalAwareOnly && activeModalityMask == 0) {
      g = 0.0;
    } else {
      g = computeDualRegimeGate(nValid, nEff, mode: config.gateMode);
    }
    return Stage1BaseOutput(
      qLoStat: qLoL12,
      q50Stat: q50L12,
      qHiStat: qHiL12,
      sigmaPost: sigmaL12,
      nEff: nEff,
      gGate: g,
      sdRawEb: sdRawEb,
      isColdstart: g <= 0.0,
      baseValid: baseValid,
      periodStartDate: periodStartDate,
      referenceDate: referenceDate,
    );
  }

  /// Runs the Dual-Regime Layer 1+2 -> optional Layer 3 `F=14` locked 6-step pipeline.
  ///
  /// Matches Python `V2DualRegimePredictor.predict_single` bit-for-bit.
  Stage6FinalPrediction predictFromStageInputs({
    required double qLoL12,
    required double q50L12,
    required double qHiL12,
    required double sigmaL12,
    required int nValid,
    required double nEff,
    required double sdRawEb,
    required Float32List featuresV2,
    int? activeModalityMask,
    CalendarDate? periodStartDate,
    CalendarDate? referenceDate,
    (double, double, double) Function()? statV1Fallback,
  }) {
    if (featuresV2.length != kFeatureKeysV2.length) {
      throw ArgumentError(
        'Expected ${kFeatureKeysV2.length} features, got ${featuresV2.length}',
      );
    }
    final mask = activeModalityMask ??
        (featuresV2[13].isFinite ? featuresV2[13].toInt() : 0);

    var s1 = makeV2Stage1(
      qLoL12: qLoL12,
      q50L12: q50L12,
      qHiL12: qHiL12,
      sigmaL12: sigmaL12,
      nValid: nValid,
      nEff: nEff,
      sdRawEb: sdRawEb,
      activeModalityMask: mask,
      config: config,
      periodStartDate: periodStartDate,
      referenceDate: referenceDate,
    );

    List<double>? rawQ;
    String? err;
    final b = bundle;
    if (s1.isColdstart || b == null) {
      // Match Python V2DualRegimePredictor when model is None:
      // force g=0.0, isColdstart=true so Layer 1+2 + optional coldstart CQR-r runs.
      if (b == null && !s1.isColdstart) {
        s1 = Stage1BaseOutput(
          qLoStat: s1.qLoStat,
          q50Stat: s1.q50Stat,
          qHiStat: s1.qHiStat,
          sigmaPost: s1.sigmaPost,
          nEff: s1.nEff,
          gGate: 0.0,
          sdRawEb: s1.sdRawEb,
          isColdstart: true,
          baseValid: s1.baseValid,
          periodStartDate: s1.periodStartDate,
          referenceDate: s1.referenceDate,
        );
      }
      if (b == null && bundleLoadError != null && !s1.isColdstart) {
        err = bundleLoadError;
      }
    } else if (bundleLoadError != null) {
      err = bundleLoadError;
    } else {
      b.evalRaw(featuresV2, _rawQScratch);
      rawQ = _rawQScratch;
    }

    final effCalibrator = calibrator ?? b?.calibration;
    final s2 = HybridEdgeAiEngine.stage2ForwardAndOod(
      s1,
      rawQ,
      config: _fusionCfg,
      bundleError: err,
    );
    final s3 = HybridEdgeAiEngine.stage3PreCqrClip(s2, config: _fusionCfg);
    final s4 = HybridEdgeAiEngine.stage4SortPreCqr(s3);
    final s5 = HybridEdgeAiEngine.stage5ApplyCqrAndSort(
      s4,
      effCalibrator,
      config: _fusionCfg,
    );
    return HybridEdgeAiEngine.stage6FuseAndFinalize(
      s5,
      config: _fusionCfg,
      statV1Fallback: statV1Fallback,
    );
  }

  /// Ergonomic single-call prediction from a [MultiModalPredictionContext].
  PredictionResult? predict(MultiModalPredictionContext context) {
    final safe = context.asOfReferenceDate();
    if (safe.cycles.isEmpty) return null;

    final sorted = List<CycleV2>.of(safe.cycles)
      ..sort((CycleV2 a, CycleV2 b) {
        final cmp = a.periodStart.compareTo(b.periodStart);
        if (cmp != 0) return cmp;
        return (a.id ?? 0).compareTo(b.id ?? 0);
      });

    final age = safe.profile?.ageYearsAsOf(safe.referenceDate);
    var state = safe.adaptiveState ??
        buildInitialStateWithS1(age: age, onboarding: safe.onboardingPrior);
    final pastLegal = <double>[];
    final pastDisruptors = <int>[];

    if (safe.adaptiveState == null) {
      for (final c in sorted) {
        final len = c.cycleLength;
        if (len != null &&
            len >= LogNigWelford.minCycleDays &&
            len <= LogNigWelford.maxCycleDays) {
          state = fusion.ingestCycle(
            state,
            len,
            isAnomalous: c.isAnomalous,
            disruptorFlags: c.disruptorFlags,
            cycleStartIso: c.periodStart.toIso(),
          ).state;
          if (!c.isAnomalous && c.disruptorFlags == 0) {
            pastLegal.add(len);
          }
          pastDisruptors.add(c.disruptorFlags);
        }
      }
    } else {
      for (final c in sorted) {
        final len = c.cycleLength;
        if (len != null &&
            len >= LogNigWelford.minCycleDays &&
            len <= LogNigWelford.maxCycleDays) {
          if (!c.isAnomalous && c.disruptorFlags == 0) {
            pastLegal.add(len);
          }
          pastDisruptors.add(c.disruptorFlags);
        }
      }
    }

    final latest = sorted.last;
    final currentCd =
        math.max(1, latest.periodStart.daysUntil(safe.referenceDate) + 1);

    final wDelta = computeWeightDelta90dPct(safe.weightLogs, safe.referenceDate);
    final tzJump = computeTzShiftHours(
      safe.timezoneObservations,
      latest.periodStart,
      safe.referenceDate,
    );

    final mucusObs = safe.mucusLogs
        .where((CervicalMucusLog m) => m.recordedDate >= latest.periodStart)
        .map(
          (CervicalMucusLog m) => MucusObservation(
            cycleDay: latest.periodStart.daysUntil(m.recordedDate) + 1,
            grade: m.tier,
          ),
        )
        .toList(growable: false);
    final ppgObs = safe.ppgReadings
        .where((PpgRhrReading p) => p.recordedDate >= latest.periodStart)
        .map(
          (PpgRhrReading p) => PpgRhrObservation(
            cycleDay: latest.periodStart.daysUntil(p.recordedDate) + 1,
            bpm: p.bpm,
            sqi: p.sqi,
          ),
        )
        .toList(growable: false);

    final l12 = fusion.predict(
      state,
      currentCycleDay: currentCd,
      currentDisruptorFlags: latest.disruptorFlags,
      weightDelta90dPct: wDelta.isFinite ? wDelta : null,
      tzShiftHours: tzJump.isFinite ? tzJump : null,
      mucusObservations: mucusObs,
      ppgObservations: ppgObs,
      hasOnboarding: safe.onboardingPrior?.isPresent ?? false,
      regimeGateMode: config.gateMode,
    );

    final featsMap = extractFeaturesV2(
      pastLegal,
      state,
      ageYears: age,
      onboarding: safe.onboardingPrior,
      pastDisruptorFlags: pastDisruptors.isEmpty ? null : pastDisruptors,
      weightDelta90dPct: wDelta.isFinite ? wDelta : null,
      tzShiftHours: tzJump.isFinite ? tzJump : null,
      mucusPeakCd: l12.mucusPeak?.confirmed == true
          ? l12.mucusPeak!.peakCd?.toDouble()
          : null,
      ppgRhrLutealDelta:
          (l12.ppgShift != null && l12.ppgShift!.lutealDeltaBpm.isFinite)
              ? l12.ppgShift!.lutealDeltaBpm
              : null,
    );
    final featVec = FeatureVectorV2.fromMap(featsMap);

    final snap = l12.snapshot;
    final qLoL12 = config.alphaMode == 'asymmetric' ? snap.q12 : snap.q10;
    final qHiL12 = config.alphaMode == 'asymmetric' ? snap.q92 : snap.q90;

    final finalPred = predictFromStageInputs(
      qLoL12: qLoL12,
      q50L12: snap.q50,
      qHiL12: qHiL12,
      sigmaL12: snap.sigmaPost,
      nValid: state.validCount,
      nEff: snap.nEff,
      sdRawEb: featsMap['stat.sd_raw_eb']!,
      featuresV2: featVec.values,
      activeModalityMask: l12.activeModalityMask,
      periodStartDate: latest.periodStart,
      referenceDate: safe.referenceDate,
      statV1Fallback: () => StatV1Emergency.predictTriple(pastLegal),
    );

    final start = latest.periodStart;
    final predDate =
        finalPred.predictedDate ?? start.plusDays(finalPred.predCycleLenInt);
    final lowerDate =
        finalPred.windowLowerDate ?? start.plusDays(finalPred.lowerCycleLenInt);
    final upperDate =
        finalPred.windowUpperDate ?? start.plusDays(finalPred.upperCycleLenInt);
    final conf = (1.0 - finalPred.sigmaMl / 14.0).clamp(0.30, 0.95);

    final isUsingMl = finalPred.degradationLevel == DegradationLevel.level0Hybrid;
    final effectiveModel = isUsingMl
        ? matureMlModelId
        : (finalPred.degradationLevel == DegradationLevel.level2StatV1Emergency
            ? DegradationLevel.level2StatV1Emergency.id
            : (bundleLoadError != null
                ? DegradationLevel.level1AdaptiveFallback.id
                : (calibrator != null
                    ? defaultChampionModelId
                    : AdaptiveV2Engine.staticModelVersion)));

    final audit = <String, Object?>{
      ...finalPred.toAuditMap(bundleSha256: bundle?.weightsSha256),
      'engine_id': staticEngineId,
      'effective_model': effectiveModel,
      'regime': l12.regime,
      'dual_regime_gate': PyMath.roundTo(l12.dualRegimeGate, 6),
      'active_modality_mask': l12.activeModalityMask,
      'suggest_disruptor_prompt': l12.suggestDisruptorPrompt,
      'suppress_skip_prompt': l12.suppressSkipPrompt,
      'fused_anchor_sources': l12.fusedAnchorSources,
      'bundle_load_error': ?bundleLoadError,
    };

    return PredictionResult(
      predictedDate: predDate,
      windowLower: lowerDate,
      windowUpper: upperDate,
      confidence: PyMath.roundTo(conf, 4),
      modelVersion: effectiveModel,
      modelParamsJson: jsonEncode(audit),
      metadata: <String, Object?>{
        'active_modality_mask': l12.activeModalityMask,
        'suggest_disruptor_prompt': l12.suggestDisruptorPrompt,
        'suppress_skip_prompt': l12.suppressSkipPrompt,
        'fused_anchor_sources': l12.fusedAnchorSources,
        'regime': l12.regime,
      },
    );
  }
}
