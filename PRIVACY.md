# Privacy, Clean-Room Provenance & Non-Medical Policy

## 1. Non-Medical & Non-Contraceptive Disclaimer

CycleEdge-Lab (Python package `periodiq_ml` and `dart_runtime`) is provided **strictly for personal menstrual cycle tracking, statistical estimation, and on-device ML systems study**. It is **NOT a medical device** and **MUST NOT** be used for contraception, fertility/conception planning, heart-rate diagnostics, or clinical decision-making.

## 2. On-Device Zero-Network & Zero-PII Design

- **Zero Network & Zero Telemetry**: The pure-Dart inference runtime (`dart_runtime/`) has **zero external runtime dependencies**, zero HTTP/network calls, zero analytics, and zero cloud inference.
- **Zero GPS / Location Permissions**: Passive timezone jump detection (`phone.tz_shift_hours`) reads only local `DateTime.now().timeZoneOffset` (integer minutes) with zero location permissions.
- **Zero Camera Frame Retention**: Opt-in rear-camera PPG processing (`ppg_signal_processor.dart`) consumes only scalar red-channel means and discards raw waveforms immediately after computing `(bpm, sqi, accepted)`.
- **Zero-PII Audit Fingerprints**: Runtime `model_params_json` (`audit_schema: 2`) logs only scalar model metadata (`g`, `w_ml`, `cqr_bucket`, `degradation_level`), never personal health histories.

## 3. Clean-Room Data Provenance (Gate G-A1)

- **No Raw Individual Data in Git**: All `data/` directories are strictly gitignored.
- **Allowlist Only**: Pretrained weights and offline evaluations use exclusively literature-parameterized synthetic corpora (`PolyForm-Noncommercial-1.0.0`) and the Utah / Creighton Model dataset (`CC-BY-NC-3.0`, `doi:10.7278/S50d-4gxs-s4hj`).
- **Strict Quarantine**: Non-derivative or credentialed datasets (`Marquette NFP` `CC-BY-NC-ND-4.0`, `PhysioNet mcPHASES` DUA) are strictly excluded from training, validation, calibration, and all published weights.
