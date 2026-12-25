# Security Policy

## 1. Five-Gate Fail-Closed Binary Integrity (`PIQB v1`)

All on-device `weights*.piqb` bundles are validated Fail-Closed before activation:
1. **Size Gate**: Rejects empty or oversized payloads (`64 <= bytes <= 204,800` default soft budget).
2. **SemVer & Feature Contract Gate**: Rejects incompatible major schema versions or missing `required: true` feature extractors.
3. **Pure-Dart FIPS 180-4 SHA-256 Gate**: Constant-time digest verification against `manifest*.json` with zero third-party crypto dependencies.
4. **Structural & Numerical Gate**: Verifies magic bytes (`PIQB`), 8/4/2-byte TypedData alignment, non-overlapping segment bounds, finiteness of all floats, and strict bucket-center monotonicity.
5. **Canary Self-Test Gate**: Executes a fixed `Float32List` canary vector on the local CPU and asserts `max_abs_err <= 1e-12`.

Any gate failure silently degrades to built-in closed-form `statistical_adaptive_v2` (Level 1) or frozen `stat-v1` (Level 2) with zero uncaught exceptions.

## 2. Reporting a Vulnerability

Please report security, integrity, or privacy vulnerabilities privately to `aaaj6719@gmail.com` with reproduction steps. Do not open public issues for unpatched security bugs.
