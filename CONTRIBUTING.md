# Contributing to CycleEdge-Lab

Thank you for your interest in contributing to **CycleEdge-Lab** (https://github.com/Yui-0818/CycleEdge-Lab)! All contributions are governed by the **[PolyForm Noncommercial License 1.0.0](LICENSE)** and our clean-room scientific standards.

## Mandatory Contribution Rules

1. **Dedicated Environment**: Run Python inside an isolated Python 3.11 Conda environment (`periodiq_ml`) and Dart via FVM (`fvm dart`, pinned in `dart_runtime/.fvmrc`).
2. **Clean-Room Data Boundary (Gate G-A1)**: Never commit raw/processed datasets, personal health data, secrets, or local machine paths (`data/` and `artifacts/` are gitignored). Only allowlisted clean-room datasets may enter training/validation/calibration pipelines.
3. **Zero-Leakage & Multi-Seed Rigor**: Every PR touching data, features, or models must pass all leakage CI guards (`test_leakage_guards.py`, `test_multimodal_leakage_guards.py`), guardrail order tests (`test_guardrail_order.py`), and cross-language Dart parity tests (`fvm dart test`). Report multi-seed means, standard deviations, and clustered bootstrap CIs—never single-seed best runs.
4. **SPDX Headers**: Include `# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0` at the top of new Python files.
5. **CLA**: By submitting a pull request, you confirm that your contribution is your original work and may be distributed under `PolyForm Noncommercial 1.0.0` (and separate commercial licensing by the copyright holder).

## Local Verification

```bash
conda run -n periodiq_ml python -m pytest -v
cd dart_runtime && fvm dart analyze && fvm dart test -r compact
```
