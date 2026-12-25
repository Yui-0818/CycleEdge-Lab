# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""CLI entry point for independent blind evaluation & P0/P1 promotion gate audit.

Safety lock:
- Default `--split val` runs safely on `val_real.parquet`.
- Running on locked `--split test` REQUIRES explicit `--unlock-test-real` flag
  and is meant to be executed ONCE on frozen Val-selected, Cal-calibrated finalists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from periodiq_ml.evaluation.promotion_gate import (
    evaluate_promotion_gates,
    render_promotion_audit_md,
)
from periodiq_ml.evaluation.quarantine_blind import run_quarantine_blind_eval
from periodiq_ml.evaluation.rolling_origin import (
    AdaptiveV2Adapter,
    HybridResidualAdapter,
    MondrianCQRTable,
    PredictorAdapter,
    StatV1Adapter,
    evaluate_rolling_origin_paired,
    make_piqb_residual_fn,
)
from periodiq_ml.evaluation.stress_tests import (
    run_all_stress_tests,
    run_synthetic_domain_shift_ood_suite,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_json_optional(path_str: str | None) -> dict[str, Any] | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Expected JSON file not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_models_from_manifest(
    manifest_path: str | None,
) -> tuple[dict[str, PredictorAdapter], dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Instantiate `stat_v1`, `adaptive_v2`, plus any frozen candidates declared in JSON manifest."""
    models: dict[str, PredictorAdapter] = {
        "stat_v1": StatV1Adapter(),
        "adaptive_v2": AdaptiveV2Adapter(asymmetric_80=True),
    }
    bundle_meta: dict[str, dict[str, Any]] = {}
    multi_seed: dict[str, Any] | None = None

    if not manifest_path:
        return models, bundle_meta, multi_seed

    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    multi_seed = raw.get("multi_seed_summary")
    for entry in raw.get("candidates", []):
        name = str(entry["name"])
        kind = str(entry.get("kind", "piqb_v1"))
        cqr_raw = entry.get("cqr_table")
        cqr = (
            MondrianCQRTable(
                centers=tuple(float(x) for x in cqr_raw["centers"]),
                d_lo=tuple(float(x) for x in cqr_raw["d_lo"]),
                d_hi=tuple(float(x) for x in cqr_raw["d_hi"]),
                c_scales=tuple(float(x) for x in cqr_raw.get("c_scales", [1.0] * len(cqr_raw["centers"]))),
                lambda_var=float(cqr_raw.get("lambda_var", 0.20)),
                cold_q_lo=float(cqr_raw.get("cold_q_lo", 0.0)),
                cold_q_hi=float(cqr_raw.get("cold_q_hi", 0.0)),
            )
            if cqr_raw
            else None
        )
        asym = bool(entry.get("asymmetric_80", True))
        resid_mode = str(entry.get("residual_mode", "from_median"))
        feat_keys = tuple(entry["feature_cols"]) if entry.get("feature_cols") else None
        extra_kw: dict[str, Any] = {"feature_keys": feat_keys} if feat_keys else {}

        if kind == "piqb_v1":
            piqb_p = Path(entry["piqb_path"])
            fn = make_piqb_residual_fn(piqb_p)
            models[name] = HybridResidualAdapter(
                name, fn, cqr_table=cqr, asymmetric_80=asym, residual_mode=resid_mode, **extra_kw
            )
            bundle_meta[name] = {
                "bundle_bytes": int(piqb_p.stat().st_size),
                "sha256": _sha256_file(piqb_p),
                "state_json_max_bytes": int(entry.get("state_json_max_bytes", 692)),
            }
        elif kind == "lgbm_dir":
            from periodiq_ml.models.lgbm_mq import LgbmMqModel

            mdl = LgbmMqModel.load(Path(entry["model_dir"]))
            models[name] = HybridResidualAdapter(
                name,
                lambda x, _f, m=mdl: tuple(float(v) for v in m.predict(x.reshape(1, -1))[0]),
                cqr_table=cqr, asymmetric_80=asym, residual_mode=resid_mode, **extra_kw
            )
            bundle_meta[name] = {
                "bundle_bytes": int(entry.get("bundle_bytes", 21225)),
                "state_json_max_bytes": int(entry.get("state_json_max_bytes", 692)),
            }
        elif kind == "linear_dir":
            from periodiq_ml.models.linear_residual import LinearResidualModel

            mdl = LinearResidualModel.load(Path(entry["model_dir"]))
            models[name] = HybridResidualAdapter(
                name,
                lambda x, _f, m=mdl: tuple(float(v) for v in m.predict(x.reshape(1, -1))[0]),
                cqr_table=cqr, asymmetric_80=asym, residual_mode=resid_mode, **extra_kw
            )
            bundle_meta[name] = {
                "bundle_bytes": int(entry.get("bundle_bytes", 244)),
                "state_json_max_bytes": int(entry.get("state_json_max_bytes", 692)),
            }
        elif kind == "mlp_dir":
            from periodiq_ml.models.mlp_residual import MlpResidualModel

            mdl = MlpResidualModel.load(Path(entry["model_dir"]))
            models[name] = HybridResidualAdapter(
                name,
                lambda x, _f, m=mdl: tuple(float(v) for v in m.predict(x.reshape(1, -1))[0]),
                cqr_table=cqr, asymmetric_80=asym, residual_mode=resid_mode, **extra_kw
            )
            bundle_meta[name] = {
                "bundle_bytes": int(entry.get("bundle_bytes", 3488)),
                "state_json_max_bytes": int(entry.get("state_json_max_bytes", 692)),
            }
        elif kind == "zero_residual":
            models[name] = HybridResidualAdapter(
                name,
                lambda _x, _f: (0.0, 0.0, 0.0),
                cqr_table=cqr,
                asymmetric_80=asym,
                residual_mode="direct_offset",
            )
            bundle_meta[name] = {
                "bundle_bytes": 0,
                "state_json_max_bytes": int(entry.get("state_json_max_bytes", 692)),
            }
        elif kind == "adaptive_v2_raw":
            models[name] = AdaptiveV2Adapter(name=name, asymmetric_80=asym)
            bundle_meta[name] = {
                "bundle_bytes": 0,
                "state_json_max_bytes": int(entry.get("state_json_max_bytes", 692)),
            }
        elif kind == "adaptive_v2_sym":
            models[name] = AdaptiveV2Adapter(name=name, asymmetric_80=False)
        else:
            raise ValueError(f"Unsupported candidate kind in manifest: {kind!r}")

    return models, bundle_meta, multi_seed


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="PeriodIQ ML Independent Evaluation & Promotion Gate CLI")
    ap.add_argument("--split", choices=["val", "test"], default="val", help="Target pure-real split")
    ap.add_argument(
        "--unlock-test-real",
        action="store_true",
        help="Required safety interlock before unlocking blind test_real.parquet",
    )
    ap.add_argument("--candidates-manifest", type=str, default=None, help="JSON manifest of frozen finalists")
    ap.add_argument("--gates-yaml", type=str, default=str(REPO_ROOT / "configs" / "promotion_gates.yaml"))
    ap.add_argument("--quarantine-root", type=str, default=str(REPO_ROOT / "data" / "quarantine_eval"))
    ap.add_argument("--report-json", type=str, default=str(REPO_ROOT / "artifacts" / "promotion_report.json"))
    ap.add_argument("--report-md", type=str, default=str(REPO_ROOT / "reports" / "promotion_audit.md"))
    ap.add_argument("--skip-stress", action="store_true")
    ap.add_argument("--stress-scale", choices=["fast", "full"], default="full")
    ap.add_argument("--stress-model", type=str, default=None, help="Model name to run ST-01..ST-06 against")
    ap.add_argument("--include-aux-ood", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--compliance-json", type=str, default=None)
    ap.add_argument("--latency-json", type=str, default=None)
    ap.add_argument("--dart-parity-json", type=str, default=None)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.split == "test" and not args.unlock_test_real:
        raise SystemExit(
            "REFUSED: --split test is locked! Pass --unlock-test-real ONLY once finalists are frozen."
        )

    data_file = REPO_ROOT / "data" / "processed" / f"{args.split}_real.parquet"
    if not data_file.exists():
        raise SystemExit(f"Split file not found: {data_file}")
    eval_df = pd.read_parquet(data_file)

    models, bundle_meta, multi_seed = _build_models_from_manifest(args.candidates_manifest)
    compliance_meta = _load_json_optional(args.compliance_json)
    latency_meta = _load_json_optional(args.latency_json)
    dart_parity_meta = _load_json_optional(args.dart_parity_json)

    ro_df = evaluate_rolling_origin_paired(eval_df, models, overdue_offsets=(3, 5, 7))

    # Run stress tests on primary non-stat_v1 candidate (last added or adaptive_v2)
    cand_keys = [k for k in models if k != "stat_v1"]
    if args.stress_model and args.stress_model in models:
        primary_cand = models[args.stress_model]
    else:
        primary_cand = models["catboost_mq"] if "catboost_mq" in models else (models[cand_keys[-1]] if cand_keys else models["stat_v1"])
    stress_results = (
        []
        if args.skip_stress
        else run_all_stress_tests(
            primary_cand,
            scale=args.stress_scale,
            n_boot=args.n_boot,
            seed=args.seed,
            dart_parity_json=dart_parity_meta,
        )
    )

    quarantine_results = run_quarantine_blind_eval(
        Path(args.quarantine_root),
        models,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    aux_ood = (
        run_synthetic_domain_shift_ood_suite(
            models,
            n_subjects_per_scenario=200 if args.stress_scale == "fast" else 300,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        if args.include_aux_ood
        else None
    )

    report = evaluate_promotion_gates(
        ro_df,
        gates_yaml_path=Path(args.gates_yaml),
        eval_split=f"{args.split}_real",
        stress_tests=stress_results,
        quarantine_results=quarantine_results,
        auxiliary_synthetic_ood=aux_ood,
        multi_seed_summary=multi_seed,
        compliance_meta=compliance_meta,
        latency_meta=latency_meta,
        dart_parity_meta=dart_parity_meta,
        bundle_meta_by_model=bundle_meta,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    out_json = Path(args.report_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    out_md = Path(args.report_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_promotion_audit_md(report), encoding="utf-8")

    print(f"[evaluate_gates] split={report.eval_split} M={report.n_subjects} N={report.n_cycles_day1}")
    print(f"[evaluate_gates] champion={report.champion_candidate} decision={report.overall_decision}")
    print(f"[evaluate_gates] json={out_json}")
    print(f"[evaluate_gates] md={out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
