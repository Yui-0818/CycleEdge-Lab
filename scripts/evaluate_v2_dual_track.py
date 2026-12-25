# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""CLI for v2.0.0 Dual-Track Evaluation (Real Utah Zero-Regression + M0..M7 Benchmarks).

Safety interlock:
- Default `--split val` evaluates strictly on `val_real.parquet` & `val_snapshots.parquet`.
- Running on locked `--split test` (`test_real.parquet` & `benchmarks/M0..M7.parquet`)
  REQUIRES explicit `--unlock-test` flag!
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="X does not have valid feature names")

from periodiq_ml.contracts.piqb_v1 import deserialize_piqb_v1, eval_oblivious_tree_f32
from periodiq_ml.contracts.schema_v2 import FEATURE_KEYS_V2
from periodiq_ml.evaluation.multimodal_eval import (
    BENCHMARK_SUITES,
    V2CandidateSpec,
    evaluate_track1_real_utah,
    evaluate_track2_all_suites,
    render_v2_dual_track_audit_md,
    select_dual_regime_champion,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_cqr_fields(cqr_raw: dict[str, Any] | None) -> dict[str, Any]:
    if not cqr_raw:
        return {}
    return {
        "cqr_centers": tuple(float(x) for x in cqr_raw["centers"]),
        "cqr_d_lo": tuple(float(x) for x in cqr_raw["d_lo"]),
        "cqr_d_hi": tuple(float(x) for x in cqr_raw["d_hi"]),
        "cqr_c_scales": tuple(float(x) for x in cqr_raw.get("c_scales", [1.0] * len(cqr_raw["centers"]))),
        "lambda_var": float(cqr_raw.get("lambda_var", 0.20)),
    }


def _eval_piqb_batch_exact(bundle: Any, X: np.ndarray) -> np.ndarray:
    """Exact vectorized Float32 oblivious-tree evaluator matching `eval_oblivious_tree_f32`."""
    x_f32 = np.asarray(X, dtype=np.float32)
    n = x_f32.shape[0]
    t_cnt = bundle.num_trees
    depth = bundle.depth
    k_cnt = bundle.num_heads
    if n == 0:
        return np.empty((0, k_cnt), dtype=np.float64)

    feats = bundle.split_features  # (T, D) uint8
    thresh = bundle.split_thresholds  # (T, D) float32
    leaves = bundle.leaf_values.astype(np.float64, copy=False)  # (T, 2^D, K)
    # Per-feature NaN mode handling (matches piqb_v1.py: 0=AsIs, 1=AsFalse, 2=AsTrue)
    nan_modes = np.array([m.nan_mode for m in bundle.feature_meta], dtype=np.int32)

    acc = np.zeros((n, k_cnt), dtype=np.float64)
    for t in range(t_cnt):
        idx = np.zeros(n, dtype=np.int32)
        for d in range(depth):
            f_i = int(feats[t, d])
            val = x_f32[:, f_i]
            thr = thresh[t, d]
            nm = int(nan_modes[f_i])
            if nm == 2:  # AsTrue
                bit = np.where(np.isnan(val), 1, (val > thr).astype(np.int32))
            else:  # AsFalse / AsIs
                bit = (val > thr).astype(np.int32)
            idx |= (bit << d)
        acc += leaves[t, idx, :]
    return bundle.biases[None, :] + bundle.scale * acc


def load_candidate_specs(manifest_path: str | None) -> list[V2CandidateSpec]:
    specs: list[V2CandidateSpec] = [
        V2CandidateSpec(name="stat_v1", kind="stat_v1"),
        V2CandidateSpec(name="v1_adaptive_v2", kind="v1_adaptive_v2", asymmetric_80=True),
        V2CandidateSpec(name="v2_layer12", kind="v2_layer12", asymmetric_80=True),
    ]
    if not manifest_path:
        return specs

    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    for entry in raw.get("candidates", []):
        name = str(entry["name"])
        kind = str(entry.get("kind", "piqb_v1"))
        gate_mode = str(entry.get("regime_gate_mode", "hard_n6"))
        asym = bool(entry.get("asymmetric_80", True))
        resid_mode = str(entry.get("residual_mode", "from_median"))
        sig_only = bool(entry.get("signal_aware_only", False))
        fkeys = tuple(entry.get("feature_cols", FEATURE_KEYS_V2))
        cqr_kw = _load_cqr_fields(entry.get("cqr_table"))

        if kind == "piqb_v1":
            p = Path(entry["piqb_path"])
            bundle = deserialize_piqb_v1(p.read_bytes())
            fn = lambda x, b=bundle: tuple(float(v) for v in eval_oblivious_tree_f32(b, x))
            bfn = lambda X, b=bundle: _eval_piqb_batch_exact(b, X)
            specs.append(
                V2CandidateSpec(
                    name=name, kind="v2_dual_regime_ml", regime_gate_mode=gate_mode,
                    residual_fn=fn, batch_residual_fn=bfn, residual_mode=resid_mode, asymmetric_80=asym,
                    signal_aware_only=sig_only, bundle_bytes=int(p.stat().st_size),
                    feature_keys=fkeys, **cqr_kw,
                )
            )
        elif kind == "lgbm_dir":
            from periodiq_ml.models.lgbm_mq import LgbmMqModel

            mdl = LgbmMqModel.load(Path(entry["model_dir"]))
            specs.append(
                V2CandidateSpec(
                    name=name, kind="v2_dual_regime_ml", regime_gate_mode=gate_mode,
                    residual_fn=lambda x, m=mdl: tuple(float(v) for v in m.predict(x.reshape(1, -1))[0]),
                    batch_residual_fn=lambda X, m=mdl: m.predict(X),
                    residual_mode=resid_mode, asymmetric_80=asym, signal_aware_only=sig_only,
                    bundle_bytes=int(entry.get("bundle_bytes", 0)), feature_keys=fkeys, **cqr_kw,
                )
            )
        elif kind == "linear_dir":
            from periodiq_ml.models.linear_residual import LinearResidualModel

            mdl = LinearResidualModel.load(Path(entry["model_dir"]))
            specs.append(
                V2CandidateSpec(
                    name=name, kind="v2_dual_regime_ml", regime_gate_mode=gate_mode,
                    residual_fn=lambda x, m=mdl: tuple(float(v) for v in m.predict(x.reshape(1, -1))[0]),
                    batch_residual_fn=lambda X, m=mdl: m.predict(X),
                    residual_mode=resid_mode, asymmetric_80=asym, signal_aware_only=sig_only,
                    bundle_bytes=int(entry.get("bundle_bytes", 0)), feature_keys=fkeys, **cqr_kw,
                )
            )
        elif kind == "mlp_dir":
            from periodiq_ml.models.mlp_residual import MlpResidualModel

            mdl = MlpResidualModel.load(Path(entry["model_dir"]))
            specs.append(
                V2CandidateSpec(
                    name=name, kind="v2_dual_regime_ml", regime_gate_mode=gate_mode,
                    residual_fn=lambda x, m=mdl: tuple(float(v) for v in m.predict(x.reshape(1, -1))[0]),
                    batch_residual_fn=lambda X, m=mdl: m.predict(X),
                    residual_mode=resid_mode, asymmetric_80=asym, signal_aware_only=sig_only,
                    bundle_bytes=int(entry.get("bundle_bytes", 0)), feature_keys=fkeys, **cqr_kw,
                )
            )
        elif kind == "v2_layer12_cqr":
            specs.append(
                V2CandidateSpec(
                    name=name, kind="v2_dual_regime_ml", regime_gate_mode=gate_mode,
                    residual_fn=lambda _x: (0.0, 0.0, 0.0), residual_mode="direct_offset",
                    asymmetric_80=asym, signal_aware_only=False, feature_keys=fkeys, **cqr_kw,
                )
            )
        elif kind == "v2_layer12":
            specs.append(V2CandidateSpec(name=name, kind="v2_layer12", asymmetric_80=asym))
        else:
            raise ValueError(f"Unsupported candidate kind: {kind!r}")

    return specs


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="PeriodIQ ML v2.0 Dual-Track Evaluation CLI")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--unlock-test", action="store_true", help="Required safety lock before reading test_real & M0..M7")
    ap.add_argument("--candidates-manifest", type=str, default=None)
    ap.add_argument("--sim-root", type=str, default=str(REPO_ROOT / "data" / "multimodal_sim"))
    ap.add_argument("--suites", type=str, default=",".join(BENCHMARK_SUITES))
    ap.add_argument("--max-subjects", type=int, default=None, help="Optional cap for quick smoke runs")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--report-json", type=str, default=str(REPO_ROOT / "artifacts" / "v2_promotion_report.json"))
    ap.add_argument("--report-md", type=str, default=str(REPO_ROOT / "reports" / "v2_dual_track_audit.md"))
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.split == "test" and not args.unlock_test:
        raise SystemExit("REFUSED: --split test is locked! Pass --unlock-test ONLY once v2.0 finalists are frozen.")

    specs = load_candidate_specs(args.candidates_manifest)
    real_path = REPO_ROOT / "data" / "processed" / f"{args.split}_real.parquet"
    real_df = pd.read_parquet(real_path)

    track1 = evaluate_track1_real_utah(
        real_df, specs, split_label=f"{args.split}_real", n_boot=args.n_boot, seed=args.seed
    )
    suite_list = [s.strip() for s in args.suites.split(",") if s.strip()]
    track2 = evaluate_track2_all_suites(
        Path(args.sim_root), specs, split_mode=args.split, suites=suite_list,
        max_subjects=args.max_subjects, n_boot=args.n_boot, seed=args.seed,
    )
    rec = select_dual_regime_champion(track1, track2)

    report = {
        "schema_version": "2.0.0",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "eval_split": args.split,
        "track1": track1,
        "track2": track2,
        "recommendation": rec,
    }

    out_json = Path(args.report_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    out_md = Path(args.report_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_v2_dual_track_audit_md(report), encoding="utf-8")

    print(f"[evaluate_v2] split={args.split} champion={rec['champion']}")
    print(f"[evaluate_v2] json={out_json}")
    print(f"[evaluate_v2] md={out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
