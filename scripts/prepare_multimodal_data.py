# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""CLI to generate the isolated v2.0 multi-modal synthetic corpus and 8 benchmarks.

Outputs strictly under `coding/data/multimodal_sim/` (gitignored; NEVER mixed
into `coding/data/processed/` or real Utah `val_real` / `cal_real` / `test_real`):
- `profiles.parquet`
- `cycles.parquet`
- `weight_logs.parquet` (ONLY global_subject_id, log_date, weight_kg — zero height/BMI!)
- `tz_events.parquet`
- `mucus_daily.parquet`
- `ppg_daily.parquet`
- `snapshots_all.parquet`
- `train_snapshots.parquet`, `val_snapshots.parquet`, `cal_snapshots.parquet`, `test_snapshots.parquet`
- `train_modality_dropout.parquet` (>= 30% skeleton-only rows)
- `benchmarks/M0_skeleton_only.parquet` .. `benchmarks/M7_random_partial.parquet`
- `audit/subject_audit.parquet`, `audit/cycle_audit.parquet` (latent truth; audit only!)
- `split_manifest_v2.json` (SHA-256 hashes, zero internal & zero Utah overlap!)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from periodiq_ml.data.multimodal_synthetic_sim import (
    BENCHMARK_SUITE_NAMES,
    FEATURE_KEYS_V2,
    FORBIDDEN_MULTIMODAL_CLIENT_COLUMNS,
    MultiModalSimConfig,
    compute_multimodal_summary_stats,
    generate_multimodal_corpus,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_subject_list(subjects: set[str]) -> str:
    payload = "\n".join(sorted(subjects)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _assert_no_forbidden_client_cols(df: pd.DataFrame, table_name: str) -> None:
    bad = sorted(set(df.columns).intersection(FORBIDDEN_MULTIMODAL_CLIENT_COLUMNS))
    if bad:
        raise ValueError(f"Forbidden latent/anthropometry columns in client table {table_name}: {bad}")


def _write_parquet(df: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return _sha256_file(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate v2.0 multi-modal synthetic corpus.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "multimodal_sim",
        help="Isolated output directory (default: coding/data/multimodal_sim)",
    )
    parser.add_argument(
        "--utah-parquet",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "processed" / "utah_clean.parquet",
        help="Read-only path to real utah_clean.parquet for zero-overlap check",
    )
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--n-train", type=int, default=10000)
    parser.add_argument("--n-val", type=int, default=1500)
    parser.add_argument("--n-cal", type=int, default=1500)
    parser.add_argument("--n-test", type=int, default=3000)
    args = parser.parse_args()

    out_dir: Path = args.output_dir.resolve()
    bench_dir = out_dir / "benchmarks"
    audit_dir = out_dir / "audit"
    for d in (out_dir, bench_dir, audit_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Safety guard: refuse to write inside coding/data/processed/
    if "processed" in {p.name.lower() for p in out_dir.parents} or out_dir.name.lower() == "processed":
        raise RuntimeError(f"Refusing to write multi-modal synthetic data into processed dir: {out_dir}")

    cfg = MultiModalSimConfig(
        n_train=args.n_train,
        n_val=args.n_val,
        n_cal=args.n_cal,
        n_test=args.n_test,
        seed=args.seed,
    )
    print(
        f"[1/4] Generating multi-modal corpus "
        f"(train={cfg.n_train}, val={cfg.n_val}, cal={cfg.n_cal}, test={cfg.n_test}, "
        f"cycles={cfg.min_cycles}-{cfg.max_cycles}, seed={cfg.seed})..."
    )
    corpus = generate_multimodal_corpus(cfg)

    print("[2/4] Verifying zero overlap & client-schema isolation...")
    split_sets: dict[str, set[str]] = {}
    for split_name in ("train", "val", "cal", "test"):
        split_sets[split_name] = set(
            corpus.profiles_df.loc[corpus.profiles_df["split"] == split_name, "global_subject_id"].astype(str)
        )
    split_names = list(split_sets.keys())
    for i, a in enumerate(split_names):
        for b in split_names[i + 1 :]:
            inter = split_sets[a] & split_sets[b]
            if inter:
                raise RuntimeError(f"Subject overlap between {a} and {b}: {len(inter)}")

    utah_overlap_count = 0
    utah_checked = False
    if args.utah_parquet.exists():
        utah_sids = set(pd.read_parquet(args.utah_parquet, columns=["global_subject_id"])["global_subject_id"].astype(str))
        all_mm_sids = set().union(*split_sets.values())
        utah_overlap_count = len(all_mm_sids & utah_sids)
        utah_checked = True
        if utah_overlap_count != 0:
            raise RuntimeError(f"Subject overlap with real Utah detected: {utah_overlap_count}")

    client_tables = {
        "profiles": corpus.profiles_df,
        "cycles": corpus.cycles_df,
        "weight_logs": corpus.weight_logs_df,
        "tz_events": corpus.tz_events_df,
        "mucus_daily": corpus.mucus_daily_df,
        "ppg_daily": corpus.ppg_daily_df,
        "snapshots_all": corpus.snapshots_df,
        "train_modality_dropout": corpus.train_modality_dropout_df,
    }
    for tname, df in client_tables.items():
        _assert_no_forbidden_client_cols(df, tname)
    for bname, bdf in corpus.benchmarks.items():
        _assert_no_forbidden_client_cols(bdf, f"benchmark:{bname}")

    print("[3/4] Writing Parquet files and computing SHA-256 hashes...")
    file_hashes: dict[str, str] = {}
    for tname, df in client_tables.items():
        p = out_dir / f"{tname}.parquet"
        file_hashes[f"{tname}.parquet"] = _write_parquet(df, p)

    for split_name in ("train", "val", "cal", "test"):
        sdf = corpus.snapshots_df.loc[corpus.snapshots_df["split"] == split_name].reset_index(drop=True)
        fname = f"{split_name}_snapshots.parquet"
        file_hashes[fname] = _write_parquet(sdf, out_dir / fname)

    for bname in BENCHMARK_SUITE_NAMES:
        bdf = corpus.benchmarks[bname]
        rel = f"benchmarks/{bname}.parquet"
        file_hashes[rel] = _write_parquet(bdf, out_dir / rel)

    file_hashes["audit/subject_audit.parquet"] = _write_parquet(
        corpus.subject_audit_df, audit_dir / "subject_audit.parquet"
    )
    file_hashes["audit/cycle_audit.parquet"] = _write_parquet(
        corpus.cycle_audit_df, audit_dir / "cycle_audit.parquet"
    )

    print("[4/4] Computing literature-anchor summary stats & writing split_manifest_v2.json...")
    stats = compute_multimodal_summary_stats(corpus)
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": cfg.seed,
        "feature_keys_v2": list(FEATURE_KEYS_V2),
        "config": {
            "n_train": cfg.n_train,
            "n_val": cfg.n_val,
            "n_cal": cfg.n_cal,
            "n_test": cfg.n_test,
            "min_cycles": cfg.min_cycles,
            "max_cycles": cfg.max_cycles,
            "has_skip_merge": False,
        },
        "splits": {
            k: {
                "n_subjects": len(split_sets[k]),
                "subjects_sha256": _hash_subject_list(split_sets[k]),
            }
            for k in split_names
        },
        "pairwise_overlap_count": 0,
        "utah_overlap_checked": utah_checked,
        "utah_overlap_count": utah_overlap_count,
        "validation_metrics": stats,
        "file_sha256": file_hashes,
    }
    manifest_path = out_dir / "split_manifest_v2.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Summary metrics:\n{json.dumps(stats, indent=2)}")
    print(f"Done. Wrote isolated multi-modal corpus + split_manifest_v2.json to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
