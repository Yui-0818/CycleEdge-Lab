# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""End-to-end clean-room data preparation CLI for PeriodIQ ML.

Outputs:
- `coding/data/raw_cleanroom/utah_creighton/CrMcyclelength_share.csv` (+ provenance)
- `coding/data/quarantine_eval/marquette_clean.parquet` (ONLY if raw CSV is present;
  NEVER read by `processed/` training splits!)
- `coding/data/synthetic/synthetic_cycles.parquet`, `synthetic_daily.parquet`,
  `synthetic_audit.parquet`, `validation_report.json`
- `coding/data/processed/utah_clean.parquet`, `train_real.parquet`, `val_real.parquet`,
  `cal_real.parquet`, `test_real.parquet`, `train_synthetic.parquet`,
  `train_synthetic_daily.parquet`, `rolling_origin_samples.parquet`,
  `split_manifest.json`, `provenance_report.json`
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from periodiq_ml.data.etl_cleanroom import (
    MARQUETTE_LANDING_URL,
    ManualDownloadRequiredError,
    MarquetteAdapter,
    UtahCreightonAdapter,
    assert_clean_schema,
    compute_file_hashes,
    download_utah_creighton,
    write_provenance_log,
)
from periodiq_ml.data.splits import build_subject_disjoint_split, expand_rolling_origin
from periodiq_ml.data.synthetic_sim import SimulatorConfig, generate_synthetic_corpus
from periodiq_ml.data.validate_simulator import validate_simulator


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare clean-room datasets for PeriodIQ ML.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
        help="Root data directory (default: coding/data)",
    )
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument(
        "--n-synth-subjects",
        type=int,
        default=12500,
        help="Number of synthetic subjects (~12 true cycles each -> ~150k cycles)",
    )
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    data_root: Path = args.data_root.resolve()
    raw_dir = data_root / "raw_cleanroom"
    quarantine_dir = data_root / "quarantine_eval"
    synth_dir = data_root / "synthetic"
    processed_dir = data_root / "processed"
    for d in (raw_dir, quarantine_dir, synth_dir, processed_dir):
        d.mkdir(parents=True, exist_ok=True)

    provenance_entries = []

    # 1. Green-light: Download & verify Utah Creighton
    print("[1/5] Downloading & verifying Utah Creighton (cleanroom)...")
    utah_prov = download_utah_creighton(raw_dir, force=args.force_download)
    provenance_entries.append(utah_prov)
    utah_csv = Path(utah_prov.local_path)
    utah_df = UtahCreightonAdapter().load_and_clean(utah_csv)
    assert_clean_schema(utah_df, allow_quarantine=False)
    print(
        f"  Utah Creighton clean: {len(utah_df)} rows, "
        f"{utah_df['global_subject_id'].nunique()} subjects, "
        f"{int(utah_df['cycle_length'].notna().sum())} valid [7,90] cycle lengths, "
        f"SHA-256={utah_prov.sha256}"
    )

    # 2. Red-light quarantine: Marquette NFP (NEVER written to processed/!)
    print("[2/5] Checking quarantined Marquette NFP...")
    marq_status: dict[str, object] = {}
    marq_csv = quarantine_dir / "FedCycleData071012.csv"
    try:
        marq_adapter = MarquetteAdapter()
        marq_clean, marq_trans = marq_adapter.load_and_segregate(marq_csv)
        sha256_m, md5_m, size_m = compute_file_hashes(marq_csv)
        _write_parquet(marq_clean, quarantine_dir / "marquette_clean.parquet")
        _write_parquet(marq_trans, quarantine_dir / "marquette_transitions.parquet")
        marq_status = {
            "status": "quarantined_and_cleaned",
            "natural_rows": int(len(marq_clean)),
            "transition_rows": int(len(marq_trans)),
            "natural_subjects": int(marq_clean["global_subject_id"].nunique()) if len(marq_clean) else 0,
            "sha256": sha256_m,
            "md5": md5_m,
            "size_bytes": size_m,
        }
        print(
            f"  Marquette quarantined: {len(marq_clean)} natural rows, "
            f"{len(marq_trans)} transition rows -> quarantine_eval/ only."
        )
    except ManualDownloadRequiredError as exc:
        marq_status = {
            "status": "manual_browser_download_required",
            "reason": "Cloudflare managed browser challenge on epublications.marquette.edu (bypass prohibited).",
            "landing_url": MARQUETTE_LANDING_URL,
            "expected_path": str(marq_csv),
            "detail": str(exc),
        }
        print(f"  Marquette skipped (manual download required): {marq_status['reason']}")

    # 3. Biphasic physiological synthetic corpus (~150k true cycles)
    print(f"[3/5] Generating biphasic synthetic corpus ({args.n_synth_subjects} subjects)...")
    cfg = SimulatorConfig(n_subjects=args.n_synth_subjects, seed=args.seed)
    corpus = generate_synthetic_corpus(cfg)
    _write_parquet(corpus.cycles_df, synth_dir / "synthetic_cycles.parquet")
    _write_parquet(corpus.daily_df, synth_dir / "synthetic_daily.parquet")
    _write_parquet(corpus.audit_df, synth_dir / "synthetic_audit.parquet")
    print(
        f"  Synthetic corpus: {len(corpus.audit_df)} true cycles, "
        f"{len(corpus.cycles_df)} post-skip observed cycles, "
        f"{len(corpus.daily_df)} daily records."
    )

    # 4. Validate simulator effect-size gates
    print("[4/5] Running simulator effect-size validation gates...")
    val_report = validate_simulator(
        corpus,
        real_reference_df=utah_df,
        output_json=synth_dir / "validation_report.json",
    )
    for g in val_report["gates"]:
        mark = "PASS" if g["passed"] else "FAIL"
        print(f"  [{mark}] {g['name']}: {g['value']} (gate: {g['threshold']})")

    # 5. Build clean-room processed/ splits (Utah real 50/15/15/20 + synthetic train only!)
    print("[5/5] Building clean-room subject-disjoint 4-way splits in processed/...")
    split = build_subject_disjoint_split(
        utah_df,
        seed=args.seed,
        source_sha256={"utah_creighton": utah_prov.sha256},
        manifest_path=processed_dir / "split_manifest.json",
    )

    train_real = utah_df[utah_df["global_subject_id"].isin(split.train_subjects)].copy()
    val_real = utah_df[utah_df["global_subject_id"].isin(split.val_subjects)].copy()
    cal_real = utah_df[utah_df["global_subject_id"].isin(split.cal_subjects)].copy()
    test_real = utah_df[utah_df["global_subject_id"].isin(split.test_subjects)].copy()

    # Final hard clean-room assertions on every single processed export
    for name, frame in (
        ("utah_clean", utah_df),
        ("train_real", train_real),
        ("val_real", val_real),
        ("cal_real", cal_real),
        ("test_real", test_real),
        ("train_synthetic", corpus.cycles_df),
    ):
        assert_clean_schema(frame, allow_quarantine=False)
        _write_parquet(frame, processed_dir / f"{name}.parquet")
    _write_parquet(corpus.daily_df, processed_dir / "train_synthetic_daily.parquet")

    # Expand rolling-origin snapshots on real splits
    split_map: dict[str, str] = {}
    for sname, sset in split.subject_sets().items():
        for sid in sset:
            split_map[sid] = sname
    ro_real = expand_rolling_origin(utah_df, split_map=split_map, mid_period_probe=True)
    assert_clean_schema(ro_real, allow_quarantine=False)
    _write_parquet(ro_real, processed_dir / "rolling_origin_real.parquet")

    # Write provenance logs
    write_provenance_log(provenance_entries, raw_dir / "provenance_log.json")
    prov_summary = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cleanroom_sources": [e.to_dict() for e in provenance_entries],
        "quarantine_eval": {"marquette_nfp": marq_status},
        "simulator_all_gates_passed": bool(val_report["all_gates_passed"]),
        "processed_counts": {
            "utah_clean_rows": int(len(utah_df)),
            "train_real_subjects": len(split.train_subjects),
            "train_real_rows": int(len(train_real)),
            "val_real_subjects": len(split.val_subjects),
            "val_real_rows": int(len(val_real)),
            "cal_real_subjects": len(split.cal_subjects),
            "cal_real_rows": int(len(cal_real)),
            "test_real_subjects": len(split.test_subjects),
            "test_real_rows": int(len(test_real)),
            "train_synthetic_rows": int(len(corpus.cycles_df)),
            "train_synthetic_daily_rows": int(len(corpus.daily_df)),
            "rolling_origin_real_rows": int(len(ro_real)),
        },
    }
    (processed_dir / "provenance_report.json").write_text(
        json.dumps(prov_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Done. Clean-room outputs written to {processed_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
