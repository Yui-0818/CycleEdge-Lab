# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""CLI to export verified PIQB v1 bundle, 500-vector golden suites, and MODEL_CARD.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from periodiq_ml.contracts.manifest import compute_sha256_hex
from periodiq_ml.export.bundle_builder import export_release_v1
from periodiq_ml.export.model_card_gen import generate_model_card_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PeriodIQ ML v1.0.0 release bundle & 500 golden vectors.")
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=Path("artifacts/candidates/catboost_mq"),
        help="Path to frozen candidate directory containing weights.piqb, manifest.json, calibrator.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/release_v1.0.0"),
        help="Output directory for exported release artifacts.",
    )
    parser.add_argument(
        "--dart-summary-json",
        type=Path,
        default=None,
        help="Optional JSON with verified Dart parity/latency/memory numbers for MODEL_CARD.md.",
    )
    args = parser.parse_args()

    weights_bytes = (args.candidate_dir / "weights.piqb").read_bytes()
    dart_summary = (
        json.loads(args.dart_summary_json.read_text(encoding="utf-8"))
        if args.dart_summary_json is not None and args.dart_summary_json.exists()
        else None
    )
    model_card = generate_model_card_markdown(
        weights_sha256=compute_sha256_hex(weights_bytes),
        weights_size_bytes=len(weights_bytes),
        dart_parity_summary=dart_summary,
    )
    summary = export_release_v1(
        args.candidate_dir,
        args.output_dir,
        model_card_text=model_card,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
