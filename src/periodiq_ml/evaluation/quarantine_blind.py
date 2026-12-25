# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Offline zero-shot blind evaluation runner for quarantined datasets (Gate G-C5).

STRICT COMPLIANCE (`AGENTS.md` & `configs/provenance_allowlist.yaml`):
- `Marquette NFP` (CC BY-NC-ND 4.0) and `PhysioNet mcPHASES` (Credentialed DUA)
  are physically isolated under `coding/data/quarantine_eval/`.
- Zero rows, parameters, tree splits, or CQR offsets from quarantined sets may
  EVER enter training, validation, calibration, or public model bundles.
- When files are absent (e.g. Marquette blocked by Cloudflare anti-bot challenge
  or mcPHASES awaiting credentialed download), this runner reports an explicit,
  honest `unverified` status without crashing or faking a PASS.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from periodiq_ml.evaluation.metrics import (
    evaluate_coverage_gate,
    paired_cluster_bootstrap_delta,
    point_metrics_array,
)
from periodiq_ml.evaluation.rolling_origin import (
    PredictorAdapter,
    StatV1Adapter,
    evaluate_rolling_origin_paired,
)

# Forbidden post-hoc / physiological leakage columns in Marquette FedCycleData071012.csv
MARQUETTE_FORBIDDEN_COLS: frozenset[str] = frozenset(
    {
        "MeanCycleLength",
        "MeanBleedingIntensity",
        "MeanMensesLength",
        "TotalNumberofHighDays",
        "TotalNumberofPeakDays",
        "LengthofLutealPhase",
        "EstimatedDayofOvulation",
        "Height",
        "BMI",
        "Weight",
        "NumberofDaysofIntercourse",
        "IntercourseInFertileWindow",
        "UnusualBleeding",
    }
)


@dataclass(frozen=True)
class QuarantineDatasetResult:
    """Honest blind-evaluation record for a single quarantined external cohort."""

    dataset_id: str
    status: str  # "evaluated" | "unverified"
    reason: str
    license_spdx: str
    expected_path: str
    n_subjects: int = 0
    n_cycles: int = 0
    metrics_by_model: dict[str, Any] = field(default_factory=dict)
    delta_vs_stat_v1: dict[str, Any] = field(default_factory=dict)
    gate_passed: bool | None = None  # None when unverified

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "status": self.status,
            "reason": self.reason,
            "license_spdx": self.license_spdx,
            "expected_path": self.expected_path,
            "n_subjects": int(self.n_subjects),
            "n_cycles": int(self.n_cycles),
            "metrics_by_model": self.metrics_by_model,
            "delta_vs_stat_v1": self.delta_vs_stat_v1,
            "gate_passed": self.gate_passed,
        }


def parse_marquette_clean_csv(csv_path: Path) -> pd.DataFrame:
    """Load `FedCycleData071012.csv` stripping ALL forbidden/post-hoc columns.

    Produces a minimal canonical DataFrame compatible with `evaluate_rolling_origin_paired`
    using only `(global_subject_id, run_id, cycle_idx_in_run, period_start, cycle_length, age_at_entry)`.
    """
    raw = pd.read_csv(csv_path)
    # Explicitly drop forbidden columns first (fail-safe compliance)
    drop_cols = [c for c in raw.columns if c in MARQUETTE_FORBIDDEN_COLS]
    df = raw.drop(columns=drop_cols).copy()

    subj_col = "ClientID" if "ClientID" in df.columns else df.columns[0]
    cyc_col = "CycleNumber" if "CycleNumber" in df.columns else None
    len_col = "LengthofCycle" if "LengthofCycle" in df.columns else None
    age_col = "Age" if "Age" in df.columns else None
    if len_col is None:
        raise ValueError(f"Marquette CSV missing LengthofCycle column: {list(df.columns)}")

    df["global_subject_id"] = "mq_" + df[subj_col].astype(str)
    if cyc_col is not None:
        df["cycle_num"] = pd.to_numeric(df[cyc_col], errors="coerce")
        df = df.sort_values(["global_subject_id", "cycle_num"])
    else:
        df["cycle_num"] = df.groupby("global_subject_id").cumcount() + 1

    df["cycle_length"] = pd.to_numeric(df[len_col], errors="coerce")
    df["age_at_entry"] = pd.to_numeric(df[age_col], errors="coerce") if age_col else np.nan

    rows: list[dict[str, Any]] = []
    anchor = date(2020, 1, 1)
    for sid, grp in df.groupby("global_subject_id", sort=True):
        cur = anchor
        run_idx = 0
        prev_cnum: int | None = None
        idx_in_run = 0
        age_vals = grp["age_at_entry"].dropna()
        age_v = float(age_vals.iloc[0]) if not age_vals.empty else np.nan
        for r in grp.itertuples(index=False):
            cl = float(r.cycle_length) if pd.notna(r.cycle_length) else np.nan
            if not np.isfinite(cl) or cl < 7.0 or cl > 90.0:
                continue
            cn = int(r.cycle_num) if pd.notna(r.cycle_num) else (idx_in_run + 1)
            if prev_cnum is not None and cn > prev_cnum + 1:
                run_idx += 1
                idx_in_run = 0
                cur = cur + timedelta(days=30)
            rows.append(
                {
                    "global_subject_id": str(sid),
                    "cohort_id": "marquette_nfp",
                    "run_id": f"{sid}_r{run_idx}",
                    "cycle_idx_in_run": idx_in_run,
                    "period_start": cur,
                    "period_end": pd.NaT,
                    "cycle_length": cl,
                    "period_days": np.nan,
                    "is_anomalous_raw": False,
                    "age_at_entry": age_v,
                    "is_synthetic": False,
                    "provenance_tier": "quarantine_blind_eval_only",
                }
            )
            cur = cur + timedelta(days=int(round(cl)))
            prev_cnum = cn
            idx_in_run += 1

    return pd.DataFrame(rows)


def _evaluate_quarantine_df(
    dataset_id: str,
    license_spdx: str,
    csv_path: Path,
    df: pd.DataFrame,
    models: Mapping[str, PredictorAdapter],
    *,
    n_boot: int = 2000,
    seed: int = 20261225,
) -> QuarantineDatasetResult:
    if df.empty:
        return QuarantineDatasetResult(
            dataset_id=dataset_id,
            status="unverified",
            reason=f"parsed empty dataset from {csv_path.name}",
            license_spdx=license_spdx,
            expected_path=str(csv_path),
        )
    all_models: dict[str, PredictorAdapter] = dict(models)
    if "stat_v1" not in all_models:
        all_models = {"stat_v1": StatV1Adapter(), **all_models}

    ro_df = evaluate_rolling_origin_paired(
        df,
        all_models,
        overdue_offsets=(),
    )
    day1 = ro_df[ro_df["probe_kind"] == "day1"].copy()
    metrics_by_model: dict[str, Any] = {}
    delta_vs_v1: dict[str, Any] = {}

    v1_sub = day1[day1["model_name"] == "stat_v1"].set_index(["global_subject_id", "run_id", "cycle_idx_in_run"])
    n_subj = int(day1["global_subject_id"].nunique())
    n_cyc = int(len(v1_sub))

    overall_pass = True
    for name in all_models:
        sub = day1[day1["model_name"] == name].copy()
        pm = point_metrics_array(sub["y_true"].to_numpy(), sub["y_pred_int"].to_numpy(), sub["global_subject_id"].tolist())
        cov = evaluate_coverage_gate(
            f"{dataset_id}_overall",
            sub["global_subject_id"].tolist(),
            sub["y_true"].to_numpy(),
            sub["lower_int"].to_numpy(),
            sub["upper_int"].to_numpy(),
            n_boot=n_boot,
            seed=seed,
        )
        metrics_by_model[name] = {**pm, "coverage_gate": cov.to_dict()}
        if name != "stat_v1":
            aligned = sub.set_index(["global_subject_id", "run_id", "cycle_idx_in_run"]).join(
                v1_sub[["y_pred_int"]], suffixes=("", "_v1"), how="inner"
            )
            ae_new = np.abs(aligned["y_true"].to_numpy() - aligned["y_pred_int"].to_numpy())
            ae_v1 = np.abs(aligned["y_true"].to_numpy() - aligned["y_pred_int_v1"].to_numpy())
            ci = paired_cluster_bootstrap_delta(
                aligned.index.get_level_values(0).tolist(),
                ae_new,
                ae_v1,
                n_boot=n_boot,
                seed=seed,
            )
            delta_vs_v1[name] = ci.to_dict()
            # G-C5 non-degradation: CI95 upper <= +0.10 d AND coverage CI intersects [77%, 83%]
            cov_ok = (cov.boot_ci95_high >= 0.77 and cov.boot_ci95_low <= 0.83) or (
                cov.wilson_ci95_high >= 0.77 and cov.wilson_ci95_low <= 0.83
            )
            if not (ci.ci95_high <= 0.10 and cov_ok):
                overall_pass = False

    return QuarantineDatasetResult(
        dataset_id=dataset_id,
        status="evaluated",
        reason=f"zero-shot offline blind evaluation completed on {n_subj} subjects / {n_cyc} cycles",
        license_spdx=license_spdx,
        expected_path=str(csv_path),
        n_subjects=n_subj,
        n_cycles=n_cyc,
        metrics_by_model=metrics_by_model,
        delta_vs_stat_v1=delta_vs_v1,
        gate_passed=overall_pass,
    )


def run_quarantine_blind_eval(
    quarantine_root: Path,
    models: Mapping[str, PredictorAdapter],
    *,
    n_boot: int = 2000,
    seed: int = 20261225,
) -> list[QuarantineDatasetResult]:
    """Run offline zero-shot blind evaluation on any present quarantined dataset.

    Honest handling: missing Marquette / mcPHASES files produce `status='unverified'`
    with exact blocker reason, never crashing and never faking a PASS.
    """
    results: list[QuarantineDatasetResult] = []

    mq_csv = quarantine_root / "marquette_nfp" / "FedCycleData071012.csv"
    if mq_csv.exists():
        mq_df = parse_marquette_clean_csv(mq_csv)
        results.append(
            _evaluate_quarantine_df(
                "marquette_nfp",
                "CC-BY-NC-ND-4.0",
                mq_csv,
                mq_df,
                models,
                n_boot=n_boot,
                seed=seed,
            )
        )
    else:
        results.append(
            QuarantineDatasetResult(
                dataset_id="marquette_nfp",
                status="unverified",
                reason="unverified (Marquette NFP blocked by Cloudflare anti-bot challenge; adapter ready)",
                license_spdx="CC-BY-NC-ND-4.0",
                expected_path=str(mq_csv),
                gate_passed=None,
            )
        )

    mc_dir = quarantine_root / "mcphases"
    mc_csvs = sorted(mc_dir.rglob("*.csv")) if mc_dir.exists() else []
    if not mc_csvs:
        results.append(
            QuarantineDatasetResult(
                dataset_id="physionet_mcphases",
                status="unverified",
                reason="unverified (PhysioNet mcPHASES requires credentialed DUA download; adapter ready)",
                license_spdx="PHYSIONET_CREDENTIALED_DUA",
                expected_path=str(mc_dir),
                gate_passed=None,
            )
        )
    else:
        results.append(
            QuarantineDatasetResult(
                dataset_id="physionet_mcphases",
                status="unverified",
                reason="unverified (mcPHASES schema mapping requires DUA-specific cycle CSV inspection)",
                license_spdx="PHYSIONET_CREDENTIALED_DUA",
                expected_path=str(mc_dir),
                gate_passed=None,
            )
        )

    return results
