# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Unit tests for v2.0 Dual-Track evaluation engine (uses synthetic / val_real ONLY)."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import pandas as pd

from periodiq_ml.contracts.schema_v2 import (
    FEATURE_KEYS_V2,
    MODALITY_BIT_MUCUS,
    MODALITY_BIT_S1_ONBOARDING,
)
from periodiq_ml.evaluation.multimodal_eval import (
    V2CandidateSpec,
    evaluate_multimodal_suite,
    evaluate_track1_real_utah,
    render_v2_dual_track_audit_md,
    select_dual_regime_champion,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_real_fixture() -> pd.DataFrame:
    val_p = REPO_ROOT / "data" / "processed" / "val_real.parquet"
    if val_p.exists():
        df = pd.read_parquet(val_p)
        keep = sorted(df["global_subject_id"].unique().tolist())[:25]
        return df[df["global_subject_id"].isin(keep)].copy()
    rows = []
    for s in range(10):
        cur = dt.date(2023, 1, 1)
        for t in range(10):
            cl = 28.0 + ((s + t) % 3) - 1.0
            rows.append({
                "global_subject_id": f"r_{s}",
                "run_id": f"r_{s}_0",
                "cycle_idx_in_run": t,
                "period_start": cur,
                "cycle_length": cl,
                "is_anomalous_raw": False,
                "age_at_entry": 29.0,
            })
            cur += dt.timedelta(days=int(cl))
    return pd.DataFrame(rows)


def test_track1_exact_identity_and_zero_crossing() -> None:
    real_df = _make_real_fixture()
    specs = [
        V2CandidateSpec(name="stat_v1", kind="stat_v1"),
        V2CandidateSpec(name="v1_adaptive_v2", kind="v1_adaptive_v2"),
        V2CandidateSpec(name="v2_layer12", kind="v2_layer12"),
        V2CandidateSpec(
            name="v2_ml_hard_n6",
            kind="v2_dual_regime_ml",
            regime_gate_mode="hard_n6",
            residual_fn=lambda _x: (-6.0, -0.3, 6.5),
            residual_mode="from_median",
        ),
        V2CandidateSpec(
            name="v2_ml_smooth",
            kind="v2_dual_regime_ml",
            regime_gate_mode="smooth_n4_6",
            residual_fn=lambda _x: (8.0, -2.0, -9.0),  # Wild crossed outputs!
            residual_mode="from_median",
            signal_aware_only=True,
        ),
    ]
    t1 = evaluate_track1_real_utah(real_df, specs, split_label="val_real_unit", n_boot=200, seed=42)
    assert t1["v2_layer12_vs_v1_identity_max_abs_diff"] == 0.0
    # signal_aware_only with zero signals MUST also equal v1_adaptive_v2 identically!
    assert math.isclose(
        t1["models"]["v2_ml_smooth"]["overall"]["mae"],
        t1["models"]["v1_adaptive_v2"]["overall"]["mae"],
        abs_tol=1e-12,
    )
    for m in t1["models"].values():
        assert m["overall"]["crossing_rate"] == 0.0


def test_track2_val_suite_and_markdown_render() -> None:
    sim_root = REPO_ROOT / "data" / "multimodal_sim"
    val_snaps = pd.read_parquet(sim_root / "val_snapshots.parquet")
    cycles = pd.read_parquet(sim_root / "cycles.parquet")
    profs = pd.read_parquet(sim_root / "profiles.parquet")

    keep = sorted(val_snaps["global_subject_id"].unique().tolist())[:20]
    val_sub = val_snaps[val_snaps["global_subject_id"].isin(keep)].copy()
    prof_map = {
        str(r.global_subject_id): (
            None if (int(r.age_missing) == 1 or pd.isna(r.age_at_entry)) else float(r.age_at_entry),
            None if pd.isna(r.s1_typical_cycle_days) else float(r.s1_typical_cycle_days),
            None if pd.isna(r.s1_self_regularity) else str(r.s1_self_regularity),
        )
        for r in profs[profs["global_subject_id"].isin(keep)].itertuples(index=False)
    }

    specs = [
        V2CandidateSpec(name="stat_v1", kind="stat_v1"),
        V2CandidateSpec(name="v1_adaptive_v2", kind="v1_adaptive_v2"),
        V2CandidateSpec(name="v2_layer12", kind="v2_layer12"),
        V2CandidateSpec(
            name="v2_ml_mock",
            kind="v2_dual_regime_ml",
            regime_gate_mode="hard_n6",
            residual_fn=lambda x: (-4.0, 0.0, 4.5),
            feature_keys=FEATURE_KEYS_V2,
        ),
    ]
    res = evaluate_multimodal_suite(
        "M7_random_partial", val_sub, cycles, prof_map, {}, {}, specs, n_boot=200, seed=7
    )
    assert res["n_subjects"] == 20
    assert res["n_probes"] > 100
    for m in res["models"].values():
        assert m["overall"]["crossing_rate"] == 0.0
        assert math.isfinite(m["n_lt_6"]["mae"])
        assert math.isfinite(m["n_ge_6"]["mae"])

    t1 = evaluate_track1_real_utah(_make_real_fixture(), specs, split_label="val_real_unit", n_boot=200, seed=7)
    t2 = {"track": "track2", "disclaimer": "Synthetic only.", "suites": {"M7_random_partial": res}}
    rec = select_dual_regime_champion(t1, t2)
    assert rec["champion"] in ("v1_adaptive_v2", "v2_layer12", "v2_ml_mock")

    md = render_v2_dual_track_audit_md({
        "generated_at_utc": "2026-12-25T00:00:00Z",
        "eval_split": "val",
        "track1": t1,
        "track2": t2,
        "recommendation": rec,
    })
    assert "Track 1" in md and "Track 2" in md and "M7_random_partial" in md
    _ = MODALITY_BIT_MUCUS | MODALITY_BIT_S1_ONBOARDING
