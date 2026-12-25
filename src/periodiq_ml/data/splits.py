# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Subject-disjoint stratified 4-way split (50/15/15/20) and rolling-origin expander.

Enforces:
- Split proportions: 50% Train / 15% Val / 15% Cal / 20% Test by UNIQUE `global_subject_id`.
- Stratification tuple: `(cohort_id, age_bucket, regularity_tier, n_cycles_bucket)`.
- Persistent `split_manifest.json` with SHA-256 provenance hashes.
- Strict clean-room isolation: ZERO quarantine cohorts permitted.
- Rolling-origin expander calling `PointInTimeContext.as_of_reference_date()` so
  ongoing periods, future cycles, and future daily observations are strictly masked.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from periodiq_ml.data.etl_cleanroom import assert_clean_schema
from periodiq_ml.data.point_in_time import (
    CycleRecord,
    DailyObservation,
    PointInTimeContext,
    compute_causal_age_years,
    is_anomalous_causal,
    round_half_even,
)

SPLIT_RATIOS: dict[str, float] = {
    "train": 0.50,
    "val": 0.15,
    "cal": 0.15,
    "test": 0.20,
}
SPLIT_ORDER: tuple[str, ...] = ("train", "val", "cal", "test")


@dataclass(frozen=True)
class FourWaySplit:
    train_subjects: frozenset[str]
    val_subjects: frozenset[str]
    cal_subjects: frozenset[str]
    test_subjects: frozenset[str]
    manifest: dict[str, Any]

    def subject_sets(self) -> dict[str, frozenset[str]]:
        return {
            "train": self.train_subjects,
            "val": self.val_subjects,
            "cal": self.cal_subjects,
            "test": self.test_subjects,
        }


def _age_bucket(age: float | None) -> str:
    if age is None or not np.isfinite(age):
        return "missing"
    if age < 25:
        return "<25"
    if age < 30:
        return "25-29"
    if age < 35:
        return "30-34"
    if age < 40:
        return "35-39"
    return "40+"


def _regularity_tier(sd: float | None) -> str:
    if sd is None or not np.isfinite(sd):
        return "sparse"
    if sd < 3.2:
        return "regular"
    if sd < 6.0:
        return "moderate"
    return "irregular"


def _n_cycles_bucket(n: int) -> str:
    if n <= 2:
        return "1-2"
    if n <= 6:
        return "3-6"
    return "7+"


def _hash_subject_list(subjects: list[str]) -> str:
    payload = "\n".join(sorted(subjects)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_subject_disjoint_split(
    real_df: pd.DataFrame,
    *,
    seed: int = 20261225,
    ratios: dict[str, float] | None = None,
    source_sha256: dict[str, str] | None = None,
    manifest_path: Path | None = None,
) -> FourWaySplit:
    """Create a deterministic stratified 4-way subject-disjoint split."""
    assert_clean_schema(real_df, allow_quarantine=False)
    rat = ratios or SPLIT_RATIOS
    total_r = sum(rat.values())
    if abs(total_r - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_r}")

    # Compute per-subject stratification tuple
    subj_meta: list[dict[str, Any]] = []
    for sid, grp in real_df.groupby("global_subject_id", sort=True):
        cohort = str(grp["cohort_id"].iloc[0])
        ages = grp["age_at_entry"].dropna()
        age_val = float(ages.iloc[0]) if not ages.empty else None
        valid_cl = grp["cycle_length"].dropna().to_numpy(dtype=np.float64)
        valid_cl = valid_cl[(valid_cl >= 7.0) & (valid_cl <= 90.0)]
        sd_val = float(np.std(valid_cl, ddof=1)) if len(valid_cl) >= 3 else None
        stratum = (
            cohort,
            _age_bucket(age_val),
            _regularity_tier(sd_val),
            _n_cycles_bucket(len(valid_cl)),
        )
        subj_meta.append({"sid": str(sid), "stratum": stratum, "n_valid": int(len(valid_cl))})

    rng = np.random.default_rng(seed)
    assigned: dict[str, str] = {}
    stratum_groups: dict[tuple[str, ...], list[str]] = {}
    for row in subj_meta:
        stratum_groups.setdefault(row["stratum"], []).append(row["sid"])

    # Maintain running global counts to keep exact 50/15/15/20 proportions even for small strata
    running_counts = {k: 0 for k in SPLIT_ORDER}
    total_subjects = len(subj_meta)
    targets = {k: rat[k] * total_subjects for k in SPLIT_ORDER}

    for stratum_key in sorted(stratum_groups.keys()):
        sids = list(stratum_groups[stratum_key])
        rng.shuffle(sids)
        # Allocate proportionally inside stratum using largest-deficit greedy assignment
        stratum_n = len(sids)
        if stratum_n >= 4:
            # First allocate integer quotas per split within stratum
            exact = {k: rat[k] * stratum_n for k in SPLIT_ORDER}
            floor_q = {k: int(np.floor(exact[k])) for k in SPLIT_ORDER}
            rem = stratum_n - sum(floor_q.values())
            order_rem = sorted(
                SPLIT_ORDER,
                key=lambda k: (exact[k] - floor_q[k], targets[k] - running_counts[k]),
                reverse=True,
            )
            for k in order_rem[:rem]:
                floor_q[k] += 1
            ptr = 0
            for k in SPLIT_ORDER:
                for sid in sids[ptr : ptr + floor_q[k]]:
                    assigned[sid] = k
                    running_counts[k] += 1
                ptr += floor_q[k]
        else:
            # Small stratum: assign each subject to split with largest global deficit
            for sid in sids:
                best = max(SPLIT_ORDER, key=lambda k: targets[k] - running_counts[k])
                assigned[sid] = best
                running_counts[best] += 1

    sets: dict[str, list[str]] = {k: [] for k in SPLIT_ORDER}
    for sid, split_name in assigned.items():
        sets[split_name].append(sid)

    # Zero-intersection sanity check
    for i, a in enumerate(SPLIT_ORDER):
        sa = set(sets[a])
        for b in SPLIT_ORDER[i + 1 :]:
            sb = set(sets[b])
            if sa & sb:
                raise AssertionError(f"Subject leakage between {a} and {b}: {sa & sb}")

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "ratios": dict(rat),
        "total_subjects": total_subjects,
        "total_rows": int(len(real_df)),
        "cohorts_included": sorted(real_df["cohort_id"].dropna().astype(str).unique().tolist()),
        "source_sha256": dict(source_sha256 or {}),
        "splits": {
            k: {
                "n_subjects": len(sets[k]),
                "fraction": round(len(sets[k]) / max(1, total_subjects), 4),
                "subjects_sha256": _hash_subject_list(sets[k]),
                "subject_ids": sorted(sets[k]),
            }
            for k in SPLIT_ORDER
        },
        "pairwise_overlap_count": 0,
    }

    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return FourWaySplit(
        train_subjects=frozenset(sets["train"]),
        val_subjects=frozenset(sets["val"]),
        cal_subjects=frozenset(sets["cal"]),
        test_subjects=frozenset(sets["test"]),
        manifest=manifest,
    )


def _to_date(val: Any) -> date | None:
    if val is None or pd.isna(val):
        return None
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    if isinstance(val, (datetime, pd.Timestamp)):
        return val.date()
    return date.fromisoformat(str(val)[:10])


def expand_rolling_origin(
    cycles_df: pd.DataFrame,
    daily_df: pd.DataFrame | None = None,
    *,
    split_map: dict[str, str] | None = None,
    mid_period_probe: bool = True,
) -> pd.DataFrame:
    """Expand longitudinal cycles into strictly causal point-in-time snapshots.

    Uses `PointInTimeContext.as_of_reference_date()` directly on every snapshot.
    When `mid_period_probe=True` and a cycle has `period_end > period_start`,
    emits an additional snapshot on `period_start + 1d` (strictly inside menses)
    so leakage guard #3 verifies `cur_period_days` is masked to NaN!
    """
    assert_clean_schema(cycles_df, allow_quarantine=False)

    daily_by_subj: dict[str, tuple[DailyObservation, ...]] = {}
    if daily_df is not None and not daily_df.empty:
        for sid, dgrp in daily_df.groupby("global_subject_id", sort=False):
            obs_list: list[DailyObservation] = []
            for r in dgrp.itertuples(index=False):
                rd = _to_date(r.record_date)
                if rd is None:
                    continue
                pain_p = bool(r.pain_present)
                pain_l = int(r.pain_level) if (pain_p and pd.notna(r.pain_level)) else None
                if pain_p and (pain_l is None or not (1 <= pain_l <= 10)):
                    continue
                fl = int(np.clip(round(float(r.flow_level)), 1, 10)) if pd.notna(r.flow_level) else 1
                ml = int(np.clip(round(float(r.mood_level)), 1, 10)) if pd.notna(r.mood_level) else 5
                obs_list.append(
                    DailyObservation(
                        record_date=rd,
                        pain_present=pain_p,
                        pain_level=pain_l,
                        flow_level=fl,
                        mood_level=ml,
                    )
                )
            daily_by_subj[str(sid)] = tuple(obs_list)

    sorted_df = cycles_df.sort_values(["global_subject_id", "run_id", "cycle_idx_in_run"])
    out_rows: list[dict[str, Any]] = []

    for (sid, run_id), grp in sorted_df.groupby(["global_subject_id", "run_id"], sort=False):
        sid_s = str(sid)
        split_name = split_map.get(sid_s, "unassigned") if split_map else "unassigned"
        recs: list[CycleRecord] = []
        raw_ends: list[date | None] = []
        target_lens: list[float] = []
        is_syn = bool(grp["is_synthetic"].iloc[0])
        cohort = str(grp["cohort_id"].iloc[0])
        age_entry_raw = grp["age_at_entry"].iloc[0]
        age_entry = float(age_entry_raw) if pd.notna(age_entry_raw) else None
        first_start = _to_date(grp["period_start"].iloc[0])
        birthday_approx = (
            first_start - timedelta(days=round_half_even(age_entry * 365.2425))
            if (age_entry is not None and first_start is not None)
            else None
        )

        for row in grp.itertuples(index=False):
            p_start = _to_date(row.period_start)
            if p_start is None:
                continue
            p_end = _to_date(row.period_end)
            cl = float(row.cycle_length) if pd.notna(row.cycle_length) else np.nan
            pd_val = int(round(float(row.period_days))) if (p_end is not None and pd.notna(row.period_days)) else None
            if p_end is not None and pd_val is not None and p_end < p_start:
                p_end = None
                pd_val = None
            recs.append(
                CycleRecord(
                    period_start=p_start,
                    period_end=p_end,
                    cycle_length=cl if np.isfinite(cl) else None,
                    period_days=pd_val,
                    is_anomalous=bool(row.is_anomalous_raw),
                )
            )
            raw_ends.append(p_end)
            target_lens.append(cl)

        subj_daily = daily_by_subj.get(sid_s)
        for t, cur_cycle in enumerate(recs):
            target = target_lens[t]
            if not np.isfinite(target):
                continue

            # Day 1 probe + optional mid-period probe strictly before period_end
            probes: list[tuple[str, date]] = [("day1", cur_cycle.period_start)]
            if (
                mid_period_probe
                and raw_ends[t] is not None
                and raw_ends[t] > cur_cycle.period_start
            ):
                probes.append(("mid_menses", cur_cycle.period_start + timedelta(days=1)))

            for probe_kind, ref_date in probes:
                ctx = PointInTimeContext(
                    reference_date=ref_date,
                    cycles=tuple(recs),
                    daily_records=subj_daily,
                ).as_of_reference_date()
                assert not ctx.has_future_leakage(), "PointInTimeContext leakage detected!"

                # Strictly completed historical cycles (excluding current cycle t)
                hist_cycles = [
                    c
                    for c in (ctx.cycles or ())
                    if c.period_start < cur_cycle.period_start and c.cycle_length is not None
                ]
                hist_lengths = [float(c.cycle_length) for c in hist_cycles if c.cycle_length is not None]
                hist_end_dates = [
                    c.period_start + timedelta(days=round_half_even(float(c.cycle_length)))
                    for c in hist_cycles
                    if c.cycle_length is not None
                ]
                max_hist_end = max(hist_end_dates) if hist_end_dates else pd.NaT

                # Current cycle as seen after truncation (period_end/period_days masked if ongoing!)
                cur_safe = next(
                    (c for c in (ctx.cycles or ()) if c.period_start == cur_cycle.period_start),
                    None,
                )
                cur_p_days = float(cur_safe.period_days) if (cur_safe and cur_safe.period_days is not None) else np.nan
                cur_p_end = cur_safe.period_end if cur_safe else None

                # Max daily observation date seen after truncation
                kept_daily = ctx.daily_records or ()
                max_daily_date = max((d.record_date for d in kept_daily), default=pd.NaT)

                # Strict causal features (no future leak)
                n_hist = len(hist_lengths)
                if n_hist >= 1:
                    hist_arr = np.asarray(hist_lengths, dtype=np.float64)
                    med_past = float(np.median(hist_arr))
                    lag1_len = float(hist_arr[-1])
                    lag1_dev = float(np.clip(lag1_len - med_past, -15.0, 20.0))
                    sd_past = float(np.std(hist_arr, ddof=1)) if n_hist >= 2 else np.nan
                    cld_med = (
                        float(np.median(np.abs(np.diff(hist_arr)))) if n_hist >= 2 else np.nan
                    )
                    # Causal anomaly rate over past cycles only
                    past_anoms = 0
                    seen: list[float] = []
                    for v in hist_lengths:
                        if seen and is_anomalous_causal(v, seen):
                            past_anoms += 1
                        seen.append(v)
                    anom_rate = past_anoms / n_hist
                else:
                    med_past = np.nan
                    lag1_dev = np.nan
                    sd_past = np.nan
                    cld_med = np.nan
                    anom_rate = np.nan

                age_ref = compute_causal_age_years(birthday_approx, ref_date)

                out_rows.append(
                    {
                        "global_subject_id": sid_s,
                        "cohort_id": cohort,
                        "split": split_name,
                        "run_id": str(run_id),
                        "cycle_idx_in_run": t,
                        "probe_kind": probe_kind,
                        "reference_date": ref_date,
                        "raw_period_end": raw_ends[t] if raw_ends[t] is not None else pd.NaT,
                        "masked_period_end": cur_p_end if cur_p_end is not None else pd.NaT,
                        "cur_period_days": cur_p_days,
                        "max_feat_completed_cycle_end_date": max_hist_end,
                        "max_feat_daily_record_date": max_daily_date,
                        "n_hist_completed": n_hist,
                        "feat_med_past": med_past,
                        "feat_lag1_dev": lag1_dev,
                        "feat_sd_past": sd_past,
                        "feat_cld_med": cld_med,
                        "feat_anom_rate": anom_rate,
                        "feat_age_years": age_ref if age_ref is not None else np.nan,
                        "feat_age_is_missing": 1.0 if age_ref is None else 0.0,
                        "is_anomalous_causal": (
                            is_anomalous_causal(target, hist_lengths) if n_hist >= 1 else False
                        ),
                        "is_synthetic": is_syn,
                        "provenance_tier": "cleanroom_allowed",
                        "target_cycle_length": float(target),
                    }
                )

    out_df = pd.DataFrame(out_rows)
    if not out_df.empty:
        assert_clean_schema(out_df, allow_quarantine=False)
    return out_df
