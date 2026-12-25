# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Clean-room ETL, SHA-256 provenance logging, and pluggable cohort adapters.

Enforces G-A1 Clean-Room Isolation:
- Green-light (`raw_cleanroom/`): Utah Creighton (`CrMcyclelength_share.csv`,
  record-level Hive license `cc-by-nc-3.0`, compatible with PolyForm-NC 1.0.0;
  CEIBA duplicate subset strictly prevented from mixing), plus pluggable
  `PadovaAdapter` for future approved drop-in.
- Red-light (`quarantine_eval/`): Marquette NFP (`FedCycleData071012.csv`,
  CC BY-NC-ND 4.0) and pluggable `McPhasesAdapter` (PhysioNet Credentialed DUA).
  Quarantine datasets MUST NEVER enter `processed/` training, validation, or
  calibration splits.

Implements all 6 schema cleaning rules from `06_training_data_synth.md` §1.2.
"""

from __future__ import annotations

import hashlib
import json
import math
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from periodiq_ml.data.point_in_time import is_anomalous_causal

# Official verified endpoints & checksums
UTAH_RECORD_ID = "3zhb1-48n69"
UTAH_DOI = "10.7278/S50d-4gxs-s4hj"
UTAH_CSV_URL = (
    "https://hive.utah.edu/api/records/3zhb1-48n69/files/CrMcyclelength_share.csv/content"
)
UTAH_README_URL = (
    "https://hive.utah.edu/api/records/3zhb1-48n69/files/Najmabadi_README20230824.txt/content"
)
UTAH_EXPECTED_MD5 = "9fbde613a3bbe1799ddaebd2a192ecf8"
UTAH_EXPECTED_BYTES = 106269
UTAH_LICENSE_SPDX = "CC-BY-NC-3.0"

MARQUETTE_LANDING_URL = "https://epublications.marquette.edu/data_nfp/7/"
MARQUETTE_LICENSE_SPDX = "CC-BY-NC-ND-4.0"

# Hard forbidden columns (leakage, missing in client, or sensor/hormone columns)
FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        "MeanCycleLength",
        "MeanMensesLength",
        "mean_cycle_length",
        "mean_menses_length",
        "Height",
        "height",
        "height_cm",
        "height_in",
        "height_m",
        "BMI",
        "bmi",
        "LengthofLutealPhase",
        "EstimatedDayofOvulation",
        "BBT",
        "bbt",
        "LH",
        "lh",
        "E3G",
        "e3g",
        "PdG",
        "pdg",
        "mucus",
        "cervical_mucus",
        "CGM",
        "glucose",
        "hrv",
        "skin_temp",
        "wrist_temp",
        "sleep_minutes",
        "intercourse",
        "latent_follicular_days",
        "latent_luteal_days",
        "latent_bmi",
        "latent_height_m",
        "latent_is_pcos",
        "latent_skip_c",
    }
)

QUARANTINE_COHORTS: frozenset[str] = frozenset({"marquette_nfp", "mcphases", "biocycle"})

ALLOWED_CYCLE_COLUMNS: tuple[str, ...] = (
    "global_subject_id",
    "cohort_id",
    "run_id",
    "cycle_idx_in_run",
    "cycle_number_raw",
    "period_start",
    "period_end",
    "cycle_length",
    "period_days",
    "is_anomalous_raw",
    "is_anomalous_causal",
    "age_at_entry",
    "age_missing",
    "weight_kg",
    "weight_missing",
    "is_synthetic",
    "provenance_tier",
    "conception_cycle",
    "right_censored",
    "has_daily_history",
    "menses_checkin_rate",
    "g5_period_days_anomaly",
)


class CleanRoomViolationError(RuntimeError):
    """Raised when quarantine data or forbidden columns cross into clean-room output."""


class ManualDownloadRequiredError(RuntimeError):
    """Raised when a remote dataset requires manual browser download (e.g. Cloudflare/DUA)."""


@dataclass(frozen=True)
class ProvenanceEntry:
    cohort_id: str
    filename: str
    local_path: str
    source_url: str
    doi: str
    license_spdx: str
    provenance_tier: str  # "cleanroom_allowed" | "quarantine_eval_only"
    size_bytes: int
    sha256: str
    md5: str
    downloaded_at_utc: str
    verified: bool
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_file_hashes(path: Path) -> tuple[str, str, int]:
    """Return (sha256_hex, md5_hex, size_bytes) for a file."""
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    total = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            sha.update(chunk)
            md5.update(chunk)
            total += len(chunk)
    return sha.hexdigest(), md5.hexdigest(), total


def _download_file(url: str, dest: Path, timeout: float = 45.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "PeriodIQ-ML-CleanRoom-ETL/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        content = resp.read()
    if b"__cf_chl_opt" in content[:4096] or b"Just a moment..." in content[:1024]:
        raise ManualDownloadRequiredError(
            f"Remote host returned a bot/browser challenge for {url}. "
            "Automated bypass is strictly prohibited; download manually in a browser."
        )
    dest.write_bytes(content)


def parse_utah_date(raw: Any) -> date | None:
    """Century-aware parser for Utah Creighton `M/D/YY` dates.

    Rule 6: years 90..99 map to 1990..1999; 00..25 map to 2000..2025.
    """
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    s = str(raw).strip()
    if not s:
        return None
    parts = s.split("/")
    if len(parts) != 3:
        # Try ISO fallback
        try:
            return date.fromisoformat(s[:10])
        except ValueError:
            return None
    month, day, yr = int(parts[0]), int(parts[1]), int(parts[2])
    if yr < 100:
        year = 1900 + yr if yr >= 90 else 2000 + yr
    else:
        year = yr
    return date(year, month, day)


def segment_bleeding_episodes(
    daily_flow_1_to_10: np.ndarray,
    flow_threshold: float = 2.0,
    max_gap_days: int = 1,
    min_pre_quiet_days: int = 2,
    max_period_days: int = 10,
) -> list[tuple[int, int, int, bool]]:
    """Rule 1: Li et al. (2020) bleeding episode segmentation.

    Returns list of `(start_idx, end_idx_inclusive, period_days, g5_anomaly)`.
    - Only bleeding above spotting (`flow >= flow_threshold`) counts.
    - Gaps of `<= max_gap_days` inside an episode are merged.
    - Requires at least `min_pre_quiet_days` of quiet/spotting before onset
      (except when starting at index >= 0 where pre-buffer is respected for
      subsequent episodes).
    - Caps valid period length at `max_period_days` (G5: > 10 flagged).
    """
    n = len(daily_flow_1_to_10)
    is_bleed = np.where(
        np.isfinite(daily_flow_1_to_10),
        daily_flow_1_to_10 >= flow_threshold,
        False,
    )
    raw_runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not is_bleed[i]:
            i += 1
            continue
        start = i
        end = i
        while True:
            j = end + 1
            while j < n and is_bleed[j]:
                end = j
                j += 1
            # Peek across short gap <= max_gap_days
            gap = 0
            k = end + 1
            while k < n and not is_bleed[k] and gap <= max_gap_days:
                gap += 1
                k += 1
            if gap <= max_gap_days and k < n and is_bleed[k]:
                end = k
                continue
            break
        raw_runs.append((start, end))
        i = end + 1

    episodes: list[tuple[int, int, int, bool]] = []
    for start, end in raw_runs:
        if episodes:
            prev_end = episodes[-1][1]
            if (start - prev_end - 1) < min_pre_quiet_days:
                continue
        length = end - start + 1
        if length < 2:
            continue
        g5_anom = length > max_period_days
        episodes.append((start, end, min(length, max_period_days), g5_anom))
    return episodes


def assert_clean_schema(
    df: pd.DataFrame,
    *,
    allow_quarantine: bool = False,
) -> None:
    """Enforce Rule 6 strict allowlist schema and G-A1 clean-room isolation."""
    bad_cols = sorted(set(df.columns).intersection(FORBIDDEN_COLUMNS))
    if bad_cols:
        raise CleanRoomViolationError(f"Forbidden columns present: {bad_cols}")

    if not allow_quarantine and "cohort_id" in df.columns:
        found = sorted(set(df["cohort_id"].dropna().astype(str)).intersection(QUARANTINE_COHORTS))
        if found:
            raise CleanRoomViolationError(
                f"Quarantine cohort(s) detected in clean-room pipeline: {found}"
            )

    if not allow_quarantine and "provenance_tier" in df.columns:
        bad_tiers = sorted(
            {t for t in df["provenance_tier"].dropna().astype(str) if t != "cleanroom_allowed"}
        )
        if bad_tiers:
            raise CleanRoomViolationError(
                f"Non-clean-room provenance tier(s) detected: {bad_tiers}"
            )


def _attach_causal_anomalies(df: pd.DataFrame, threshold_days: float = 14.0) -> pd.DataFrame:
    """Compute `is_anomalous_causal` strictly from prior completed cycles in same run."""
    df = df.sort_values(["global_subject_id", "run_id", "cycle_idx_in_run"]).copy()
    flags = np.zeros(len(df), dtype=bool)
    past_by_run: dict[tuple[str, str], list[float]] = {}

    for pos, row in enumerate(df.itertuples(index=False)):
        key = (str(row.global_subject_id), str(row.run_id))
        past = past_by_run.setdefault(key, [])
        cl = row.cycle_length
        if cl is not None and not pd.isna(cl) and np.isfinite(float(cl)):
            val = float(cl)
            flags[pos] = is_anomalous_causal(val, past, threshold_days=threshold_days)
            if 7.0 <= val <= 90.0:
                past.append(val)
        else:
            flags[pos] = False

    df["is_anomalous_causal"] = flags
    return df


def _enforce_physical_bounds(df: pd.DataFrame) -> pd.DataFrame:
    """Rule 6: enforce age in [12, 60], weight_kg in [30, 180], period_days in [2, 10]."""
    out = df.copy()
    if "age_at_entry" in out.columns:
        age = pd.to_numeric(out["age_at_entry"], errors="coerce")
        age = age.where((age >= 12.0) & (age <= 60.0), np.nan)
        out["age_at_entry"] = age
        out["age_missing"] = age.isna().astype(np.int8)

    if "weight_kg" in out.columns:
        wt = pd.to_numeric(out["weight_kg"], errors="coerce")
        wt = wt.where((wt >= 30.0) & (wt <= 180.0), np.nan)
        out["weight_kg"] = wt
        out["weight_missing"] = wt.isna().astype(np.int8)

    if "period_days" in out.columns:
        pd_col = pd.to_numeric(out["period_days"], errors="coerce")
        # Rule 2: 0 means missing, never zero-fill
        pd_col = pd_col.where(pd_col > 0, np.nan)
        g5 = pd_col > 10
        out["g5_period_days_anomaly"] = out.get(
            "g5_period_days_anomaly", pd.Series(False, index=out.index)
        ).fillna(False).astype(bool) | g5.fillna(False)
        pd_col = pd_col.where((pd_col >= 2) & (pd_col <= 10), np.nan)
        # Rule 3: period_end == None => period_days == None
        if "period_end" in out.columns:
            pd_col = pd_col.where(out["period_end"].notna(), np.nan)
        out["period_days"] = pd_col

    if "cycle_length" in out.columns:
        cl = pd.to_numeric(out["cycle_length"], errors="coerce")
        # Rule 4: hard G1 bounds [7, 90]; out-of-range excluded from regular target
        cl = cl.where((cl >= 7.0) & (cl <= 90.0), np.nan)
        out["cycle_length"] = cl

    return out


def download_utah_creighton(
    raw_dir: Path,
    *,
    force: bool = False,
    timeout: float = 45.0,
) -> ProvenanceEntry:
    """Download and verify Utah Creighton `CrMcyclelength_share.csv` into `raw_cleanroom/`."""
    target_dir = raw_dir / "utah_creighton"
    csv_path = target_dir / "CrMcyclelength_share.csv"
    readme_path = target_dir / "Najmabadi_README20230824.txt"

    if force or not csv_path.exists():
        _download_file(UTAH_CSV_URL, csv_path, timeout=timeout)
    if force or not readme_path.exists():
        try:
            _download_file(UTAH_README_URL, readme_path, timeout=timeout)
        except Exception:
            pass

    sha256_hex, md5_hex, size_bytes = compute_file_hashes(csv_path)
    if md5_hex != UTAH_EXPECTED_MD5 or size_bytes != UTAH_EXPECTED_BYTES:
        raise ValueError(
            f"Utah Creighton checksum mismatch: got size={size_bytes} md5={md5_hex}, "
            f"expected size={UTAH_EXPECTED_BYTES} md5={UTAH_EXPECTED_MD5}"
        )

    return ProvenanceEntry(
        cohort_id="utah_creighton",
        filename=csv_path.name,
        local_path=str(csv_path.resolve()),
        source_url=UTAH_CSV_URL,
        doi=UTAH_DOI,
        license_spdx=UTAH_LICENSE_SPDX,
        provenance_tier="cleanroom_allowed",
        size_bytes=size_bytes,
        sha256=sha256_hex,
        md5=md5_hex,
        downloaded_at_utc=datetime.now(timezone.utc).isoformat(),
        verified=True,
        notes=(
            "Verified live Hive API record-level license is cc-by-nc-3.0 "
            "(compatible with PolyForm Noncommercial 1.0.0). "
            "Do NOT mix separate CEIBA 2025 export (S5d-3xdq-sq8h) across Train/Test."
        ),
    )


class CohortAdapter(ABC):
    """Base interface for clean-room and quarantine cohort adapters."""

    cohort_id: str
    provenance_tier: str  # "cleanroom_allowed" | "quarantine_eval_only"

    @abstractmethod
    def load_and_clean(self, path: Path) -> pd.DataFrame:
        """Load raw cohort data and apply all 6 cleaning rules."""


class UtahCreightonAdapter(CohortAdapter):
    """Clean-room adapter for Utah Creighton `CrMcyclelength_share.csv`."""

    cohort_id = "utah_creighton"
    provenance_tier = "cleanroom_allowed"

    def load_and_clean(self, path: Path) -> pd.DataFrame:
        # Handle UTF-8 BOM cleanly
        raw = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        required_cols = {
            "new_id",
            "age",
            "cycle_number",
            "cycle_start_date",
            "cycle_end_date",
            "cycle_length",
            "conception_cycle",
        }
        missing = required_cols - set(raw.columns)
        if missing:
            raise ValueError(f"Utah CSV missing expected columns: {sorted(missing)}")

        # Guard against CEIBA duplicate table being fed in mistakenly
        if "ceiba_id" in raw.columns or "woman_id" in raw.columns:
            raise CleanRoomViolationError(
                "Detected CEIBA-specific columns; do not mix CEIBA duplicate with CrMcyclelength_share.csv."
            )

        rows: list[dict[str, Any]] = []
        raw = raw.assign(
            subj_clean=raw["new_id"].str.strip(),
            cnum_clean=pd.to_numeric(raw["cycle_number"].str.strip(), errors="coerce"),
        ).sort_values(["subj_clean", "cnum_clean"], kind="mergesort")

        for subj, grp in raw.groupby("subj_clean", sort=True):
            global_sid = f"utah_{subj}"
            run_num = 0
            idx_in_run = 0
            prev_cnum: int | None = None
            prev_end: date | None = None
            terminated_by_conception = False

            for rec in grp.itertuples(index=False):
                start_dt = parse_utah_date(rec.cycle_start_date)
                if start_dt is None:
                    continue
                cnum = int(rec.cnum_clean) if np.isfinite(rec.cnum_clean) else None
                age_val = pd.to_numeric(str(rec.age).strip(), errors="coerce")
                conception = str(rec.conception_cycle).strip().lower() in {"yes", "1", "true"}

                raw_cl = pd.to_numeric(str(rec.cycle_length).strip(), errors="coerce")
                end_dt_raw = parse_utah_date(rec.cycle_end_date)

                # Rule 3d: split run on cycle_number jump, >90d gap, or after conception
                need_new_run = False
                if prev_cnum is None:
                    need_new_run = False
                elif terminated_by_conception:
                    need_new_run = True
                elif cnum is not None and cnum != prev_cnum + 1:
                    need_new_run = True
                elif prev_end is not None and (start_dt - prev_end).days > 1:
                    need_new_run = True

                if need_new_run:
                    run_num += 1
                    idx_in_run = 0
                    terminated_by_conception = False

                # Check gap > 90d relative to raw length
                cl_val: float | None
                if conception:
                    # Rule 3c: conception cycle closes previous cycle, emits NaN cycle_length
                    cl_val = np.nan
                    terminated_by_conception = True
                elif pd.notna(raw_cl) and 7.0 <= float(raw_cl) <= 90.0:
                    cl_val = float(raw_cl)
                else:
                    # Out of [7, 90] (e.g., >90d gap) -> do not emit invalid supervised target
                    cl_val = np.nan
                    if pd.notna(raw_cl) and float(raw_cl) > 90.0:
                        terminated_by_conception = False
                        # Mark next cycle to start a fresh run
                        prev_cnum = -999
                        prev_end = end_dt_raw
                        rows.append(
                            {
                                "global_subject_id": global_sid,
                                "cohort_id": self.cohort_id,
                                "run_id": f"{global_sid}_r{run_num}",
                                "cycle_idx_in_run": idx_in_run,
                                "cycle_number_raw": cnum,
                                "period_start": start_dt,
                                "period_end": pd.NaT,
                                "cycle_length": np.nan,
                                "period_days": np.nan,
                                "is_anomalous_raw": False,
                                "is_anomalous_causal": False,
                                "age_at_entry": float(age_val) if pd.notna(age_val) else np.nan,
                                "age_missing": int(pd.isna(age_val)),
                                "weight_kg": np.nan,
                                "weight_missing": 1,
                                "is_synthetic": False,
                                "provenance_tier": self.provenance_tier,
                                "conception_cycle": False,
                                "right_censored": True,
                                "has_daily_history": 0,
                                "menses_checkin_rate": np.nan,
                                "g5_period_days_anomaly": False,
                            }
                        )
                        run_num += 1
                        idx_in_run = 0
                        continue

                rows.append(
                    {
                        "global_subject_id": global_sid,
                        "cohort_id": self.cohort_id,
                        "run_id": f"{global_sid}_r{run_num}",
                        "cycle_idx_in_run": idx_in_run,
                        "cycle_number_raw": cnum,
                        "period_start": start_dt,
                        "period_end": pd.NaT,  # Utah CSV has no bleeding end date
                        "cycle_length": cl_val,
                        "period_days": np.nan,
                        "is_anomalous_raw": False,
                        "is_anomalous_causal": False,
                        "age_at_entry": float(age_val) if pd.notna(age_val) else np.nan,
                        "age_missing": int(pd.isna(age_val)),
                        "weight_kg": np.nan,
                        "weight_missing": 1,
                        "is_synthetic": False,
                        "provenance_tier": self.provenance_tier,
                        "conception_cycle": conception,
                        "right_censored": bool(conception or pd.isna(cl_val)),
                        "has_daily_history": 0,
                        "menses_checkin_rate": np.nan,
                        "g5_period_days_anomaly": False,
                    }
                )
                prev_cnum = cnum
                prev_end = end_dt_raw
                idx_in_run += 1

        df = pd.DataFrame(rows, columns=list(ALLOWED_CYCLE_COLUMNS))
        df = _enforce_physical_bounds(df)
        df = _attach_causal_anomalies(df)
        assert_clean_schema(df, allow_quarantine=False)
        return df


class MarquetteAdapter(CohortAdapter):
    """QUARANTINE-ONLY adapter for Marquette NFP `FedCycleData071012.csv`.

    - Strips `MeanCycleLength`, `MeanMensesLength`, `Height`, `BMI` immediately at load time.
    - Converts `" "` blank strings to NaN before numeric coercion.
    - Checks `Weight` lbs -> kg median heuristic (`110..170 -> * 0.45359237`).
    - Segregates hormonal / postpartum / breastfeeding / miscarriage transition segments
      into a separate stress-test DataFrame.
    - NEVER permitted inside `processed/` training/val/cal splits.
    """

    cohort_id = "marquette_nfp"
    provenance_tier = "quarantine_eval_only"

    _DROP_IMMEDIATELY = (
        "MeanCycleLength",
        "MeanMensesLength",
        "Height",
        "BMI",
        "LengthofLutealPhase",
        "EstimatedDayofOvulation",
    )
    _MENSES_COLS = (
        "MensesScoreDayOne",
        "MensesScoreDayTwo",
        "MensesScoreDayThree",
        "MensesScoreDayFour",
        "MensesScoreDayFive",
        "MensesScoreDaySix",
        "MensesScoreDaySeven",
        "MensesScoreDayEight",
        "MensesScoreDayNine",
        "MensesScoreDayTen",
        "MensesScoreDayEleven",
        "MensesScoreDayTwelve",
        "MensesScoreDayThirteen",
        "MensesScoreDayFourteen",
        "MensesScoreDayFifteen",
    )
    _FLOW_MIDPOINT_MAP = {1.0: 2.5, 2.0: 5.5, 3.0: 8.5}

    def load_and_clean(self, path: Path) -> pd.DataFrame:
        clean_df, _ = self.load_and_segregate(path)
        return clean_df

    def load_and_segregate(self, path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return `(natural_cycles_df, transition_stress_df)` strictly tagged quarantine."""
        if not path.exists():
            raise ManualDownloadRequiredError(
                f"Marquette NFP file not found at {path}. "
                f"Download FedCycleData071012.csv manually via browser from {MARQUETTE_LANDING_URL} "
                f"(CC BY-NC-ND 4.0) and save strictly to coding/data/quarantine_eval/FedCycleData071012.csv. "
                "The remote host enforces a Cloudflare browser check; automated bypass is forbidden."
            )

        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
        # Immediately strip forbidden / leakage columns at load time
        drop_cols = [c for c in self._DROP_IMMEDIATELY if c in raw.columns]
        raw = raw.drop(columns=drop_cols)

        # Clean single-space " " missing markers
        for col in raw.columns:
            raw[col] = raw[col].astype(str).str.strip()
            raw[col] = raw[col].replace({"": np.nan, "NA": np.nan, "nan": np.nan})

        # Unit heuristic check on Weight (lbs -> kg if median in [110, 170])
        if "Weight" in raw.columns:
            wt_num = pd.to_numeric(raw["Weight"], errors="coerce")
            med_wt = float(wt_num.median()) if wt_num.notna().any() else np.nan
            if np.isfinite(med_wt) and 110.0 <= med_wt <= 170.0:
                wt_num = wt_num * 0.45359237
        else:
            wt_num = pd.Series(np.nan, index=raw.index)
        raw["_weight_kg"] = wt_num

        # Identify transition / hormonal / postpartum / breastfeeding rows
        is_transition = pd.Series(False, index=raw.index)
        if "ReproductiveCategory" in raw.columns:
            repro = pd.to_numeric(raw["ReproductiveCategory"], errors="coerce")
            is_transition = is_transition | (repro.notna() & (repro != 0))
        for col in raw.columns:
            if "breastfeed" in col.lower():
                bf = pd.to_numeric(raw[col], errors="coerce")
                is_transition = is_transition | (bf.notna() & (bf > 0))
        raw["_is_transition"] = is_transition

        def _convert_subset(sub: pd.DataFrame) -> pd.DataFrame:
            rows: list[dict[str, Any]] = []
            if sub.empty:
                return pd.DataFrame(columns=list(ALLOWED_CYCLE_COLUMNS))
            sub = sub.copy()
            sub["_cnum"] = pd.to_numeric(sub.get("CycleNumber", np.nan), errors="coerce")
            sub = sub.sort_values(["ClientID", "_cnum"], kind="mergesort")

            # Marquette has no absolute calendar dates; assign synthetic relative anchor per subject
            anchor_base = date(2000, 1, 1)
            for client_id, grp in sub.groupby("ClientID", sort=True):
                global_sid = f"marq_{client_id}"
                run_num = 0
                idx_in_run = 0
                prev_cnum: int | None = None
                cur_date = anchor_base

                for rec in grp.to_dict("records"):
                    cnum = int(rec["_cnum"]) if pd.notna(rec["_cnum"]) else None
                    if prev_cnum is not None and (cnum is None or cnum != prev_cnum + 1):
                        run_num += 1
                        idx_in_run = 0
                        cur_date = cur_date + timedelta(days=120)

                    cl = pd.to_numeric(rec.get("LengthofCycle"), errors="coerce")
                    pd_raw = pd.to_numeric(rec.get("LengthofMenses"), errors="coerce")
                    age_v = pd.to_numeric(rec.get("Age"), errors="coerce")
                    wt_v = rec.get("_weight_kg", np.nan)
                    unusual = pd.to_numeric(rec.get("UnusualBleeding"), errors="coerce")

                    # Check MensesScoreDayOne..Fifteen presence for daily history flag
                    m_scores = [
                        self._FLOW_MIDPOINT_MAP.get(float(rec[c]), np.nan)
                        for c in self._MENSES_COLS
                        if c in rec and pd.notna(rec[c]) and float(rec[c]) in self._FLOW_MIDPOINT_MAP
                    ]
                    has_daily = int(len(m_scores) > 0)
                    p_days = int(pd_raw) if (pd.notna(pd_raw) and pd_raw > 0) else np.nan
                    p_end = (
                        cur_date + timedelta(days=min(int(p_days), 10) - 1)
                        if pd.notna(p_days) and int(p_days) >= 2
                        else pd.NaT
                    )
                    cl_val = float(cl) if (pd.notna(cl) and 7.0 <= float(cl) <= 90.0) else np.nan

                    rows.append(
                        {
                            "global_subject_id": global_sid,
                            "cohort_id": self.cohort_id,
                            "run_id": f"{global_sid}_r{run_num}",
                            "cycle_idx_in_run": idx_in_run,
                            "cycle_number_raw": cnum,
                            "period_start": cur_date,
                            "period_end": p_end,
                            "cycle_length": cl_val,
                            "period_days": p_days,
                            "is_anomalous_raw": bool(pd.notna(unusual) and unusual > 0),
                            "is_anomalous_causal": False,
                            "age_at_entry": float(age_v) if pd.notna(age_v) else np.nan,
                            "age_missing": int(pd.isna(age_v)),
                            "weight_kg": float(wt_v) if pd.notna(wt_v) else np.nan,
                            "weight_missing": int(pd.isna(wt_v)),
                            "is_synthetic": False,
                            "provenance_tier": self.provenance_tier,
                            "conception_cycle": False,
                            "right_censored": bool(pd.isna(cl_val)),
                            "has_daily_history": has_daily,
                            "menses_checkin_rate": 1.0 if has_daily else np.nan,
                            "g5_period_days_anomaly": bool(pd.notna(pd_raw) and pd_raw > 10),
                        }
                    )
                    step = int(round(cl_val)) if pd.notna(cl_val) else 30
                    cur_date = cur_date + timedelta(days=step)
                    prev_cnum = cnum
                    idx_in_run += 1

            out = pd.DataFrame(rows, columns=list(ALLOWED_CYCLE_COLUMNS))
            out = _enforce_physical_bounds(out)
            out = _attach_causal_anomalies(out)
            assert_clean_schema(out, allow_quarantine=True)
            return out

        natural_df = _convert_subset(raw.loc[~raw["_is_transition"]])
        transition_df = _convert_subset(raw.loc[raw["_is_transition"]])
        return natural_df, transition_df


class PadovaAdapter(CohortAdapter):
    """Pluggable clean-room adapter for Padova European Menstrual Cycle Dataset.

    Ready for drop-in when institutional approval & signed agreement allow use.
    Handles `0 -> NaN` missing `periodDays`, age bucket midpoints, and pregnancy
    right-censoring while dropping BBT/mucus/sensor columns at load time.
    """

    cohort_id = "padova_eu"
    provenance_tier = "cleanroom_allowed"

    def load_and_clean(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(
                f"Padova dataset not present at {path}. "
                "Requires institutional access agreement (datarepository.stat.unipd.it)."
            )
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
        keep_map = {
            "id": "subject_id",
            "ID": "subject_id",
            "woman_id": "subject_id",
            "cycle_number": "cycle_number",
            "Cycle": "cycle_number",
            "period_start": "period_start",
            "cycle_length": "cycle_length",
            "Length": "cycle_length",
            "period_days": "period_days",
            "Bleed": "period_days",
            "age": "age",
            "Age": "age",
            "conception": "conception",
            "Pregnant": "conception",
        }
        renamed = {k: v for k, v in keep_map.items() if k in raw.columns}
        sub = raw[list(renamed.keys())].rename(columns=renamed)
        if "subject_id" not in sub.columns or "cycle_length" not in sub.columns:
            raise ValueError(
                f"Padova CSV missing required columns after mapping: got {list(sub.columns)}"
            )

        rows: list[dict[str, Any]] = []
        anchor = date(1995, 1, 1)
        for sid, grp in sub.groupby("subject_id", sort=True):
            global_sid = f"padova_{sid}"
            cur_date = anchor
            run_num = 0
            idx_in_run = 0
            for rec in grp.to_dict("records"):
                cl = pd.to_numeric(rec.get("cycle_length"), errors="coerce")
                # Padova Billings rule: 0 == missing periodDays
                pd_raw = pd.to_numeric(rec.get("period_days"), errors="coerce")
                p_days = float(pd_raw) if (pd.notna(pd_raw) and pd_raw > 0) else np.nan
                age_v = pd.to_numeric(rec.get("age"), errors="coerce")
                conc = str(rec.get("conception", "")).strip().lower() in {"1", "yes", "true"}
                p_start_raw = rec.get("period_start")
                p_start = parse_utah_date(p_start_raw) if p_start_raw else cur_date
                cl_val = (
                    np.nan
                    if conc
                    else (float(cl) if pd.notna(cl) and 7.0 <= float(cl) <= 90.0 else np.nan)
                )
                p_end = (
                    p_start + timedelta(days=min(int(p_days), 10) - 1)
                    if pd.notna(p_days) and int(p_days) >= 2
                    else pd.NaT
                )
                rows.append(
                    {
                        "global_subject_id": global_sid,
                        "cohort_id": self.cohort_id,
                        "run_id": f"{global_sid}_r{run_num}",
                        "cycle_idx_in_run": idx_in_run,
                        "cycle_number_raw": pd.to_numeric(rec.get("cycle_number"), errors="coerce"),
                        "period_start": p_start,
                        "period_end": p_end,
                        "cycle_length": cl_val,
                        "period_days": p_days,
                        "is_anomalous_raw": False,
                        "is_anomalous_causal": False,
                        "age_at_entry": float(age_v) if pd.notna(age_v) else np.nan,
                        "age_missing": int(pd.isna(age_v)),
                        "weight_kg": np.nan,
                        "weight_missing": 1,
                        "is_synthetic": False,
                        "provenance_tier": self.provenance_tier,
                        "conception_cycle": conc,
                        "right_censored": bool(conc or pd.isna(cl_val)),
                        "has_daily_history": 0,
                        "menses_checkin_rate": np.nan,
                        "g5_period_days_anomaly": bool(pd.notna(pd_raw) and pd_raw > 10),
                    }
                )
                if conc:
                    run_num += 1
                    idx_in_run = 0
                else:
                    idx_in_run += 1
                cur_date = p_start + timedelta(days=int(round(cl_val)) if pd.notna(cl_val) else 29)

        df = pd.DataFrame(rows, columns=list(ALLOWED_CYCLE_COLUMNS))
        df = _enforce_physical_bounds(df)
        df = _attach_causal_anomalies(df)
        assert_clean_schema(df, allow_quarantine=False)
        return df


class McPhasesAdapter(CohortAdapter):
    """QUARANTINE-ONLY pluggable adapter for PhysioNet mcPHASES (DUA 1.5.0).

    Reads ONLY the 3 PeriodIQ-compatible tables (`demographic`, `height_and_weight`
    with height dropped immediately, and `hormones_and_selfreport.csv` keeping only
    flow/cramps/mood_swings/stress — ignoring all 20 Fitbit/Dexcom/Mira tables).
    Interval 2 symptom data is masked (99.4% absent per specification).
    """

    cohort_id = "mcphases"
    provenance_tier = "quarantine_eval_only"

    _FLOW_LABELS = (
        "not at all",
        "spotting",
        "very light",
        "light",
        "moderate",
        "somewhat heavy",
        "heavy",
        "very heavy",
    )

    def load_and_clean(self, path: Path) -> pd.DataFrame:
        cycles_df, _ = self.load_tables(path)
        return cycles_df

    def load_tables(self, root_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return `(cycles_df, daily_df)` strictly tagged quarantine."""
        selfreport_path = root_dir / "hormones_and_selfreport.csv"
        if not selfreport_path.exists():
            raise FileNotFoundError(
                f"mcPHASES directory {root_dir} missing hormones_and_selfreport.csv. "
                "Requires PhysioNet Credentialed Health Data DUA 1.5.0; quarantine only."
            )
        demo_path = root_dir / "demographic.csv"
        hw_path = root_dir / "height_and_weight.csv"

        sr = pd.read_csv(selfreport_path, low_memory=False)
        # Keep strictly non-hormone, non-sensor columns
        keep_cols = [
            c
            for c in ("id", "day_in_study", "study_interval", "flow_volume", "cramps", "mood_swings", "stress")
            if c in sr.columns
        ]
        sr = sr[keep_cols].copy()

        ages: dict[str, float] = {}
        if demo_path.exists():
            demo = pd.read_csv(demo_path)
            if "id" in demo.columns and "year_of_birth" in demo.columns:
                yob = pd.to_numeric(demo["year_of_birth"], errors="coerce")
                for sid, y in zip(demo["id"].astype(str), yob):
                    if np.isfinite(y):
                        ages[sid] = float(2022 - y)

        weights: dict[str, float] = {}
        if hw_path.exists():
            hw = pd.read_csv(hw_path)
            # Immediately drop height columns
            hw = hw.drop(columns=[c for c in hw.columns if "height" in c.lower() or "bmi" in c.lower()])
            w_col = next((c for c in hw.columns if "weight" in c.lower()), None)
            if "id" in hw.columns and w_col is not None:
                w_num = pd.to_numeric(hw[w_col], errors="coerce")
                for sid, w in zip(hw["id"].astype(str), w_num):
                    if np.isfinite(w) and 30.0 <= w <= 180.0:
                        weights[sid] = float(w)

        def _map_flow(val: Any) -> float:
            if pd.isna(val):
                return np.nan
            if isinstance(val, (int, float, np.number)):
                v = float(val)
                if v <= 0:
                    return np.nan
                return float(np.clip(1.0 + 9.0 * (v - 1.0) / 6.0, 1.0, 10.0))
            s = str(val).strip().lower()
            if s in self._FLOW_LABELS:
                idx = self._FLOW_LABELS.index(s)
                if idx == 0:
                    return np.nan
                return float(1.0 + 9.0 * (idx - 1) / 6.0)
            return np.nan

        # Adaptive cramps mapping (handles both 5-level and 6-level Likert scales)
        cramps_vals = sr["cramps"].dropna().astype(str).str.strip().str.lower().unique() if "cramps" in sr.columns else []
        n_pos_cramps = max(1, len([v for v in cramps_vals if v not in {"", "0", "none", "not at all"}]))

        def _map_cramps(val: Any) -> tuple[bool, float]:
            if pd.isna(val):
                return False, np.nan
            s = str(val).strip().lower()
            if s in {"", "0", "none", "not at all"}:
                return False, np.nan
            num = pd.to_numeric(s, errors="coerce")
            if pd.notna(num):
                if num <= 0:
                    return False, np.nan
                return True, float(np.clip(2.0 + 8.0 * (num - 1.0) / max(1.0, n_pos_cramps - 1.0), 2.0, 10.0))
            return True, 5.0

        def _map_neg_to_mood(val: Any) -> float:
            num = pd.to_numeric(val, errors="coerce")
            if pd.isna(num):
                return np.nan
            # Invert negative symptom severity -> positive mood (1..10)
            return float(np.clip(10.0 - 1.5 * float(num), 1.0, 10.0))

        cycle_rows: list[dict[str, Any]] = []
        daily_rows: list[dict[str, Any]] = []
        base_date = date(2022, 1, 1)

        for sid, grp in sr.groupby("id", sort=True):
            sid_s = str(sid)
            global_sid = f"mcphases_{sid_s}"
            grp = grp.sort_values("day_in_study").copy()
            # Filter Interval 2 symptoms (99.4% absent per specification)
            is_int1 = (
                grp["study_interval"].astype(str).str.contains("1")
                if "study_interval" in grp.columns
                else pd.Series(True, index=grp.index)
            )
            flows = np.array([_map_flow(v) for v in grp.get("flow_volume", pd.Series(np.nan, index=grp.index))])
            days = pd.to_numeric(grp["day_in_study"], errors="coerce").to_numpy()
            episodes = segment_bleeding_episodes(flows, flow_threshold=2.0)

            # Drop left-truncated leading days before first bleeding onset
            for ep_i, (s_idx, e_idx, p_days, g5) in enumerate(episodes):
                start_day = int(days[s_idx]) if np.isfinite(days[s_idx]) else s_idx
                p_start = base_date + timedelta(days=start_day)
                p_end = p_start + timedelta(days=p_days - 1)
                if ep_i + 1 < len(episodes):
                    next_s_idx = episodes[ep_i + 1][0]
                    next_day = int(days[next_s_idx]) if np.isfinite(days[next_s_idx]) else next_s_idx
                    cl_val = float(next_day - start_day)
                    if not (7.0 <= cl_val <= 90.0):
                        cl_val = np.nan
                else:
                    cl_val = np.nan
                cycle_rows.append(
                    {
                        "global_subject_id": global_sid,
                        "cohort_id": self.cohort_id,
                        "run_id": f"{global_sid}_r0",
                        "cycle_idx_in_run": ep_i,
                        "cycle_number_raw": ep_i + 1,
                        "period_start": p_start,
                        "period_end": p_end,
                        "cycle_length": cl_val,
                        "period_days": float(p_days),
                        "is_anomalous_raw": False,
                        "is_anomalous_causal": False,
                        "age_at_entry": ages.get(sid_s, np.nan),
                        "age_missing": int(sid_s not in ages),
                        "weight_kg": weights.get(sid_s, np.nan),
                        "weight_missing": int(sid_s not in weights),
                        "is_synthetic": False,
                        "provenance_tier": self.provenance_tier,
                        "conception_cycle": False,
                        "right_censored": bool(pd.isna(cl_val)),
                        "has_daily_history": int(bool(is_int1.any())),
                        "menses_checkin_rate": np.nan,
                        "g5_period_days_anomaly": bool(g5),
                    }
                )

            # Daily records (Interval 1 only)
            for row_i, row in enumerate(grp.loc[is_int1].itertuples(index=False)):
                d_day = int(row.day_in_study) if pd.notna(row.day_in_study) else row_i
                fl = _map_flow(getattr(row, "flow_volume", np.nan))
                pain_p, pain_l = _map_cramps(getattr(row, "cramps", np.nan))
                mood_l = _map_neg_to_mood(getattr(row, "mood_swings", np.nan))
                if pd.isna(mood_l):
                    mood_l = _map_neg_to_mood(getattr(row, "stress", np.nan))
                daily_rows.append(
                    {
                        "global_subject_id": global_sid,
                        "record_date": base_date + timedelta(days=d_day),
                        "pain_present": pain_p,
                        "pain_level": pain_l if pain_p else np.nan,
                        "flow_level": fl,
                        "mood_level": mood_l,
                        "provenance_tier": self.provenance_tier,
                    }
                )

        cycles_df = pd.DataFrame(cycle_rows, columns=list(ALLOWED_CYCLE_COLUMNS))
        cycles_df = _enforce_physical_bounds(cycles_df)
        cycles_df = _attach_causal_anomalies(cycles_df)
        assert_clean_schema(cycles_df, allow_quarantine=True)
        daily_df = pd.DataFrame(daily_rows)
        return cycles_df, daily_df


def write_provenance_log(entries: list[ProvenanceEntry], path: Path) -> None:
    """Persist SHA-256 provenance manifest as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "entries": [e.to_dict() for e in entries],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
