# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""P0/P1 Go / No-Go Model Promotion Gate Engine (`G-A1..G-E3`).

Consumes `configs/promotion_gates.yaml` as the single source of truth,
compares every finalist candidate head-to-head against BOTH `stat_v1` AND
pure `adaptive_v2`, enforces strict tri-state honesty (`PASS` / `FAIL` / `UNVERIFIED`),
and generates:
- `coding/artifacts/promotion_report.json`
- `coding/reports/promotion_audit.md`
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from periodiq_ml.evaluation.metrics import (
    DEFAULT_BOOTSTRAP_B,
    DEFAULT_BOOTSTRAP_SEED,
    asymmetric_cost_metrics,
    evaluate_coverage_gate,
    non_randomized_pit_10bin,
    paired_cluster_bootstrap_delta,
    paired_cluster_bootstrap_rel_reduction,
    pinball_loss,
    point_metrics_array,
    quantile_crossing_rate,
    regularity_tier_from_sd,
    skiptrack_brier_score,
    stratified_point_summary,
    subject_equal_weights,
    weighted_interval_score,
    weighted_mean,
)
from periodiq_ml.evaluation.quarantine_blind import QuarantineDatasetResult
from periodiq_ml.evaluation.stress_tests import StressTestResult


@dataclass(frozen=True)
class GateCheck:
    """Single promotion gate audit result (`PASS`, `FAIL`, or `UNVERIFIED`)."""

    gate_id: str
    domain: str
    priority: str  # "P0" | "P1"
    status: str  # "PASS" | "FAIL" | "UNVERIFIED"
    summary: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "domain": self.domain,
            "priority": self.priority,
            "status": self.status,
            "summary": self.summary,
            "details": self.details,
        }


@dataclass(frozen=True)
class PromotionReport:
    """Complete Go / No-Go audit bundle across all finalists."""

    schema_version: str
    generated_at_utc: str
    eval_split: str
    n_subjects: int
    n_cycles_day1: int
    champion_candidate: str
    overall_decision: str  # "GO" | "NO-GO" | "CONDITIONAL_UNVERIFIED_EXTERNAL"
    candidates_summary: dict[str, Any]
    gates_by_candidate: dict[str, list[GateCheck]]
    stress_tests: list[StressTestResult]
    quarantine_results: list[QuarantineDatasetResult]
    auxiliary_synthetic_ood: dict[str, Any] | None = None
    multi_seed_summary: dict[str, Any] | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generated_at_utc": self.generated_at_utc,
            "eval_split": self.eval_split,
            "n_subjects": int(self.n_subjects),
            "n_cycles_day1": int(self.n_cycles_day1),
            "champion_candidate": self.champion_candidate,
            "overall_decision": self.overall_decision,
            "candidates_summary": self.candidates_summary,
            "gates_by_candidate": {
                k: [g.to_dict() for g in v] for k, v in self.gates_by_candidate.items()
            },
            "stress_tests": [s.to_dict() for s in self.stress_tests],
            "quarantine_results": [q.to_dict() for q in self.quarantine_results],
            "auxiliary_synthetic_ood": self.auxiliary_synthetic_ood,
            "multi_seed_summary": self.multi_seed_summary,
            "notes": self.notes,
        }


def _fmt_num(x: Any, digits: int = 4) -> str:
    if x is None:
        return "n/a"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(v):
        return "n/a"
    return f"{v:.{digits}f}"


def _fmt_ci(ci: Mapping[str, Any] | None, digits: int = 3) -> str:
    if not ci:
        return "n/a"
    return f"{_fmt_num(ci.get('estimate'), digits)} [{_fmt_num(ci.get('ci95_low'), digits)}, {_fmt_num(ci.get('ci95_high'), digits)}]"


def _compute_candidate_summary(
    ro_df: pd.DataFrame,
    model_name: str,
    ref_v1_day1: pd.DataFrame,
    ref_v2_day1: pd.DataFrame | None,
    ref_v1_ov: pd.DataFrame,
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    large_stratum_min_users: int = 300,
) -> dict[str, Any]:
    day1 = ro_df[(ro_df["probe_kind"] == "day1") & (ro_df["model_name"] == model_name)].copy()
    ov57 = ro_df[
        ro_df["probe_kind"].isin(["overdue_+5d", "overdue_+7d"]) & (ro_df["model_name"] == model_name)
    ].copy()

    sids = day1["global_subject_id"].tolist()
    w = subject_equal_weights(sids)
    y = day1["y_true"].to_numpy()
    p_int = day1["y_pred_int"].to_numpy()
    lo_i = day1["lower_int"].to_numpy()
    hi_i = day1["upper_int"].to_numpy()

    pm = point_metrics_array(y, p_int, sids)
    strat = stratified_point_summary(day1)
    crps_mean = float(weighted_mean(day1["crps_disc"].to_numpy(), w))

    # Pinball loss (using actual nominal quantile levels emitted per row)
    a_lo = float(day1["alpha_lo"].iloc[0]) if not day1.empty else 0.12
    a_hi = float(day1["alpha_hi"].iloc[0]) if not day1.empty else 0.08
    pb_lo = pinball_loss(y, day1["q_lo"].to_numpy(), a_lo)
    pb_med = pinball_loss(y, day1["q_med"].to_numpy(), 0.50)
    pb_hi = pinball_loss(y, day1["q_hi"].to_numpy(), 1.0 - a_hi)
    pb_tail = 0.5 * (pb_lo + pb_hi)
    pb_mean = (pb_lo + pb_med + pb_hi) / 3.0

    # WIS decomposition for the primary 80% interval
    wis = weighted_interval_score(
        y,
        day1["q_med"].to_numpy(),
        [(a_lo + a_hi, day1["q_lo"].to_numpy(), day1["q_hi"].to_numpy())],
    )

    pit = non_randomized_pit_10bin(day1["f_prev"].to_numpy(), day1["f_curr"].to_numpy(), weights=w)
    asym = asymmetric_cost_metrics(y, lo_i, hi_i, weights=w)
    cost_15_arr = asym.pop("cost_1_to_1_5_arr", np.empty(0))
    cost_20_arr = asym.pop("cost_1_to_2_0_arr", np.empty(0))

    raw_cross = float(day1["raw_crossed"].mean()) if not day1.empty else 0.0
    final_cross = float(day1["final_crossed"].mean()) if not day1.empty else 0.0
    clip_rate = float(day1["clip_applied"].mean()) if not day1.empty else 0.0

    # Dual-track coverage gates (overall + regularity strata)
    cov_gates: dict[str, Any] = {
        "overall": evaluate_coverage_gate(
            "overall", sids, y, lo_i, hi_i,
            large_stratum_min_users=large_stratum_min_users, n_boot=n_boot, seed=seed,
        ).to_dict()
    }
    reg_col = day1["sd_raw_eb"].map(regularity_tier_from_sd)
    for tier in ("regular", "moderate", "irregular"):
        sub = day1[reg_col == tier]
        if len(sub) >= 10:
            cov_gates[tier] = evaluate_coverage_gate(
                tier,
                sub["global_subject_id"].tolist(),
                sub["y_true"].to_numpy(),
                sub["lower_int"].to_numpy(),
                sub["upper_int"].to_numpy(),
                large_stratum_min_users=large_stratum_min_users,
                n_boot=n_boot,
                seed=seed,
            ).to_dict()

    # Overdue +5/+7d summary
    ov_res: dict[str, Any] = {"n_probes": int(len(ov57))}
    if not ov57.empty:
        ow = subject_equal_weights(ov57["global_subject_id"].tolist())
        ov_ae = np.abs(ov57["y_true"].to_numpy() - ov57["y_pred_int"].to_numpy())
        ov_res["mae"] = float(weighted_mean(ov_ae, ow))
        ov_res["crps_disc"] = float(weighted_mean(ov57["crps_disc"].to_numpy(), ow))
        if ov57["is_missed_true"].notna().any():
            m_b = ov57["is_missed_true"].notna()
            ov_res["skip_brier"] = float(
                skiptrack_brier_score(
                    ov57.loc[m_b, "p_missed"].to_numpy(),
                    ov57.loc[m_b, "is_missed_true"].to_numpy(),
                )
            )
        else:
            ov_res["skip_brier"] = None

    # Paired deltas vs stat_v1
    key_cols = ["global_subject_id", "run_id", "cycle_idx_in_run"]
    idx_cand = day1.set_index(key_cols)
    joined_v1 = idx_cand.join(ref_v1_day1[["y_pred_int", "crps_disc", "lower_int", "upper_int", "q_lo", "q_med", "q_hi", "alpha_lo", "alpha_hi"]], suffixes=("", "_v1"), how="inner")
    j_sids = joined_v1.index.get_level_values(0).tolist()
    j_y = joined_v1["y_true"].to_numpy()
    j_ae_c = np.abs(j_y - joined_v1["y_pred_int"].to_numpy())
    j_ae_v1 = np.abs(j_y - joined_v1["y_pred_int_v1"].to_numpy())
    j_c15_c = np.maximum(joined_v1["lower_int"].to_numpy() - j_y, 0.0) + 1.5 * np.maximum(j_y - joined_v1["upper_int"].to_numpy(), 0.0)
    j_c15_v1 = np.maximum(joined_v1["lower_int_v1"].to_numpy() - j_y, 0.0) + 1.5 * np.maximum(j_y - joined_v1["upper_int_v1"].to_numpy(), 0.0)
    j_c20_c = np.maximum(joined_v1["lower_int"].to_numpy() - j_y, 0.0) + 2.0 * np.maximum(j_y - joined_v1["upper_int"].to_numpy(), 0.0)
    j_c20_v1 = np.maximum(joined_v1["lower_int_v1"].to_numpy() - j_y, 0.0) + 2.0 * np.maximum(j_y - joined_v1["upper_int_v1"].to_numpy(), 0.0)

    # Zero-residual point baseline tail pinball comparison
    j_pb_tail_c = 0.5 * (
        pinball_loss(j_y, joined_v1["q_lo"].to_numpy(), float(joined_v1["alpha_lo"].iloc[0]))
        + pinball_loss(j_y, joined_v1["q_hi"].to_numpy(), 1.0 - float(joined_v1["alpha_hi"].iloc[0]))
    )
    j_pb_zero_v1 = 0.5 * (
        pinball_loss(j_y, joined_v1["y_pred_int_v1"].to_numpy(), float(joined_v1["alpha_lo"].iloc[0]))
        + pinball_loss(j_y, joined_v1["y_pred_int_v1"].to_numpy(), 1.0 - float(joined_v1["alpha_hi"].iloc[0]))
    )

    deltas_v1: dict[str, Any] = {
        "delta_mae": paired_cluster_bootstrap_delta(j_sids, j_ae_c, j_ae_v1, n_boot=n_boot, seed=seed).to_dict(),
        "delta_hit_pm3": paired_cluster_bootstrap_delta(
            j_sids, (j_ae_c <= 3.0).astype(float), (j_ae_v1 <= 3.0).astype(float), n_boot=n_boot, seed=seed
        ).to_dict(),
        "crps_rel_reduction": paired_cluster_bootstrap_rel_reduction(
            j_sids, joined_v1["crps_disc"].to_numpy(), joined_v1["crps_disc_v1"].to_numpy(), n_boot=n_boot, seed=seed
        ).to_dict(),
        "delta_cost_1_5": paired_cluster_bootstrap_delta(j_sids, j_c15_c, j_c15_v1, n_boot=n_boot, seed=seed).to_dict(),
        "delta_cost_2_0": paired_cluster_bootstrap_delta(j_sids, j_c20_c, j_c20_v1, n_boot=n_boot, seed=seed).to_dict(),
        "tail_pinball_rel_reduction_vs_zero_resid": paired_cluster_bootstrap_rel_reduction(
            j_sids, j_pb_tail_c, j_pb_zero_v1, n_boot=n_boot, seed=seed
        ).to_dict(),
        "by_regularity": {},
    }
    j_reg = joined_v1["sd_raw_eb"].map(regularity_tier_from_sd)
    for tier in ("regular", "moderate", "irregular"):
        m_t = (j_reg == tier).to_numpy()
        if np.sum(m_t) >= 10:
            deltas_v1["by_regularity"][tier] = paired_cluster_bootstrap_delta(
                [j_sids[i] for i in range(len(j_sids)) if m_t[i]],
                j_ae_c[m_t],
                j_ae_v1[m_t],
                n_boot=n_boot,
                seed=seed,
            ).to_dict()

    if not ov57.empty and not ref_v1_ov.empty:
        ov_k = ["global_subject_id", "run_id", "cycle_idx_in_run", "probe_kind"]
        jov = ov57.set_index(ov_k).join(ref_v1_ov[["y_pred_int", "crps_disc"]], suffixes=("", "_v1"), how="inner")
        if not jov.empty:
            o_sids = jov.index.get_level_values(0).tolist()
            o_y = jov["y_true"].to_numpy()
            ov_res["mae_rel_reduction_vs_stat_v1"] = paired_cluster_bootstrap_rel_reduction(
                o_sids,
                np.abs(o_y - jov["y_pred_int"].to_numpy()),
                np.abs(o_y - jov["y_pred_int_v1"].to_numpy()),
                n_boot=n_boot,
                seed=seed,
            ).to_dict()
            ov_res["crps_rel_reduction_vs_stat_v1"] = paired_cluster_bootstrap_rel_reduction(
                o_sids,
                jov["crps_disc"].to_numpy(),
                jov["crps_disc_v1"].to_numpy(),
                n_boot=n_boot,
                seed=seed,
            ).to_dict()

    # Paired deltas vs pure adaptive_v2
    deltas_v2: dict[str, Any] | None = None
    if ref_v2_day1 is not None and not ref_v2_day1.empty:
        jv2 = idx_cand.join(ref_v2_day1[["y_pred_int", "crps_disc", "q_lo", "q_hi", "alpha_lo", "alpha_hi"]], suffixes=("", "_v2"), how="inner")
        v2_sids = jv2.index.get_level_values(0).tolist()
        v2_y = jv2["y_true"].to_numpy()
        v2_pb_tail_c = 0.5 * (
            pinball_loss(v2_y, jv2["q_lo"].to_numpy(), float(jv2["alpha_lo"].iloc[0]))
            + pinball_loss(v2_y, jv2["q_hi"].to_numpy(), 1.0 - float(jv2["alpha_hi"].iloc[0]))
        )
        v2_pb_tail_ref = 0.5 * (
            pinball_loss(v2_y, jv2["q_lo_v2"].to_numpy(), float(jv2["alpha_lo_v2"].iloc[0]))
            + pinball_loss(v2_y, jv2["q_hi_v2"].to_numpy(), 1.0 - float(jv2["alpha_hi_v2"].iloc[0]))
        )
        deltas_v2 = {
            "delta_mae": paired_cluster_bootstrap_delta(
                v2_sids,
                np.abs(v2_y - jv2["y_pred_int"].to_numpy()),
                np.abs(v2_y - jv2["y_pred_int_v2"].to_numpy()),
                n_boot=n_boot,
                seed=seed,
            ).to_dict(),
            "delta_crps": paired_cluster_bootstrap_delta(
                v2_sids,
                jv2["crps_disc"].to_numpy(),
                jv2["crps_disc_v2"].to_numpy(),
                n_boot=n_boot,
                seed=seed,
            ).to_dict(),
            "delta_tail_pinball": paired_cluster_bootstrap_delta(
                v2_sids, v2_pb_tail_c, v2_pb_tail_ref, n_boot=n_boot, seed=seed
            ).to_dict(),
        }

    return {
        "point_day1": pm,
        "stratified_day1": strat,
        "crps_disc_day1": crps_mean,
        "pinball_mean_day1": float(weighted_mean(pb_mean, w)),
        "pinball_tail_day1": float(weighted_mean(pb_tail, w)),
        "wis_total": float(weighted_mean(wis["total"], w)),
        "wis_sharpness": float(weighted_mean(wis["sharpness"], w)),
        "wis_under": float(weighted_mean(wis["under"], w)),
        "wis_over": float(weighted_mean(wis["over"], w)),
        "pit_10bin": pit.to_dict(),
        "asymmetric_cost": asym,
        "coverage_gates": cov_gates,
        "raw_crossing_rate": raw_cross,
        "final_crossing_rate": final_cross,
        "pre_cqr_clip_rate": clip_rate,
        "overdue_plus5_plus7": ov_res,
        "paired_vs_stat_v1": deltas_v1,
        "paired_vs_adaptive_v2": deltas_v2,
    }


def _evaluate_gates_for_candidate(
    name: str,
    summary: Mapping[str, Any],
    cfg: Mapping[str, Any],
    stress_tests: Sequence[StressTestResult],
    quarantine_results: Sequence[QuarantineDatasetResult],
    *,
    compliance_meta: Mapping[str, Any] | None = None,
    latency_meta: Mapping[str, Any] | None = None,
    dart_parity_meta: Mapping[str, Any] | None = None,
    bundle_meta: Mapping[str, Any] | None = None,
) -> list[GateCheck]:
    gates_cfg = cfg["gates"]
    checks: list[GateCheck] = []

    # A. Compliance & Leakage
    if compliance_meta and "cleanroom_allowlist_pass" in compliance_meta:
        ok = bool(compliance_meta["cleanroom_allowlist_pass"])
        checks.append(GateCheck("G-A1", "compliance", "P0", "PASS" if ok else "FAIL", str(compliance_meta.get("cleanroom_note", "allowlist verified")), dict(compliance_meta)))
    else:
        checks.append(GateCheck("G-A1", "compliance", "P0", "UNVERIFIED", "no provenance compliance JSON supplied"))

    if compliance_meta and "leakage_guards_passed" in compliance_meta:
        passed_n = int(compliance_meta["leakage_guards_passed"])
        req_n = int(gates_cfg["compliance_and_leakage"]["G_A2_leakage_guards"]["required_passing_checks"])
        checks.append(GateCheck("G-A2", "compliance", "P0", "PASS" if passed_n >= req_n else "FAIL", f"{passed_n}/{req_n} leakage guards passing"))
    else:
        checks.append(GateCheck("G-A2", "compliance", "P0", "UNVERIFIED", "run pytest tests/test_leakage_guards.py and supply compliance JSON"))

    if dart_parity_meta and dart_parity_meta.get("stat_v1_golden_ok") is not None:
        ok = bool(dart_parity_meta.get("stat_v1_golden_ok")) and bool(dart_parity_meta.get("adaptive_v2_golden_ok", False))
        checks.append(GateCheck("G-A3", "compliance", "P0", "PASS" if ok else "FAIL", "golden vector parity checked", dict(dart_parity_meta)))
    else:
        checks.append(GateCheck("G-A3", "compliance", "P0", "UNVERIFIED", "Dart cross-language golden parity not yet run in this pipeline"))

    # B. Point accuracy
    b1_cfg = gates_cfg["point_accuracy"]["G_B1_overall_test_real"]
    d_mae = summary["paired_vs_stat_v1"]["delta_mae"]
    d_hit3 = summary["paired_vs_stat_v1"]["delta_hit_pm3"]
    b1_ok = (
        d_mae["estimate"] is not None
        and d_mae["estimate"] <= float(b1_cfg["max_delta_mae_days"])
        and d_mae["ci95_high"] < float(b1_cfg["bootstrap_ci95_upper_strict_lt"])
        and d_hit3["estimate"] >= float(b1_cfg["hit_rate_pm3d_min_delta"])
    )
    checks.append(GateCheck(
        "G-B1", "point_accuracy", "P0", "PASS" if b1_ok else "FAIL",
        f"ΔMAE={_fmt_ci(d_mae)} d (req <= {b1_cfg['max_delta_mae_days']}, CI95_hi < 0); Δ±3d={_fmt_num(d_hit3['estimate'], 4)}",
        {"delta_mae": d_mae, "delta_hit_pm3": d_hit3},
    ))

    b2_cfg = gates_cfg["point_accuracy"]["G_B2_stratified_non_degradation"]
    by_reg = summary["paired_vs_stat_v1"]["by_regularity"]
    b2_ok = True
    b2_parts: list[str] = []
    for tier, key in (("regular", "regular_sd_lt_3_2_ci95_upper_max"), ("moderate", "moderate_sd_3_2_to_6_0_ci95_upper_max")):
        if tier in by_reg:
            ok_t = by_reg[tier]["ci95_high"] <= float(b2_cfg[key])
            b2_ok = b2_ok and ok_t
            b2_parts.append(f"{tier}: {_fmt_ci(by_reg[tier])}")
        else:
            b2_parts.append(f"{tier}: n/a")
    checks.append(GateCheck("G-B2", "point_accuracy", "P0", "PASS" if b2_ok else "FAIL", "; ".join(b2_parts), by_reg))

    b3_cfg = gates_cfg["point_accuracy"]["G_B3_overdue_and_skiptrack"]
    ov = summary["overdue_plus5_plus7"]
    if ov.get("n_probes", 0) == 0 or "mae_rel_reduction_vs_stat_v1" not in ov:
        checks.append(GateCheck("G-B3", "point_accuracy", "P0", "UNVERIFIED", "no overdue +5/+7d at-risk probes available"))
    else:
        mae_red = ov["mae_rel_reduction_vs_stat_v1"]["estimate"]
        brier = ov.get("skip_brier")
        b3_ok = mae_red is not None and mae_red >= float(b3_cfg["overdue_plus5_plus7_mae_reduction_min"])
        brier_note = "brier=n/a (real cohort lacks latent skip count c)"
        if brier is not None:
            b3_ok = b3_ok and (brier <= float(b3_cfg["skiptrack_brier_max"]))
            brier_note = f"brier={brier:.4f} (req <= {b3_cfg['skiptrack_brier_max']})"
        checks.append(GateCheck(
            "G-B3", "point_accuracy", "P0", "PASS" if b3_ok else "FAIL",
            f"Overdue +5/+7d MAE reduction={_fmt_num(mae_red, 4)} (req >= {b3_cfg['overdue_plus5_plus7_mae_reduction_min']}); {brier_note}",
            ov,
        ))

    # C. Probabilistic calibration & psychological cost
    c1_cfg = gates_cfg["probabilistic_calibration"]["G_C1_coverage_and_non_crossing"]
    cov_gates = summary["coverage_gates"]
    final_cross = float(summary["final_crossing_rate"])
    cov_ok = all(bool(v["passed"]) for v in cov_gates.values()) and (final_cross <= float(c1_cfg["quantile_crossing_rate_max"]))
    ov_cov = cov_gates["overall"]
    checks.append(GateCheck(
        "G-C1", "calibration", "P0", "PASS" if cov_ok else "FAIL",
        f"overall cov={_fmt_num(ov_cov['coverage'], 4)} ({ov_cov['track']}, M={ov_cov['n_subjects']}, boot95=[{_fmt_num(ov_cov['boot_ci95_low'],3)},{_fmt_num(ov_cov['boot_ci95_high'],3)}]); crossing={final_cross:.4f}",
        {"coverage_gates": cov_gates, "final_crossing_rate": final_cross},
    ))

    c2_cfg = gates_cfg["probabilistic_calibration"]["G_C2_crps_and_pinball"]
    crps_red = summary["paired_vs_stat_v1"]["crps_rel_reduction"]["estimate"]
    pb_red = summary["paired_vs_stat_v1"]["tail_pinball_rel_reduction_vs_zero_resid"]["estimate"]
    c2_ok = (
        crps_red is not None and crps_red >= float(c2_cfg["day1_discrete_crps_reduction_min"])
        and pb_red is not None and pb_red >= float(c2_cfg["tail_pinball_reduction_min"])
    )
    ov_crps_red = ov.get("crps_rel_reduction_vs_stat_v1", {}).get("estimate") if isinstance(ov.get("crps_rel_reduction_vs_stat_v1"), dict) else None
    if ov_crps_red is not None:
        c2_ok = c2_ok and (ov_crps_red >= float(c2_cfg["overdue_plus5_plus7_crps_reduction_min"]))
    checks.append(GateCheck(
        "G-C2", "calibration", "P0", "PASS" if c2_ok else "FAIL",
        f"Day1 CRPS red={_fmt_num(crps_red,4)} (req >= {c2_cfg['day1_discrete_crps_reduction_min']}); Overdue CRPS red={_fmt_num(ov_crps_red,4)}; Tail Pinball red={_fmt_num(pb_red,4)} (req >= {c2_cfg['tail_pinball_reduction_min']})",
        {"day1_crps_red": crps_red, "overdue_crps_red": ov_crps_red, "tail_pinball_red": pb_red},
    ))

    c3_cfg = gates_cfg["probabilistic_calibration"]["G_C3_pit_uniformity"]
    pit = summary["pit_10bin"]
    if pit["n_cycles"] < 100:
        checks.append(GateCheck("G-C3", "calibration", "P0", "UNVERIFIED", f"too few cycles (N={pit['n_cycles']}) for stable 10-bin PIT", pit))
    else:
        c3_ok = (pit["max_bin_deviation"] <= float(c3_cfg["max_bin_deviation"])) and (pit["total_l1"] <= float(c3_cfg["total_l1_max"]))
        c3_status = "PASS" if c3_ok else ("FAIL" if pit["n_cycles"] >= 2000 else "FAIL")
        note = "" if pit["n_cycles"] >= 2000 else f" (small N={pit['n_cycles']}<2000 note)"
        checks.append(GateCheck(
            "G-C3", "calibration", "P0", c3_status,
            f"10-bin PIT max_dev={_fmt_num(pit['max_bin_deviation'],4)} (<= {c3_cfg['max_bin_deviation']}), L1={_fmt_num(pit['total_l1'],4)} (<= {c3_cfg['total_l1_max']}){note}",
            pit,
        ))

    c4_cfg = gates_cfg["probabilistic_calibration"]["G_C4_asymmetric_psychological_cost"]
    dc15 = summary["paired_vs_stat_v1"]["delta_cost_1_5"]
    dc20 = summary["paired_vs_stat_v1"]["delta_cost_2_0"]
    eur = summary["asymmetric_cost"]["eur"]
    lfor = summary["asymmetric_cost"]["lfor"]
    c4_ok = (
        dc15["ci95_high"] < 0.0
        and dc20["ci95_high"] < 0.0
        and eur is not None and eur <= float(c4_cfg["early_unwarned_rate_max"])
        and lfor is not None and lfor <= float(c4_cfg["late_false_overdue_rate_max"])
    )
    checks.append(GateCheck(
        "G-C4", "calibration", "P0", "PASS" if c4_ok else "FAIL",
        f"ΔCost(1:1.5)={_fmt_ci(dc15)}; ΔCost(1:2.0)={_fmt_ci(dc20)}; EUR={_fmt_num(eur,4)} (<={c4_cfg['early_unwarned_rate_max']}), LFOR={_fmt_num(lfor,4)} (<={c4_cfg['late_false_overdue_rate_max']})",
        {"delta_cost_1_5": dc15, "delta_cost_2_0": dc20, "eur": eur, "lfor": lfor},
    ))

    # G-C5: Quarantine Blind Evaluation (P1 — HONEST unverified when absent!)
    if not quarantine_results or all(q.status == "unverified" for q in quarantine_results):
        reasons = "; ".join(q.reason for q in quarantine_results) if quarantine_results else "unverified (no quarantine runner output)"
        checks.append(GateCheck("G-C5", "calibration", "P1", "UNVERIFIED", reasons, {"datasets": [q.to_dict() for q in quarantine_results]}))
    else:
        ev = [q for q in quarantine_results if q.status == "evaluated"]
        all_ok = all(bool(q.gate_passed) for q in ev)
        unv = [q.dataset_id for q in quarantine_results if q.status == "unverified"]
        status_c5 = "FAIL" if not all_ok else ("PASS" if not unv else "UNVERIFIED")
        checks.append(GateCheck("G-C5", "calibration", "P1", status_c5, f"evaluated={[q.dataset_id for q in ev]}, unverified={unv}", {"datasets": [q.to_dict() for q in quarantine_results]}))

    # D. Adversarial Stress Tests
    if stress_tests:
        all_st_ok = all(s.status == "PASS" for s in stress_tests)
        bad_st = [s.test_id for s in stress_tests if s.status != "PASS"]
        checks.append(GateCheck(
            "G-D1", "stress_tests", "P0", "PASS" if all_st_ok else "FAIL",
            f"{len(stress_tests) - len(bad_st)}/{len(stress_tests)} stress tests passed" + (f" (failed: {bad_st})" if bad_st else ""),
            {"failed": bad_st},
        ))
    else:
        checks.append(GateCheck("G-D1", "stress_tests", "P0", "UNVERIFIED", "stress tests skipped"))

    # E. On-device resources & cross-language safety
    e1_cfg = gates_cfg["on_device_resources_and_safety"]["G_E1_bundle_and_state_size"]
    if bundle_meta and "bundle_bytes" in bundle_meta:
        b_bytes = int(bundle_meta["bundle_bytes"])
        soft = int(e1_cfg["default_bundle_soft_budget_bytes"])
        st_bytes = int(bundle_meta.get("state_json_max_bytes", 0))
        ok_e1 = st_bytes < int(e1_cfg["state_json_max_bytes"])
        note_e1 = f"bundle={b_bytes} B (soft budget {soft} B, D-10 empirical flexibility), state_json={st_bytes} B"
        checks.append(GateCheck("G-E1", "resources", "P0", "PASS" if ok_e1 else "FAIL", note_e1, dict(bundle_meta)))
    else:
        checks.append(GateCheck("G-E1", "resources", "P0", "UNVERIFIED", "no bundle metadata supplied"))

    if latency_meta and "single_predict_p99_ms" in latency_meta:
        p99 = float(latency_meta["single_predict_p99_ms"])
        e2_cfg = gates_cfg["on_device_resources_and_safety"]["G_E2_latency"]
        ok_e2 = p99 < float(e2_cfg["single_predict_p99_ms_max"])
        checks.append(GateCheck("G-E2", "resources", "P0", "PASS" if ok_e2 else "FAIL", f"p99={p99:.3f} ms (max {e2_cfg['single_predict_p99_ms_max']} ms)", dict(latency_meta)))
    else:
        checks.append(GateCheck("G-E2", "resources", "P0", "UNVERIFIED", "on-device Dart AOT latency not yet measured"))

    if dart_parity_meta and "max_abs_err_days" in dart_parity_meta:
        err = float(dart_parity_meta["max_abs_err_days"])
        ok_e3 = err < float(gates_cfg["on_device_resources_and_safety"]["G_E3_cross_language_parity"]["python_vs_dart_max_abs_err_days"])
        checks.append(GateCheck("G-E3", "resources", "P0", "PASS" if ok_e3 else "FAIL", f"Python↔Dart max_abs_err={err:.3e} d", dict(dart_parity_meta)))
    else:
        checks.append(GateCheck("G-E3", "resources", "P0", "UNVERIFIED", "500-sample Python↔Dart parity not yet executed"))

    return checks


def evaluate_promotion_gates(
    ro_df: pd.DataFrame,
    *,
    gates_yaml_path: Path,
    eval_split: str,
    stress_tests: Sequence[StressTestResult] = (),
    quarantine_results: Sequence[QuarantineDatasetResult] = (),
    auxiliary_synthetic_ood: dict[str, Any] | None = None,
    multi_seed_summary: dict[str, Any] | None = None,
    compliance_meta: Mapping[str, Any] | None = None,
    latency_meta: Mapping[str, Any] | None = None,
    dart_parity_meta: Mapping[str, Any] | None = None,
    bundle_meta_by_model: Mapping[str, Mapping[str, Any]] | None = None,
    n_boot: int = DEFAULT_BOOTSTRAP_B,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    notes: str = "",
) -> PromotionReport:
    """Evaluate all candidates head-to-head against `stat_v1` and `adaptive_v2`."""
    cfg = yaml.safe_load(gates_yaml_path.read_text(encoding="utf-8"))
    large_min = int(cfg["gates"]["probabilistic_calibration"]["G_C1_coverage_and_non_crossing"]["large_stratum_min_users"])

    model_names = list(dict.fromkeys(ro_df["model_name"].astype(str).tolist()))
    if "stat_v1" not in model_names:
        raise ValueError("ro_df must include baseline model 'stat_v1'")

    key_cols = ["global_subject_id", "run_id", "cycle_idx_in_run"]
    ref_v1_day1 = ro_df[(ro_df["probe_kind"] == "day1") & (ro_df["model_name"] == "stat_v1")].set_index(key_cols)
    ref_v1_ov = ro_df[
        ro_df["probe_kind"].isin(["overdue_+5d", "overdue_+7d"]) & (ro_df["model_name"] == "stat_v1")
    ].set_index(key_cols + ["probe_kind"])
    ref_v2_day1 = (
        ro_df[(ro_df["probe_kind"] == "day1") & (ro_df["model_name"] == "adaptive_v2")].set_index(key_cols)
        if "adaptive_v2" in model_names
        else None
    )

    candidates_summary: dict[str, Any] = {}
    gates_by_candidate: dict[str, list[GateCheck]] = {}

    for m in model_names:
        summary = _compute_candidate_summary(
            ro_df, m, ref_v1_day1, ref_v2_day1, ref_v1_ov,
            n_boot=n_boot, seed=seed, large_stratum_min_users=large_min,
        )
        candidates_summary[m] = summary
        if m != "stat_v1":
            bm = bundle_meta_by_model.get(m) if bundle_meta_by_model else None
            gates_by_candidate[m] = _evaluate_gates_for_candidate(
                m, summary, cfg, stress_tests, quarantine_results,
                compliance_meta=compliance_meta,
                latency_meta=latency_meta,
                dart_parity_meta=dart_parity_meta,
                bundle_meta=bm,
            )

    # Pick empirical champion among non-stat_v1 candidates (fewest P0 FAILs, then lowest Day-1 CRPS, then lowest Day-1 MAE)
    non_v1 = [m for m in model_names if m != "stat_v1"]
    if not non_v1:
        champion = "stat_v1"
        decision = "NO-GO"
    else:
        def _rank_key(m: str) -> tuple[int, float, float]:
            p0_fails = sum(1 for g in gates_by_candidate[m] if g.priority == "P0" and g.status == "FAIL")
            crps = float(candidates_summary[m]["crps_disc_day1"])
            mae = float(candidates_summary[m]["point_day1"]["mae"])
            return (p0_fails, crps, mae)

        champion = min(non_v1, key=_rank_key)
        champ_gates = gates_by_candidate[champion]
        p0_fail = any(g.priority == "P0" and g.status == "FAIL" for g in champ_gates)
        p0_unv = any(g.priority == "P0" and g.status == "UNVERIFIED" for g in champ_gates)
        if p0_fail:
            decision = "NO-GO"
        elif p0_unv:
            decision = "CONDITIONAL_PENDING_UNVERIFIED_P0"
        else:
            decision = "GO"

    return PromotionReport(
        schema_version=str(cfg.get("schema_version", "1.0.0")),
        generated_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        eval_split=eval_split,
        n_subjects=int(ref_v1_day1.index.get_level_values(0).nunique()),
        n_cycles_day1=int(len(ref_v1_day1)),
        champion_candidate=champion,
        overall_decision=decision,
        candidates_summary=candidates_summary,
        gates_by_candidate=gates_by_candidate,
        stress_tests=list(stress_tests),
        quarantine_results=list(quarantine_results),
        auxiliary_synthetic_ood=auxiliary_synthetic_ood,
        multi_seed_summary=multi_seed_summary,
        notes=notes,
    )


def render_promotion_audit_md(report: PromotionReport) -> str:
    """Render concise, auditable Markdown comparison table and gate matrix."""
    lines: list[str] = [
        "# PeriodIQ ML — Phase 2 Promotion Gate Audit",
        "",
        f"- **Generated (UTC)**: `{report.generated_at_utc}`",
        f"- **Evaluation split**: `{report.eval_split}` (`M_subjects = {report.n_subjects}`, `N_cycles = {report.n_cycles_day1}`)",
        f"- **Empirical champion candidate**: **`{report.champion_candidate}`**",
        f"- **Overall decision**: **`{report.overall_decision}`**",
        "",
        "> **Scientific honesty notice**: `G-C5` external quarantine blind tests remain strictly labeled `UNVERIFIED` whenever quarantined datasets (`Marquette NFP`, `PhysioNet mcPHASES`) are unavailable. Any synthetic domain-shift OOD results are reported separately under `auxiliary_synthetic_ood` and are never conflated with `G-C5`.",
        "",
        "## 1. Head-to-Head Comparison (Subject-Equal-Weighted, Day-1 + Overdue +5/+7d)",
        "",
        "| Model | Day-1 MAE (d) | ΔMAE vs stat-v1 (95% CI) | ΔMAE vs v2 (95% CI) | ±3d Hit | CRPS_disc | Tail Pinball | 80% Int Cov (M, track) | PIT max-dev | Cost(1:1.5) | Cost(1:2.0) | Overdue +5/+7d MAE | Cross Rate |",
        "| :--- | ---: | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for name, s in report.candidates_summary.items():
        pm = s["point_day1"]
        cov = s["coverage_gates"]["overall"]
        d1 = s["paired_vs_stat_v1"]["delta_mae"] if name != "stat_v1" else None
        d2 = s["paired_vs_adaptive_v2"]["delta_mae"] if s.get("paired_vs_adaptive_v2") else None
        ov_mae = s["overdue_plus5_plus7"].get("mae")
        lines.append(
            f"| `{name}` | {_fmt_num(pm['mae'], 3)} | {_fmt_ci(d1)} | {_fmt_ci(d2)} | "
            f"{_fmt_num(pm['hit_pm3'], 3)} | {_fmt_num(s['crps_disc_day1'], 3)} | {_fmt_num(s['pinball_tail_day1'], 3)} | "
            f"{_fmt_num(cov['coverage'], 3)} (M={cov['n_subjects']}, {cov['track']}) | "
            f"{_fmt_num(s['pit_10bin']['max_bin_deviation'], 4)} | "
            f"{_fmt_num(s['asymmetric_cost']['cost_1_to_1_5'], 3)} | {_fmt_num(s['asymmetric_cost']['cost_1_to_2_0'], 3)} | "
            f"{_fmt_num(ov_mae, 2)} | {_fmt_num(s['final_crossing_rate'], 4)} |"
        )

    lines.extend(["", "## 2. Gate Matrix (`G-A1..G-E3`)", ""])
    if report.champion_candidate in report.gates_by_candidate:
        lines.append(f"### Champion Candidate: `{report.champion_candidate}`")
        lines.append("")
        lines.append("| Gate | Priority | Status | Summary |")
        lines.append("| :--- | :---: | :---: | :--- |")
        for g in report.gates_by_candidate[report.champion_candidate]:
            lines.append(f"| `{g.gate_id}` | {g.priority} | **{g.status}** | {g.summary} |")

    if report.stress_tests:
        lines.extend([
            "",
            "## 3. Adversarial Stress Tests (`ST-01..ST-06`)",
            "",
            "| ID | Test | Status | Notes |",
            "| :--- | :--- | :---: | :--- |",
        ])
        for st in report.stress_tests:
            lines.append(f"| `{st.test_id}` | {st.name} | **{st.status}** | {st.notes} |")

    if report.quarantine_results:
        lines.extend([
            "",
            "## 4. Quarantine External Blind Evaluation (`G-C5`, Strictly Isolated)",
            "",
            "| Dataset | License | Status | Subjects / Cycles | Reason |",
            "| :--- | :--- | :---: | :---: | :--- |",
        ])
        for q in report.quarantine_results:
            lines.append(f"| `{q.dataset_id}` | `{q.license_spdx}` | **{q.status.upper()}** | {q.n_subjects} / {q.n_cycles} | {q.reason} |")

    if report.auxiliary_synthetic_ood:
        lines.extend([
            "",
            "## 5. Auxiliary Synthetic Domain-Shift OOD Suite (`auxiliary_synthetic_ood` — NOT `G-C5`)",
            "",
            f"> {report.auxiliary_synthetic_ood.get('disclaimer', '')}",
            "",
            "| Scenario | Model | MAE (d) | ΔMAE vs stat-v1 (95% CI) | CRPS | 80% Cov |",
            "| :--- | :--- | ---: | :--- | ---: | ---: |",
        ])
        for sc_name, sc_data in report.auxiliary_synthetic_ood.get("scenarios", {}).items():
            for m_name, m_data in sc_data.get("models", {}).items():
                d_mae = m_data.get("delta_mae_vs_stat_v1")
                lines.append(
                    f"| `{sc_name}` | `{m_name}` | {_fmt_num(m_data.get('mae'), 3)} | {_fmt_ci(d_mae)} | "
                    f"{_fmt_num(m_data.get('crps_disc'), 3)} | {_fmt_num(m_data.get('coverage_80', {}).get('coverage'), 3)} |"
                )

    return "\n".join(lines) + "\n"
