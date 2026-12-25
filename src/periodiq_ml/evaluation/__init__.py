# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Independent evaluation, adversarial stress tests, and promotion gate engine."""

from periodiq_ml.evaluation.metrics import (
    ClusterBootstrapCI,
    CoverageGateResult,
    PITResult,
    asymmetric_cost_metrics,
    discrete_crps_from_cdf,
    discrete_crps_from_quantiles,
    evaluate_coverage_gate,
    non_randomized_pit_10bin,
    paired_cluster_bootstrap_delta,
    pinball_loss,
    quantile_crossing_rate,
    skiptrack_brier_score,
    stratified_point_summary,
    subject_equal_weights,
    weighted_interval_score,
    wilson_ci_95,
)
from periodiq_ml.evaluation.promotion_gate import (
    GateCheck,
    PromotionReport,
    evaluate_promotion_gates,
    render_promotion_audit_md,
)
from periodiq_ml.evaluation.quarantine_blind import (
    QuarantineDatasetResult,
    run_quarantine_blind_eval,
)
from periodiq_ml.evaluation.rolling_origin import (
    AdaptiveV2Adapter,
    HybridResidualAdapter,
    PredictorAdapter,
    StatV1Adapter,
    evaluate_rolling_origin_paired,
)
from periodiq_ml.evaluation.stress_tests import (
    StressTestResult,
    run_all_stress_tests,
    run_synthetic_domain_shift_ood_suite,
)

__all__ = [
    "AdaptiveV2Adapter",
    "ClusterBootstrapCI",
    "CoverageGateResult",
    "GateCheck",
    "HybridResidualAdapter",
    "PITResult",
    "PredictorAdapter",
    "PromotionReport",
    "QuarantineDatasetResult",
    "StatV1Adapter",
    "StressTestResult",
    "asymmetric_cost_metrics",
    "discrete_crps_from_cdf",
    "discrete_crps_from_quantiles",
    "evaluate_coverage_gate",
    "evaluate_promotion_gates",
    "evaluate_rolling_origin_paired",
    "non_randomized_pit_10bin",
    "paired_cluster_bootstrap_delta",
    "pinball_loss",
    "quantile_crossing_rate",
    "render_promotion_audit_md",
    "run_all_stress_tests",
    "run_quarantine_blind_eval",
    "run_synthetic_domain_shift_ood_suite",
    "skiptrack_brier_score",
    "stratified_point_summary",
    "subject_equal_weights",
    "weighted_interval_score",
    "wilson_ci_95",
]
