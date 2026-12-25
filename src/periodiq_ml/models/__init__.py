# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Phase 2 residual models, Mondrian CQR-r calibration, guardrails, and exact TreeSHAP."""

from periodiq_ml.models.catboost_mq import (
    CatBoostMqConfig,
    CatBoostMqModel,
    build_default_feature_meta,
    normalize_leaf_weights_u16,
)
from periodiq_ml.models.cqr_mondrian import (
    BUCKET_EDGES_DEFAULT,
    CalibrationFitConfig,
    MondrianCqrCalibrator,
    compute_bucket_index,
    dunn_user_equal_quantile,
)
from periodiq_ml.models.fusion_guardrail import (
    DegradationLevel,
    FusionConfig,
    HybridGuardrailPipeline,
    Stage1BaseOutput,
    Stage2RawResidual,
    Stage3ClippedResidual,
    Stage4SortedPreCqr,
    Stage5CalibratedCqr,
    Stage6FinalPrediction,
    stage1_from_adaptive,
    stage2_forward_and_ood,
    stage3_pre_cqr_clip,
    stage4_sort_pre_cqr,
    stage5_apply_cqr_and_sort,
    stage6_fuse_and_finalize,
)
from periodiq_ml.models.lgbm_mq import LgbmMqConfig, LgbmMqModel
from periodiq_ml.models.linear_residual import LinearResidualConfig, LinearResidualModel
from periodiq_ml.models.mlp_residual import MlpResidualConfig, MlpResidualModel
from periodiq_ml.models.treeshap_cube import (
    CubeFoldShapResult,
    DualChannelAttribution,
    aggregate_by_family,
    cube_fold_treeshap,
    dual_channel_shap_decomposition,
    lundberg_alg2_path_treeshap,
)

__all__ = [
    # CatBoost
    "CatBoostMqConfig",
    "CatBoostMqModel",
    "build_default_feature_meta",
    "normalize_leaf_weights_u16",
    # LightGBM
    "LgbmMqConfig",
    "LgbmMqModel",
    # Linear
    "LinearResidualConfig",
    "LinearResidualModel",
    # MLP
    "MlpResidualConfig",
    "MlpResidualModel",
    # CQR-r
    "BUCKET_EDGES_DEFAULT",
    "CalibrationFitConfig",
    "MondrianCqrCalibrator",
    "compute_bucket_index",
    "dunn_user_equal_quantile",
    # 6-step typed fusion guardrail pipeline
    "DegradationLevel",
    "FusionConfig",
    "HybridGuardrailPipeline",
    "Stage1BaseOutput",
    "Stage2RawResidual",
    "Stage3ClippedResidual",
    "Stage4SortedPreCqr",
    "Stage5CalibratedCqr",
    "Stage6FinalPrediction",
    "stage1_from_adaptive",
    "stage2_forward_and_ood",
    "stage3_pre_cqr_clip",
    "stage4_sort_pre_cqr",
    "stage5_apply_cqr_and_sort",
    "stage6_fuse_and_finalize",
    # TreeSHAP
    "CubeFoldShapResult",
    "DualChannelAttribution",
    "aggregate_by_family",
    "cube_fold_treeshap",
    "dual_channel_shap_decomposition",
    "lundberg_alg2_path_treeshap",
]
