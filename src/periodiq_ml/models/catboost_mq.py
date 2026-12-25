# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""CatBoost MultiQuantile oblivious-tree residual model & PIQB v1 extractor."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from catboost import CatBoostRegressor

from periodiq_ml.contracts.piqb_v1 import (
    LEAF_DTYPE_FP16,
    LEAF_DTYPE_FP32,
    NAN_MODE_AS_FALSE,
    NAN_MODE_AS_TRUE,
    TREE_TYPE_CATBOOST_OBLIVIOUS,
    CalibrationCQR,
    FeatureMeta,
    PiqbBundle,
    eval_oblivious_tree_f32,
    serialize_piqb_v1,
)

# Canonical 7-feature metadata matching `configs/feature_schema_v1.yaml`
DEFAULT_FEATURE_META_V1: tuple[FeatureMeta, ...] = (
    FeatureMeta(0, NAN_MODE_AS_FALSE, 0, 0, -15.0, 20.0, float("nan")),  # stat.lag1_dev
    FeatureMeta(1, NAN_MODE_AS_FALSE, 0, 0, 0.5, 25.0, float("nan")),  # stat.sd_raw_eb
    FeatureMeta(2, NAN_MODE_AS_FALSE, 0, 0, 0.0, 30.0, float("nan")),  # stat.cld_med
    FeatureMeta(3, NAN_MODE_AS_FALSE, 0, 0, 0.0, 20.0, float("nan")),  # stat.n_eff
    FeatureMeta(4, NAN_MODE_AS_FALSE, 0, 0, 0.0, 1.0, float("nan")),  # stat.anom_rate
    FeatureMeta(5, NAN_MODE_AS_FALSE, 0, 1, 12.0, 60.0, float("nan")),  # profile.age_years (optional)
    FeatureMeta(6, NAN_MODE_AS_FALSE, 1, 0, 0.0, 1.0, 1.0),  # profile.age_is_missing
)


def build_default_feature_meta(num_features: int = 7) -> tuple[FeatureMeta, ...]:
    """Return canonical FeatureMeta tuple for `num_features` (supports ablations <= 7 or +lag2_dev)."""
    if num_features == 7:
        return DEFAULT_FEATURE_META_V1
    if num_features < 7:
        return tuple(
            FeatureMeta(
                i,
                DEFAULT_FEATURE_META_V1[i].nan_mode,
                DEFAULT_FEATURE_META_V1[i].signal_kind,
                DEFAULT_FEATURE_META_V1[i].flags,
                DEFAULT_FEATURE_META_V1[i].valid_min,
                DEFAULT_FEATURE_META_V1[i].valid_max,
                DEFAULT_FEATURE_META_V1[i].fallback_val,
            )
            for i in range(num_features)
        )
    # Extended ablation (e.g. +lag2_dev at slot 7)
    extras = tuple(
        FeatureMeta(i, NAN_MODE_AS_FALSE, 0, 1, -20.0, 25.0, float("nan"))
        for i in range(7, num_features)
    )
    return DEFAULT_FEATURE_META_V1 + extras


def normalize_leaf_weights_u16(weights: np.ndarray) -> np.ndarray:
    """Normalize per-tree float leaf weights to uint16 [0, 65535].

    Strictly preserves 0 for empty leaves and enforces minimum 1 for positive weights,
    matching Blueprint §2.4 & `05_pure_dart_tree_deploy.md` §2.2.
    """
    arr = np.asarray(weights, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D leaf_weights (T, 2^D), got shape {arr.shape}")
    out = np.zeros_like(arr, dtype=np.uint16)
    for t in range(arr.shape[0]):
        row = arr[t]
        pos = row > 0.0
        if not np.any(pos):
            continue
        max_w = float(np.max(row[pos]))
        if not math.isfinite(max_w) or max_w <= 0.0:
            continue
        scaled = np.rint((row[pos] / max_w) * 65535.0)
        scaled = np.clip(scaled, 1.0, 65535.0)
        out[t, pos] = scaled.astype(np.uint16)
    return out


@dataclass(frozen=True)
class CatBoostMqConfig:
    """Hyperparameters for CatBoost MultiQuantile oblivious residual trees."""

    depth: int = 4
    iterations: int = 100
    learning_rate: float = 0.06
    l2_leaf_reg: float = 15.0
    random_strength: float = 1.0
    subsample: float = 0.80
    rsm: float = 1.0
    quantiles: tuple[float, ...] = (0.10, 0.50, 0.90)
    seed: int = 42
    thread_count: int = 4
    nan_mode: str = "Min"
    border_count: int = 128

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CatBoostMqModel:
    """CatBoost MultiQuantile residual model with exact PIQB v1 extraction."""

    family: str = "catboost_mq"

    def __init__(self, config: CatBoostMqConfig | None = None) -> None:
        self.config = config or CatBoostMqConfig()
        self._model: CatBoostRegressor | None = None
        self._num_features: int | None = None
        self._base_expectation: np.ndarray | None = None
        self._feature_names: tuple[str, ...] | None = None

    @property
    def is_fitted(self) -> bool:
        return self._model is not None

    @property
    def model(self) -> CatBoostRegressor:
        if self._model is None:
            raise RuntimeError("CatBoostMqModel has not been fitted")
        return self._model

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> CatBoostMqModel:
        X_f32 = np.asarray(X, dtype=np.float32)
        y_f64 = np.asarray(y, dtype=np.float64)
        if X_f32.ndim != 2:
            raise ValueError(f"X must be 2D, got {X_f32.shape}")
        if y_f64.shape != (X_f32.shape[0],):
            raise ValueError(f"y shape {y_f64.shape} != ({X_f32.shape[0]},)")

        alpha_str = ",".join(f"{q:.6g}" for q in self.config.quantiles)
        loss_fn = f"MultiQuantile:alpha={alpha_str}"
        cb = CatBoostRegressor(
            loss_function=loss_fn,
            depth=self.config.depth,
            iterations=self.config.iterations,
            learning_rate=self.config.learning_rate,
            l2_leaf_reg=self.config.l2_leaf_reg,
            random_strength=self.config.random_strength,
            subsample=self.config.subsample,
            rsm=self.config.rsm,
            bootstrap_type="Bernoulli",
            nan_mode=self.config.nan_mode,
            border_count=self.config.border_count,
            random_seed=self.config.seed,
            thread_count=self.config.thread_count,
            allow_writing_files=False,
            verbose=0,
        )
        cb.fit(X_f32, y_f64, sample_weight=sample_weight)
        self._model = cb
        self._num_features = int(X_f32.shape[1])
        self._feature_names = tuple(feature_names) if feature_names is not None else None

        # Compute training weighted expectation per head for TreeSHAP closure
        preds = np.asarray(cb.predict(X_f32), dtype=np.float64)
        if preds.ndim == 1:
            preds = preds[:, None]
        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64)
            self._base_expectation = np.average(preds, axis=0, weights=w)
        else:
            self._base_expectation = np.mean(preds, axis=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict raw residual quantiles shape (N, K) using binary32-narrowed input."""
        X_f32 = np.asarray(X, dtype=np.float32)
        if X_f32.ndim == 1:
            X_f32 = X_f32[None, :]
        preds = np.asarray(self.model.predict(X_f32), dtype=np.float64)
        if preds.ndim == 1:
            preds = preds[:, None]
        return preds

    def extract_piqb_arrays(self) -> dict[str, Any]:
        """Extract exact oblivious-tree arrays from CatBoost JSON dump for PIQB v1."""
        cb = self.model
        fd, tmp_path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        try:
            cb.save_model(tmp_path, format="json")
            with open(tmp_path, "r", encoding="utf-8") as f:
                dump = json.load(f)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        trees = dump["oblivious_trees"]
        if not trees:
            raise ValueError("CatBoost model contains zero oblivious trees")

        scale_raw, bias_raw = dump["scale_and_bias"]
        scale = float(scale_raw)
        biases = np.asarray(bias_raw, dtype=np.float64)
        K = len(self.config.quantiles)
        if biases.shape != (K,):
            raise ValueError(f"Expected {K} biases, got {biases.shape}")

        T = len(trees)
        D = max(1, max(len(tr["splits"]) for tr in trees))
        F = int(self._num_features if self._num_features is not None else len(dump["features_info"]["float_features"]))
        leaves_per_tree = 1 << D

        split_thresholds = np.zeros((T, D), dtype=np.float32)
        split_features = np.zeros((T, D), dtype=np.uint8)
        leaf_values = np.zeros((T, leaves_per_tree, K), dtype=np.float32)
        leaf_weights_f64 = np.zeros((T, leaves_per_tree), dtype=np.float64)

        nan_modes = [NAN_MODE_AS_FALSE] * F
        for ff in dump["features_info"].get("float_features", []):
            idx = int(ff.get("flat_feature_index", ff.get("feature_index", -1)))
            if 0 <= idx < F:
                nm = ff.get("nan_value_treatment", "AsFalse")
                if nm == "AsTrue":
                    nan_modes[idx] = NAN_MODE_AS_TRUE
                else:
                    nan_modes[idx] = NAN_MODE_AS_FALSE

        for t, tr in enumerate(trees):
            splits = tr["splits"]
            d_t = len(splits)
            if d_t > D:
                raise ValueError(f"Tree {t} depth {d_t} > max depth {D}")
            for d, sp in enumerate(splits):
                if sp.get("split_type") != "FloatFeature":
                    raise ValueError(f"Unsupported split_type {sp.get('split_type')!r} at tree {t} depth {d}")
                split_features[t, d] = np.uint8(int(sp["float_feature_index"]))
                split_thresholds[t, d] = np.float32(sp["border"])
            orig_leaves = 1 << d_t
            lv = np.asarray(tr["leaf_values"], dtype=np.float64).reshape(orig_leaves, K)
            lw = np.asarray(tr["leaf_weights"], dtype=np.float64).reshape(orig_leaves)
            if d_t < D:
                # Pad pruned oblivious trees to uniform depth D (LSB-first bit mapping:
                # bits d_t..D-1 form high-order blocks, so tiling preserves exact outputs).
                repeat = 1 << (D - d_t)
                lv = np.tile(lv, (repeat, 1))
                lw = np.tile(lw / float(repeat), repeat)
            leaf_values[t] = lv.astype(np.float32)
            leaf_weights_f64[t] = lw

        leaf_weights_u16 = normalize_leaf_weights_u16(leaf_weights_f64)
        base_exp = (
            self._base_expectation.copy()
            if self._base_expectation is not None
            else np.zeros(K, dtype=np.float64)
        )
        return {
            "num_trees": T,
            "depth": D,
            "num_heads": K,
            "num_features": F,
            "scale": scale,
            "biases": biases,
            "base_expectation": base_exp,
            "split_thresholds": split_thresholds,
            "split_features": split_features,
            "leaf_values": leaf_values,
            "leaf_weights_f64": leaf_weights_f64,
            "leaf_weights_u16": leaf_weights_u16,
            "nan_modes": nan_modes,
        }

    def to_piqb_bundle(
        self,
        calibration: CalibrationCQR,
        *,
        feature_meta: Sequence[FeatureMeta] | None = None,
        leaf_dtype: int = LEAF_DTYPE_FP32,
        include_leaf_weights: bool = True,
    ) -> PiqbBundle:
        """Build a `PiqbBundle` ready for `serialize_piqb_v1()`."""
        arrs = self.extract_piqb_arrays()
        F = arrs["num_features"]
        if feature_meta is None:
            fm_base = build_default_feature_meta(F)
            fm_list = []
            for i, fm in enumerate(fm_base):
                fm_list.append(
                    FeatureMeta(
                        feat_slot=fm.feat_slot,
                        nan_mode=arrs["nan_modes"][i],
                        signal_kind=fm.signal_kind,
                        flags=fm.flags,
                        valid_min=fm.valid_min,
                        valid_max=fm.valid_max,
                        fallback_val=fm.fallback_val,
                    )
                )
            fm_tuple = tuple(fm_list)
        else:
            fm_tuple = tuple(feature_meta)

        lv = arrs["leaf_values"]
        if leaf_dtype == LEAF_DTYPE_FP16:
            lv = lv.astype(np.float16)
        elif leaf_dtype != LEAF_DTYPE_FP32:
            raise ValueError(f"Unsupported leaf_dtype={leaf_dtype} in CatBoostMqModel.to_piqb_bundle")

        return PiqbBundle(
            num_trees=arrs["num_trees"],
            depth=arrs["depth"],
            num_heads=arrs["num_heads"],
            num_features=F,
            tree_type=TREE_TYPE_CATBOOST_OBLIVIOUS,
            leaf_dtype=leaf_dtype,
            scale=arrs["scale"],
            biases=arrs["biases"],
            base_expectation=arrs["base_expectation"],
            feature_meta=fm_tuple,
            calibration=calibration,
            split_thresholds=arrs["split_thresholds"],
            leaf_values=lv,
            split_features=arrs["split_features"],
            leaf_weights=arrs["leaf_weights_u16"] if include_leaf_weights else None,
        )

    def estimate_piqb_size_bytes(self, calibration: CalibrationCQR | None = None) -> int:
        """Exact serialized PIQB v1 FP32 byte size including uint16 leaf_weights."""
        if calibration is None:
            from periodiq_ml.contracts.piqb_v1 import CalibrationBucket

            calibration = CalibrationCQR(
                buckets=(
                    CalibrationBucket(2.0, 1.0, 0.0, 0.0),
                    CalibrationBucket(4.5, 1.0, 0.0, 0.0),
                    CalibrationBucket(8.0, 1.0, 0.0, 0.0),
                )
            )
        bundle = self.to_piqb_bundle(calibration, leaf_dtype=LEAF_DTYPE_FP32, include_leaf_weights=True)
        return len(serialize_piqb_v1(bundle))

    def verify_piqb_parity(self, X: np.ndarray, bundle: PiqbBundle, *, tol: float = 1e-5) -> dict[str, Any]:
        """Verify zero leaf flips vs CatBoost native predictions."""
        X_f32 = np.asarray(X, dtype=np.float32)
        cb_pred = self.predict(X_f32)
        piqb_pred = np.vstack([eval_oblivious_tree_f32(bundle, X_f32[i]) for i in range(X_f32.shape[0])])
        max_err = float(np.max(np.abs(cb_pred - piqb_pred)))
        return {
            "n_samples": int(X_f32.shape[0]),
            "max_abs_err": max_err,
            "within_tol": bool(max_err <= tol),
            "tol": tol,
        }

    def save(self, directory: str | Path) -> None:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(out / "catboost.cbm"))
        meta = {
            "family": self.family,
            "config": self.config.to_dict(),
            "num_features": self._num_features,
            "base_expectation": None
            if self._base_expectation is None
            else self._base_expectation.tolist(),
            "feature_names": list(self._feature_names) if self._feature_names else None,
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> CatBoostMqModel:
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        cfg_dict = dict(meta["config"])
        cfg_dict["quantiles"] = tuple(cfg_dict["quantiles"])
        inst = cls(CatBoostMqConfig(**cfg_dict))
        cb = CatBoostRegressor()
        cb.load_model(str(d / "catboost.cbm"))
        inst._model = cb
        inst._num_features = meta["num_features"]
        inst._base_expectation = (
            None if meta["base_expectation"] is None else np.asarray(meta["base_expectation"], dtype=np.float64)
        )
        inst._feature_names = tuple(meta["feature_names"]) if meta["feature_names"] else None
        return inst
