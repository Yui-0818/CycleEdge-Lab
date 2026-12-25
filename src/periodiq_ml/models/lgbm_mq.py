# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""LightGBM 3-head independent quantile residual model (cross-family benchmark)."""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from lightgbm import LGBMRegressor


@dataclass(frozen=True)
class LgbmMqConfig:
    """Hyperparameters for 3 independent LightGBM quantile models."""

    max_depth: int = 3
    num_leaves: int = 7
    n_estimators: int = 80
    learning_rate: float = 0.05
    reg_lambda: float = 15.0
    min_child_samples: int = 40
    subsample: float = 0.80
    colsample_bytree: float = 1.0
    quantiles: tuple[float, ...] = (0.10, 0.50, 0.90)
    seed: int = 42
    n_jobs: int = 4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LgbmMqModel:
    """3-head independent LightGBM quantile regressor for fair cross-family comparison."""

    family: str = "lgbm_mq"

    def __init__(self, config: LgbmMqConfig | None = None) -> None:
        self.config = config or LgbmMqConfig()
        self._models: list[LGBMRegressor] = []
        self._num_features: int | None = None
        self._feature_names: tuple[str, ...] | None = None

    @property
    def is_fitted(self) -> bool:
        return len(self._models) == len(self.config.quantiles)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> LgbmMqModel:
        X_f32 = np.asarray(X, dtype=np.float32)
        y_f64 = np.asarray(y, dtype=np.float64)
        self._models = []
        self._num_features = int(X_f32.shape[1])
        self._feature_names = tuple(feature_names) if feature_names is not None else None

        for idx, alpha in enumerate(self.config.quantiles):
            mdl = LGBMRegressor(
                objective="quantile",
                alpha=float(alpha),
                max_depth=self.config.max_depth,
                num_leaves=self.config.num_leaves,
                n_estimators=self.config.n_estimators,
                learning_rate=self.config.learning_rate,
                reg_lambda=self.config.reg_lambda,
                min_child_samples=self.config.min_child_samples,
                subsample=self.config.subsample,
                subsample_freq=1,
                colsample_bytree=self.config.colsample_bytree,
                random_state=int(self.config.seed) + idx * 17,
                n_jobs=self.config.n_jobs,
                verbose=-1,
            )
            mdl.fit(X_f32, y_f64, sample_weight=sample_weight)
            self._models.append(mdl)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("LgbmMqModel has not been fitted")
        X_f32 = np.asarray(X, dtype=np.float32)
        if X_f32.ndim == 1:
            X_f32 = X_f32[None, :]
        cols = [np.asarray(m.predict(X_f32), dtype=np.float64) for m in self._models]
        return np.column_stack(cols)

    def estimate_compact_size_bytes(self) -> int:
        """Estimate compact binary tree payload (12B/internal node + 4B/leaf across 3 heads)."""
        total_bytes = 64  # header
        for m in self._models:
            dump = m.booster_.dump_model()
            for ti in dump.get("tree_info", []):
                n_leaves = int(ti.get("num_leaves", self.config.num_leaves))
                n_internal = max(0, n_leaves - 1)
                total_bytes += n_internal * 12 + n_leaves * 4
        return total_bytes

    def save(self, directory: str | Path) -> None:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "lgbm_models.pkl", "wb") as f:
            pickle.dump(self._models, f)
        meta = {
            "family": self.family,
            "config": self.config.to_dict(),
            "num_features": self._num_features,
            "feature_names": list(self._feature_names) if self._feature_names else None,
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> LgbmMqModel:
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        cfg_dict = dict(meta["config"])
        cfg_dict["quantiles"] = tuple(cfg_dict["quantiles"])
        inst = cls(LgbmMqConfig(**cfg_dict))
        with open(d / "lgbm_models.pkl", "rb") as f:
            inst._models = pickle.load(f)
        inst._num_features = meta["num_features"]
        inst._feature_names = tuple(meta["feature_names"]) if meta["feature_names"] else None
        return inst
