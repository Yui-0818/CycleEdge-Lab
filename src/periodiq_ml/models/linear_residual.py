# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""L2-regularized Quantile linear residual model (low-capacity baseline)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class LinearResidualConfig:
    """Hyperparameters for L2-regularized smooth multi-quantile linear regression."""

    l2_alpha: float = 1.0
    huber_eps: float = 0.10
    quantiles: tuple[float, ...] = (0.10, 0.50, 0.90)
    seed: int = 42
    max_iter: int = 400

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _smooth_pinball_obj_and_grad(
    params: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    tau: float,
    l2_alpha: float,
    eps: float,
) -> tuple[float, np.ndarray]:
    """Differentiable smooth multi-quantile Pinball loss + L2 penalty (no intercept penalty)."""
    coef = params[:-1]
    intercept = params[-1]
    r = y - (X @ coef + intercept)
    w_norm = w / np.sum(w)
    sq = np.sqrt(r * r + eps * eps)
    loss_vec = (tau - 0.5) * r + 0.5 * (sq - eps)
    dl_dr = (tau - 0.5) + 0.5 * (r / sq)
    val = float(np.sum(w_norm * loss_vec) + 0.5 * l2_alpha * float(np.dot(coef, coef)))
    g_w = -(w_norm * dl_dr)
    g_coef = X.T @ g_w + l2_alpha * coef
    g_int = float(np.sum(g_w))
    return val, np.append(g_coef, g_int)


class LinearResidualModel:
    """L2-regularized smooth quantile linear model with median imputation & standardization."""

    family: str = "linear_residual"

    def __init__(self, config: LinearResidualConfig | None = None) -> None:
        self.config = config or LinearResidualConfig()
        self._medians: np.ndarray | None = None
        self._means: np.ndarray | None = None
        self._stds: np.ndarray | None = None
        self._coefs: np.ndarray | None = None  # (K, F)
        self._intercepts: np.ndarray | None = None  # (K,)
        self._feature_names: tuple[str, ...] | None = None

    @property
    def is_fitted(self) -> bool:
        return self._coefs is not None and self._intercepts is not None

    def _preprocess(self, X: np.ndarray, *, fit_stats: bool = False) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64).copy()
        if arr.ndim == 1:
            arr = arr[None, :]
        if fit_stats:
            med = np.nanmedian(arr, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            self._medians = med
        assert self._medians is not None
        bad = ~np.isfinite(arr)
        if np.any(bad):
            arr[bad] = np.take(self._medians, np.where(bad)[1])
        if fit_stats:
            self._means = np.mean(arr, axis=0)
            sd = np.std(arr, axis=0)
            self._stds = np.where(sd > 1e-6, sd, 1.0)
        assert self._means is not None and self._stds is not None
        return (arr - self._means) / self._stds

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> LinearResidualModel:
        Xs = self._preprocess(X, fit_stats=True)
        yf = np.asarray(y, dtype=np.float64)
        w = np.ones_like(yf) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        w = np.maximum(w, 0.0)
        F = Xs.shape[1]
        K = len(self.config.quantiles)
        coefs = np.zeros((K, F), dtype=np.float64)
        intercepts = np.zeros(K, dtype=np.float64)
        self._feature_names = tuple(feature_names) if feature_names is not None else None

        for k, tau in enumerate(self.config.quantiles):
            init = np.zeros(F + 1, dtype=np.float64)
            init[-1] = float(np.quantile(yf, tau))
            res = minimize(
                _smooth_pinball_obj_and_grad,
                init,
                args=(Xs, yf, w, float(tau), float(self.config.l2_alpha), float(self.config.huber_eps)),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": self.config.max_iter},
            )
            coefs[k] = res.x[:-1]
            intercepts[k] = res.x[-1]

        self._coefs = coefs
        self._intercepts = intercepts
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("LinearResidualModel has not been fitted")
        assert self._coefs is not None and self._intercepts is not None
        Xs = self._preprocess(X, fit_stats=False)
        return Xs @ self._coefs.T + self._intercepts[None, :]

    def estimate_compact_size_bytes(self) -> int:
        assert self._coefs is not None and self._intercepts is not None
        F = self._coefs.shape[1]
        K = self._coefs.shape[0]
        # header + medians + means + stds + coefs + intercepts (all float32)
        return 64 + (3 * F + K * F + K) * 4

    def save(self, directory: str | Path) -> None:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        assert self._coefs is not None and self._intercepts is not None
        assert self._medians is not None and self._means is not None and self._stds is not None
        np.savez(
            out / "linear_weights.npz",
            medians=self._medians,
            means=self._means,
            stds=self._stds,
            coefs=self._coefs,
            intercepts=self._intercepts,
        )
        meta = {
            "family": self.family,
            "config": self.config.to_dict(),
            "feature_names": list(self._feature_names) if self._feature_names else None,
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> LinearResidualModel:
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        cfg_dict = dict(meta["config"])
        cfg_dict["quantiles"] = tuple(cfg_dict["quantiles"])
        inst = cls(LinearResidualConfig(**cfg_dict))
        z = np.load(d / "linear_weights.npz")
        inst._medians = z["medians"]
        inst._means = z["means"]
        inst._stds = z["stds"]
        inst._coefs = z["coefs"]
        inst._intercepts = z["intercepts"]
        inst._feature_names = tuple(meta["feature_names"]) if meta["feature_names"] else None
        return inst
