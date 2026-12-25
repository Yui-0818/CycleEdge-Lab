# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Compact pure-NumPy multi-quantile residual MLP (e.g. 7 -> 32 -> 16 -> 3).

Uses smooth Pinball loss, AdamW decoupled weight decay, inverted dropout,
train-fold median imputation & standardization, and deterministic seeding.
Zero external deep-learning framework dependency.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class MlpResidualConfig:
    """Hyperparameters for compact pure-NumPy residual MLP."""

    hidden_sizes: tuple[int, ...] = (32, 16)
    learning_rate: float = 3e-3
    weight_decay: float = 1e-2
    dropout: float = 0.10
    batch_size: int = 512
    epochs: int = 60
    smooth_eps: float = 0.10
    quantiles: tuple[float, ...] = (0.10, 0.50, 0.90)
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _silu(x: np.ndarray) -> np.ndarray:
    z = np.clip(x, -30.0, 30.0)
    sig = 1.0 / (1.0 + np.exp(-z))
    return x * sig


def _silu_grad(x: np.ndarray) -> np.ndarray:
    z = np.clip(x, -30.0, 30.0)
    sig = 1.0 / (1.0 + np.exp(-z))
    return sig * (1.0 + x * (1.0 - sig))


class MlpResidualModel:
    """Compact pure-NumPy Pinball residual MLP with AdamW & dropout."""

    family: str = "mlp_residual"

    def __init__(self, config: MlpResidualConfig | None = None) -> None:
        self.config = config or MlpResidualConfig()
        self._medians: np.ndarray | None = None
        self._means: np.ndarray | None = None
        self._stds: np.ndarray | None = None
        self._weights: list[np.ndarray] = []
        self._biases: list[np.ndarray] = []
        self._feature_names: tuple[str, ...] | None = None

    @property
    def is_fitted(self) -> bool:
        return len(self._weights) > 0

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
        return np.clip((arr - self._means) / self._stds, -10.0, 10.0)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> MlpResidualModel:
        rng = np.random.default_rng(self.config.seed)
        Xs = self._preprocess(X, fit_stats=True)
        yf = np.asarray(y, dtype=np.float64)
        n_samples, n_features = Xs.shape
        K = len(self.config.quantiles)
        taus = np.asarray(self.config.quantiles, dtype=np.float64)[None, :]
        self._feature_names = tuple(feature_names) if feature_names is not None else None

        if sample_weight is None:
            w_all = np.ones(n_samples, dtype=np.float64)
        else:
            w_all = np.maximum(np.asarray(sample_weight, dtype=np.float64), 0.0)
        w_all = w_all / np.maximum(np.mean(w_all), 1e-12)

        # Initialize He/Xavier weights
        dims = [n_features, *self.config.hidden_sizes, K]
        self._weights = [
            rng.normal(0.0, np.sqrt(2.0 / (dims[i] + dims[i + 1])), size=(dims[i], dims[i + 1]))
            for i in range(len(dims) - 1)
        ]
        self._biases = [np.zeros(dims[i + 1], dtype=np.float64) for i in range(len(dims) - 1)]
        self._biases[-1] = np.quantile(yf, self.config.quantiles)

        # AdamW moments
        m_w = [np.zeros_like(w) for w in self._weights]
        v_w = [np.zeros_like(w) for w in self._weights]
        m_b = [np.zeros_like(b) for b in self._biases]
        v_b = [np.zeros_like(b) for b in self._biases]
        beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
        lr0 = self.config.learning_rate
        wd = self.config.weight_decay
        drop = float(np.clip(self.config.dropout, 0.0, 0.5))
        eps = float(self.config.smooth_eps)
        bs = max(16, min(int(self.config.batch_size), n_samples))
        n_layers = len(self._weights)
        step = 0

        for epoch in range(self.config.epochs):
            # Cosine decay toward 0.1 * lr0
            frac = epoch / max(1, self.config.epochs - 1)
            lr = lr0 * (0.1 + 0.45 * (1.0 + np.cos(np.pi * frac)))
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, bs):
                idx = perm[start : start + bs]
                xb = Xs[idx]
                yb = yf[idx, None]
                wb = w_all[idx, None]
                wb_sum = float(np.sum(wb))
                if wb_sum <= 1e-12:
                    continue

                # Forward pass with inverted dropout on hidden layers
                acts: list[np.ndarray] = [xb]
                pre_acts: list[np.ndarray] = []
                masks: list[np.ndarray | None] = []
                h = xb
                for li in range(n_layers):
                    z = h @ self._weights[li] + self._biases[li]
                    pre_acts.append(z)
                    if li < n_layers - 1:
                        h = _silu(z)
                        if drop > 0.0:
                            mask = (rng.random(h.shape) >= drop).astype(np.float64) / (1.0 - drop)
                            h = h * mask
                            masks.append(mask)
                        else:
                            masks.append(None)
                    else:
                        h = z
                        masks.append(None)
                    acts.append(h)

                # Smooth Pinball loss gradient wrt output
                r = yb - h
                sq = np.sqrt(r * r + eps * eps)
                dl_dr = (taus - 0.5) + 0.5 * (r / sq)
                grad_h = -(wb / (wb_sum * K)) * dl_dr

                # Backpropagation
                step += 1
                bc1 = 1.0 - beta1**step
                bc2 = 1.0 - beta2**step
                for li in range(n_layers - 1, -1, -1):
                    gw = acts[li].T @ grad_h
                    gb = np.sum(grad_h, axis=0)
                    if li > 0:
                        grad_prev = grad_h @ self._weights[li].T
                        m = masks[li - 1]
                        if m is not None:
                            grad_prev = grad_prev * m
                        grad_h = grad_prev * _silu_grad(pre_acts[li - 1])

                    # AdamW update (decoupled weight decay on matrices only)
                    m_w[li] = beta1 * m_w[li] + (1.0 - beta1) * gw
                    v_w[li] = beta2 * v_w[li] + (1.0 - beta2) * (gw * gw)
                    self._weights[li] *= 1.0 - lr * wd
                    self._weights[li] -= lr * (m_w[li] / bc1) / (np.sqrt(v_w[li] / bc2) + adam_eps)

                    m_b[li] = beta1 * m_b[li] + (1.0 - beta1) * gb
                    v_b[li] = beta2 * v_b[li] + (1.0 - beta2) * (gb * gb)
                    self._biases[li] -= lr * (m_b[li] / bc1) / (np.sqrt(v_b[li] / bc2) + adam_eps)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("MlpResidualModel has not been fitted")
        h = self._preprocess(X, fit_stats=False)
        n_layers = len(self._weights)
        for li in range(n_layers):
            z = h @ self._weights[li] + self._biases[li]
            h = _silu(z) if li < n_layers - 1 else z
        return h

    def estimate_compact_size_bytes(self) -> int:
        assert self._medians is not None
        n_params = 3 * self._medians.size
        for w, b in zip(self._weights, self._biases):
            n_params += w.size + b.size
        return 64 + n_params * 4

    def save(self, directory: str | Path) -> None:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        assert self._medians is not None and self._means is not None and self._stds is not None
        arrays: dict[str, np.ndarray] = {
            "medians": self._medians,
            "means": self._means,
            "stds": self._stds,
        }
        for i, (w, b) in enumerate(zip(self._weights, self._biases)):
            arrays[f"W{i}"] = w
            arrays[f"b{i}"] = b
        np.savez(out / "mlp_weights.npz", **arrays)
        meta = {
            "family": self.family,
            "config": self.config.to_dict(),
            "n_layers": len(self._weights),
            "feature_names": list(self._feature_names) if self._feature_names else None,
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> MlpResidualModel:
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        cfg_dict = dict(meta["config"])
        cfg_dict["hidden_sizes"] = tuple(cfg_dict["hidden_sizes"])
        cfg_dict["quantiles"] = tuple(cfg_dict["quantiles"])
        inst = cls(MlpResidualConfig(**cfg_dict))
        z = np.load(d / "mlp_weights.npz")
        inst._medians = z["medians"]
        inst._means = z["means"]
        inst._stds = z["stds"]
        n_layers = int(meta["n_layers"])
        inst._weights = [z[f"W{i}"] for i in range(n_layers)]
        inst._biases = [z[f"b{i}"] for i in range(n_layers)]
        inst._feature_names = tuple(meta["feature_names"]) if meta["feature_names"] else None
        return inst
