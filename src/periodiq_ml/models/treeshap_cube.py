# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Oblivious Cube-Fold exact TreeSHAP & dual-channel attribution decomposition.

Implements Blueprint §2.4 & `05_pure_dart_tree_deploy.md` §4:
- Exploits oblivious tree symmetry (all nodes at depth d share feature f_d and threshold t_d).
- Collapses repeated features within a tree into M <= D unique feature slots (2^M subsets).
- Handles zero-weight empty leaves (`leaf_weight == 0`) with zero NaNs.
- Produces exact multi-head attributions matching Lundberg Alg-2 path-dependent TreeSHAP
  to <= 1e-12 (typically ~1e-15).
- Dual-channel exact closed-form additive decomposition for:
    (1) point residual offset `Delta_final`
    (2) calibrated 80% interval width `W_final`
- Also provides `lundberg_alg2_path_treeshap()` reference implementation for parity verification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from periodiq_ml.contracts.piqb_v1 import (
    LEAF_DTYPE_INT16_HEAD,
    NAN_MODE_AS_TRUE,
    PiqbBundle,
)

DEFAULT_FEATURE_FAMILIES: dict[str, str] = {
    "stat.lag1_dev": "recent_rhythm",
    "stat.sd_raw_eb": "variability",
    "stat.cld_med": "variability",
    "stat.n_eff": "history_depth",
    "stat.anom_rate": "variability",
    "profile.age_years": "age_prior",
    "profile.age_is_missing": "age_prior",
}


@dataclass(frozen=True)
class CubeFoldShapResult:
    """Multi-head exact TreeSHAP output for a single input sample."""

    phi: np.ndarray  # shape (F, K)
    base_value: np.ndarray  # shape (K,) — exact tree-weighted expectation
    prediction: np.ndarray  # shape (K,) — raw oblivious tree prediction (scale * sum + biases)
    additivity_error: float  # max |base_value + sum_f phi[f] - prediction|


@dataclass(frozen=True)
class DualChannelAttribution:
    """Closed-form dual-channel decomposition for point offset and 80% interval width."""

    point_base: float
    point_phi: np.ndarray  # shape (F,)
    point_total: float
    point_closure_err: float
    width_base_stat: float
    width_base_tree: float
    width_cqr_margin: float
    width_phi: np.ndarray  # shape (F,)
    width_total: float
    width_closure_err: float


def _leaf_values_f64(bundle: PiqbBundle) -> np.ndarray:
    if bundle.leaf_dtype == LEAF_DTYPE_INT16_HEAD:
        assert bundle.leaf_int16_scales is not None
        return bundle.leaf_values.astype(np.float64) * bundle.leaf_int16_scales[None, None, :]
    return bundle.leaf_values.astype(np.float64)


def _eval_split_bits(
    split_feats: np.ndarray,
    split_thrs: np.ndarray,
    nan_modes: Sequence[int],
    x_f32: np.ndarray,
) -> np.ndarray:
    """Return boolean/int array of length D indicating branch (0 or 1) at each depth."""
    D = split_feats.shape[0]
    bits = np.zeros(D, dtype=np.int64)
    for d in range(D):
        f = int(split_feats[d])
        xv = float(x_f32[f])
        thr = float(split_thrs[d])
        cond = (not (xv <= thr)) if nan_modes[f] == NAN_MODE_AS_TRUE else (xv > thr)
        bits[d] = 1 if cond else 0
    return bits


def _shapley_coeff_table(m: int) -> np.ndarray:
    """Return factorial Shapley weights w[s] = s! * (m - s - 1)! / m! for s = 0..m-1."""
    fact = [math.factorial(i) for i in range(m + 1)]
    denom = float(fact[m])
    return np.array([(fact[s] * fact[m - s - 1]) / denom for s in range(m)], dtype=np.float64)


def cube_fold_treeshap(
    bundle: PiqbBundle,
    x: Sequence[float] | np.ndarray,
    *,
    weights_override: np.ndarray | None = None,
) -> CubeFoldShapResult:
    """Compute exact multi-head TreeSHAP via Oblivious Cube-Fold subset expectation.

    Args:
        bundle: Parsed `PiqbBundle` (must have `leaf_weights` unless `weights_override` given).
        x: Input feature vector (length F), narrowed to IEEE-754 float32 internally.
        weights_override: Optional float64 leaf weights shape `(T, 2^D)` (for parity tests).
    """
    if weights_override is not None:
        all_w = np.asarray(weights_override, dtype=np.float64)
    elif bundle.leaf_weights is not None:
        all_w = bundle.leaf_weights.astype(np.float64)
    else:
        raise ValueError("Cube-Fold TreeSHAP requires bundle.leaf_weights or weights_override")

    x_f32 = np.asarray(x, dtype=np.float32)
    T, D, K, F = bundle.num_trees, bundle.depth, bundle.num_heads, bundle.num_features
    if x_f32.shape != (F,):
        raise ValueError(f"Expected input length {F}, got {x_f32.shape}")

    leaves_all = _leaf_values_f64(bundle)
    nan_modes = [fm.nan_mode for fm in bundle.feature_meta]

    phi = np.zeros((F, K), dtype=np.float64)
    base_val = np.zeros(K, dtype=np.float64)
    pred = np.zeros(K, dtype=np.float64)
    leaves_per_tree = 1 << D

    for t in range(T):
        s_feats = bundle.split_features[t]
        s_thrs = bundle.split_thresholds[t]
        w_tree = all_w[t]
        v_tree = leaves_all[t]  # (2^D, K)

        total_w = float(np.sum(w_tree))
        if total_w <= 0.0:
            continue

        bits = _eval_split_bits(s_feats, s_thrs, nan_modes, x_f32)
        active_leaf = int(np.sum(bits << np.arange(D, dtype=np.int64)))
        pred += v_tree[active_leaf]

        # Collapse repeated features in the same oblivious tree into unique feature groups
        uniq_feats: list[int] = []
        feat_pos: dict[int, int] = {}
        for d in range(D):
            f = int(s_feats[d])
            if f not in feat_pos:
                feat_pos[f] = len(uniq_feats)
                uniq_feats.append(f)

        M = len(uniq_feats)
        n_subsets = 1 << M
        cond_exp = np.zeros((n_subsets, K), dtype=np.float64)

        # Precompute depth -> unique feature index map
        depth_to_uf = np.array([feat_pos[int(s_feats[d])] for d in range(D)], dtype=np.int64)

        # Exact Cube-Fold path-dependent expectation E_path[v | S] for every subset S of unique features.
        # Key identity matching Lundberg Alg-1/Alg-2 exactly (~1e-15):
        #   - w_cube ALWAYS sums w0 + w1 at every depth (subtree marginal cover weight).
        #   - If f_d in S: val_cube picks the active half bits[d] with weight 1.
        #   - If f_d not in S: val_cube averages (w0*v0 + w1*v1)/(w0 + w1).
        for smask in range(n_subsets):
            val_cube = v_tree  # shape (2^D, K)
            w_cube = w_tree  # shape (2^D,)
            for d in range(D - 1, -1, -1):
                uf_idx = int(depth_to_uf[d])
                half = 1 << d
                v0 = val_cube[:half]
                v1 = val_cube[half:]
                w0 = w_cube[:half]
                w1 = w_cube[half:]
                ws = w0 + w1
                if smask & (1 << uf_idx):
                    val_cube = v1 if bits[d] else v0
                else:
                    safe_ws = np.where(ws > 0.0, ws, 1.0)
                    val_cube = np.where(
                        (ws > 0.0)[:, None],
                        (w0[:, None] * v0 + w1[:, None] * v1) / safe_ws[:, None],
                        0.0,
                    )
                w_cube = ws
            cond_exp[smask] = val_cube[0]

        base_val += cond_exp[0]
        coeffs = _shapley_coeff_table(M)
        for j, f in enumerate(uniq_feats):
            j_bit = 1 << j
            contrib = np.zeros(K, dtype=np.float64)
            for smask in range(n_subsets):
                if smask & j_bit:
                    continue
                s_sz = smask.bit_count()
                contrib += coeffs[s_sz] * (cond_exp[smask | j_bit] - cond_exp[smask])
            phi[f] += contrib

    # Apply global affine scale & biases
    scale = float(bundle.scale)
    biases = bundle.biases.astype(np.float64)
    phi *= scale
    base_val = scale * base_val + biases
    pred = scale * pred + biases
    err = float(np.max(np.abs(base_val + np.sum(phi, axis=0) - pred)))
    return CubeFoldShapResult(phi=phi, base_value=base_val, prediction=pred, additivity_error=err)


def _extend_path(
    pz: np.ndarray,
    po: np.ndarray,
    pi: np.ndarray,
    pw: np.ndarray,
    m: int,
    pz_new: float,
    po_new: float,
    feat_new: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Lundberg et al. (2020) Algorithm 2 EXTEND routine."""
    pz = pz.copy()
    po = po.copy()
    pi = pi.copy()
    pw = pw.copy()
    m += 1
    pz[m] = pz_new
    po[m] = po_new
    pi[m] = feat_new
    pw[m] = 1.0 if m == 0 else 0.0
    for i in range(m - 1, -1, -1):
        pw[i + 1] += po_new * pw[i] * (i + 1) / (m + 1)
        pw[i] = pz_new * pw[i] * (m - i) / (m + 1)
    return pz, po, pi, pw, m


def _unwind_path(
    pz: np.ndarray,
    po: np.ndarray,
    pi: np.ndarray,
    pw: np.ndarray,
    m: int,
    i_rem: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Lundberg et al. (2020) Algorithm 2 UNWIND routine."""
    pz = pz.copy()
    po = po.copy()
    pi = pi.copy()
    pw = pw.copy()
    t = pw[m]
    n = m + 1
    if po[i_rem] != 0.0:
        for j in range(m - 1, -1, -1):
            tmp = pw[j]
            pw[j] = t * n / ((j + 1) * po[i_rem])
            t = tmp - pw[j] * pz[i_rem] * (m - j) / n
    else:
        for j in range(m - 1, -1, -1):
            pw[j] = (pw[j] * n) / (pz[i_rem] * (m - j))
    for j in range(i_rem, m):
        pz[j] = pz[j + 1]
        po[j] = po[j + 1]
        pi[j] = pi[j + 1]
    return pz, po, pi, pw, m - 1


def _unwound_sum(
    pz: np.ndarray,
    po: np.ndarray,
    pw: np.ndarray,
    m: int,
    i_rem: int,
) -> float:
    """Lundberg et al. (2020) Algorithm 2 UNWOUNDPATHSUM routine."""
    t = pw[m]
    total = 0.0
    n = m + 1
    if po[i_rem] != 0.0:
        for j in range(m - 1, -1, -1):
            tmp = t * n / ((j + 1) * po[i_rem])
            total += tmp
            t = pw[j] - tmp * pz[i_rem] * (m - j) / n
    else:
        for j in range(m - 1, -1, -1):
            total += (pw[j] * n) / (pz[i_rem] * (m - j))
    return total


def lundberg_alg2_path_treeshap(
    bundle: PiqbBundle,
    x: Sequence[float] | np.ndarray,
    *,
    weights_override: np.ndarray | None = None,
) -> np.ndarray:
    """Reference Lundberg et al. (2020) Alg-2 TreeSHAP DP on an oblivious tree bundle.

    Returns array `phi` of shape `(F, K)` for exact parity testing against `cube_fold_treeshap`.
    """
    if weights_override is not None:
        all_w = np.asarray(weights_override, dtype=np.float64)
    elif bundle.leaf_weights is not None:
        all_w = bundle.leaf_weights.astype(np.float64)
    else:
        raise ValueError("Requires leaf_weights or weights_override")

    x_f32 = np.asarray(x, dtype=np.float32)
    T, D, K, F = bundle.num_trees, bundle.depth, bundle.num_heads, bundle.num_features
    leaves_all = _leaf_values_f64(bundle)
    nan_modes = [fm.nan_mode for fm in bundle.feature_meta]
    phi = np.zeros((F, K), dtype=np.float64)

    for t in range(T):
        s_feats = bundle.split_features[t]
        s_thrs = bundle.split_thresholds[t]
        w_tree = all_w[t]
        v_tree = leaves_all[t]
        if float(np.sum(w_tree)) <= 0.0:
            continue
        bits = _eval_split_bits(s_feats, s_thrs, nan_modes, x_f32)

        def _subtree_weight(depth: int, prefix_idx: int) -> float:
            rem = D - depth
            lo = prefix_idx
            step = 1 << depth
            total = 0.0
            for k_idx in range(1 << rem):
                total += float(w_tree[lo + (k_idx * step)])
            return total

        def _recurse(
            depth: int,
            prefix_idx: int,
            pz: np.ndarray,
            po: np.ndarray,
            pi: np.ndarray,
            pw: np.ndarray,
            m: int,
            pz_in: float,
            po_in: float,
            feat_in: int,
        ) -> None:
            pz, po, pi, pw, m = _extend_path(pz, po, pi, pw, m, pz_in, po_in, feat_in)
            if depth == D:
                leaf_v = v_tree[prefix_idx]
                for i in range(1, m + 1):
                    w_sum = _unwound_sum(pz, po, pw, m, i)
                    phi[int(pi[i])] += w_sum * (po[i] - pz[i]) * leaf_v
                return

            f = int(s_feats[depth])
            hot_bit = int(bits[depth])
            bit_val = 1 << depth
            idx_0 = prefix_idx
            idx_1 = prefix_idx | bit_val
            w0 = _subtree_weight(depth + 1, idx_0)
            w1 = _subtree_weight(depth + 1, idx_1)
            rj = w0 + w1
            if rj <= 0.0:
                return

            h_idx, c_idx = (idx_1, idx_0) if hot_bit == 1 else (idx_0, idx_1)
            rh, rc = (w1, w0) if hot_bit == 1 else (w0, w1)

            iz = 1.0
            io = 1.0
            k_found = -1
            for i in range(1, m + 1):
                if int(pi[i]) == f:
                    k_found = i
                    break
            if k_found >= 0:
                iz = pz[k_found]
                io = po[k_found]
                pz, po, pi, pw, m = _unwind_path(pz, po, pi, pw, m, k_found)

            # Traverse hot branch whenever rh > 0 OR io != 0 (avoids 0/0 when cold ancestor meets rh==0)
            if rh > 0.0 or io != 0.0:
                _recurse(depth + 1, h_idx, pz, po, pi, pw, m, iz * rh / rj, io, f)
            if rc > 0.0:
                _recurse(depth + 1, c_idx, pz, po, pi, pw, m, iz * rc / rj, 0.0, f)

        max_m = D + 2
        _recurse(
            0,
            0,
            np.zeros(max_m, dtype=np.float64),
            np.zeros(max_m, dtype=np.float64),
            np.full(max_m, -1, dtype=np.int64),
            np.zeros(max_m, dtype=np.float64),
            -1,
            1.0,
            1.0,
            -1,
        )

    return phi * float(bundle.scale)


def dual_channel_shap_decomposition(
    shap_result: CubeFoldShapResult,
    *,
    g_gate: float,
    w_ml: float,
    rho_clamp_50: float,
    w_stat: float,
    c_scale: float,
    q_lo_cqr_factor: float,
    q_hi_cqr_factor: float,
    w_pre_width: float,
    perm_raw: tuple[int, int, int] = (0, 1, 2),
) -> DualChannelAttribution:
    """Closed-form dual-channel decomposition of point offset and 80% interval width.

    Matches `05_pure_dart_tree_deploy.md` §4.2 exact identities:
      Delta_final = gamma_pt * E[q_50] + sum_j gamma_pt * phi_j^(q_50)
      W_final     = (1 - g) * W_stat + g * c_b * E[w_tree]
                    + sum_j g * c_b * (phi_j^(q_hi) - phi_j^(q_lo)) + g * (Q_lo + Q_hi) * w_pre
    If Chernozhukov sort #1 swapped heads, `perm_raw` aligns phi vectors accordingly.
    """
    lo_idx, mid_idx, hi_idx = perm_raw
    gamma_pt = rho_clamp_50 * w_ml
    point_base = gamma_pt * float(shap_result.base_value[mid_idx])
    point_phi = gamma_pt * shap_result.phi[:, mid_idx]
    point_total = gamma_pt * float(shap_result.prediction[mid_idx])
    point_err = abs((point_base + float(np.sum(point_phi))) - point_total)

    base_tree_w = float(shap_result.base_value[hi_idx] - shap_result.base_value[lo_idx])
    pred_tree_w = float(shap_result.prediction[hi_idx] - shap_result.prediction[lo_idx])
    width_base_stat = (1.0 - g_gate) * w_stat
    width_base_tree = g_gate * c_scale * base_tree_w
    width_cqr_margin = g_gate * (q_lo_cqr_factor + q_hi_cqr_factor) * w_pre_width
    width_phi = g_gate * c_scale * (shap_result.phi[:, hi_idx] - shap_result.phi[:, lo_idx])
    width_total = width_base_stat + g_gate * c_scale * pred_tree_w + width_cqr_margin
    width_err = abs((width_base_stat + width_base_tree + width_cqr_margin + float(np.sum(width_phi))) - width_total)

    return DualChannelAttribution(
        point_base=point_base,
        point_phi=point_phi,
        point_total=point_total,
        point_closure_err=float(point_err),
        width_base_stat=width_base_stat,
        width_base_tree=width_base_tree,
        width_cqr_margin=width_cqr_margin,
        width_phi=width_phi,
        width_total=width_total,
        width_closure_err=float(width_err),
    )


def aggregate_by_family(
    values: np.ndarray,
    feature_keys: Sequence[str],
    family_map: Mapping[str, str] | None = None,
) -> dict[str, float]:
    """Sum per-feature SHAP contributions into human-readable semantic feature families."""
    fmap = family_map or DEFAULT_FEATURE_FAMILIES
    out: dict[str, float] = {}
    for key, val in zip(feature_keys, np.asarray(values, dtype=np.float64).tolist()):
        fam = fmap.get(key, "other")
        out[fam] = out.get(fam, 0.0) + float(val)
    return out
