# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""PIQB v1 aligned Little-Endian binary serializer, deserializer, and f32 evaluator.

Implements Blueprint §3.1 & Conflict Resolution #7:
- Supports arbitrary (T, D, K, F, B) dimensions without hardcoding T=100, D=4.
- Default FP32 thresholds + FP32 leaf values (leaf_dtype = 2), plus FP16 (0) and INT16_HEAD (1).
- CalibrationCQR global slot 0 is `lambda_var` (default 0.20), replacing redundant `c_k`.
- Strict 8/4/2-byte alignment invariants matching Dart TypedData zero-copy view rules.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Sequence

import numpy as np

PIQB_MAGIC = b"PIQB"
PIQB_FORMAT_VER = 1
PIQB_HEADER_SIZE = 64

FLAG_HAS_LEAF_WEIGHTS = 1 << 0
FLAG_HAS_SHAP_LUT = 1 << 1

TREE_TYPE_CATBOOST_OBLIVIOUS = 0
TREE_TYPE_XGBOOST_MULTI_OUTPUT = 1

LEAF_DTYPE_FP16 = 0
LEAF_DTYPE_INT16_HEAD = 1
LEAF_DTYPE_FP32 = 2

NAN_MODE_AS_IS = 0
NAN_MODE_AS_FALSE = 1
NAN_MODE_AS_TRUE = 2

# FixedHeader: 4s + 3H + 6B + 7I + 3I + 8s = 4+6+6+28+12+8 = 64 bytes
_HEADER_STRUCT = struct.Struct("<4sHHHBBBBBB7IIII8s")
_FEATURE_META_STRUCT = struct.Struct("<BBBBfff")
_BUCKET_STRUCT = struct.Struct("<dddd")
_GLOBAL_CAL_STRUCT = struct.Struct("<8d")

assert _HEADER_STRUCT.size == PIQB_HEADER_SIZE
assert _FEATURE_META_STRUCT.size == 16
assert _BUCKET_STRUCT.size == 32
assert _GLOBAL_CAL_STRUCT.size == 64


class PiqbFormatError(ValueError):
    """Raised when a PIQB v1 binary stream violates header, alignment, or finiteness contracts."""


@dataclass(frozen=True, slots=True)
class FeatureMeta:
    feat_slot: int
    nan_mode: int  # 0=AsIs, 1=AsFalse, 2=AsTrue
    signal_kind: int  # 0=numeric, 1=flag, 2=category
    flags: int  # bit0=optional
    valid_min: float
    valid_max: float
    fallback_val: float  # NaN allowed for missing fallback


@dataclass(frozen=True, slots=True)
class CalibrationBucket:
    center: float
    c_scale: float
    q_lo: float
    q_hi: float


@dataclass(frozen=True, slots=True)
class CalibrationCQR:
    buckets: tuple[CalibrationBucket, ...]
    # 8 global hyperparameters (Conflict Resolution #7: slot 0 is lambda_var)
    lambda_var: float = 0.20
    sigma_floor_ratio: float = 0.55
    clamp_sigma_mult: float = 1.5
    n_low: float = 2.0
    n_high: float = 7.0
    z_alpha: float = 1.2815515655446004
    gating_mode: float = 1.0  # 0.0=linear, 1.0=cubic_hermite_n_eff
    reserved: float = 0.0


@dataclass(frozen=True)
class PiqbBundle:
    """In-memory representation of a PIQB v1 model bundle."""

    num_trees: int  # T
    depth: int  # D
    num_heads: int  # K
    num_features: int  # F
    tree_type: int  # 0=CatBoost Oblivious, 1=XGBoost
    leaf_dtype: int  # 0=FP16, 1=INT16_HEAD, 2=FP32
    scale: float
    biases: np.ndarray  # float64, shape (K,)
    base_expectation: np.ndarray  # float64, shape (K,)
    feature_meta: tuple[FeatureMeta, ...]  # length F
    calibration: CalibrationCQR
    split_thresholds: np.ndarray  # float32, shape (T, D)
    leaf_values: np.ndarray  # float32/float16/int16, shape (T, 2^D, K)
    split_features: np.ndarray  # uint8, shape (T, D)
    leaf_weights: np.ndarray | None = None  # uint16, shape (T, 2^D)
    leaf_int16_scales: np.ndarray | None = None  # float64, shape (K,) when leaf_dtype == 1


def _align_up(offset: int, align: int) -> int:
    rem = offset % align
    return offset if rem == 0 else offset + (align - rem)


def _check_finite_array(name: str, arr: np.ndarray) -> None:
    if not np.all(np.isfinite(arr)):
        raise PiqbFormatError(f"Non-finite values detected in {name}")


def _validate_bundle(bundle: PiqbBundle) -> None:
    T, D, K, F = bundle.num_trees, bundle.depth, bundle.num_heads, bundle.num_features
    B = len(bundle.calibration.buckets)
    if T <= 0 or T > 65535:
        raise PiqbFormatError(f"Invalid num_trees T={T}")
    if D <= 0 or D > 12:
        raise PiqbFormatError(f"Invalid depth D={D} (must be 1..12)")
    if K <= 0 or K > 255:
        raise PiqbFormatError(f"Invalid num_heads K={K}")
    if F <= 0 or F > 255:
        raise PiqbFormatError(f"Invalid num_features F={F}")
    if B <= 0 or B > 255:
        raise PiqbFormatError(f"Invalid num_buckets B={B}")
    if bundle.tree_type not in (TREE_TYPE_CATBOOST_OBLIVIOUS, TREE_TYPE_XGBOOST_MULTI_OUTPUT):
        raise PiqbFormatError(f"Unsupported tree_type={bundle.tree_type}")
    if bundle.leaf_dtype not in (LEAF_DTYPE_FP16, LEAF_DTYPE_INT16_HEAD, LEAF_DTYPE_FP32):
        raise PiqbFormatError(f"Unsupported leaf_dtype={bundle.leaf_dtype}")

    if not math.isfinite(bundle.scale):
        raise PiqbFormatError(f"Non-finite scale: {bundle.scale}")
    if bundle.biases.shape != (K,):
        raise PiqbFormatError(f"biases shape {bundle.biases.shape} != ({K},)")
    if bundle.base_expectation.shape != (K,):
        raise PiqbFormatError(f"base_expectation shape {bundle.base_expectation.shape} != ({K},)")
    _check_finite_array("biases", bundle.biases)
    _check_finite_array("base_expectation", bundle.base_expectation)

    if len(bundle.feature_meta) != F:
        raise PiqbFormatError(f"feature_meta length {len(bundle.feature_meta)} != F={F}")
    for idx, fm in enumerate(bundle.feature_meta):
        if fm.feat_slot != idx:
            raise PiqbFormatError(f"feature_meta[{idx}].feat_slot={fm.feat_slot} != {idx}")
        if fm.nan_mode not in (NAN_MODE_AS_IS, NAN_MODE_AS_FALSE, NAN_MODE_AS_TRUE):
            raise PiqbFormatError(f"Invalid nan_mode={fm.nan_mode} at slot {idx}")
        if not (math.isfinite(fm.valid_min) and math.isfinite(fm.valid_max)):
            raise PiqbFormatError(f"Non-finite valid range at slot {idx}")

    prev_center = -math.inf
    for b_idx, b in enumerate(bundle.calibration.buckets):
        vals = (b.center, b.c_scale, b.q_lo, b.q_hi)
        if not all(math.isfinite(v) for v in vals):
            raise PiqbFormatError(f"Non-finite calibration bucket {b_idx}")
        if b.center <= prev_center:
            raise PiqbFormatError(f"Bucket centers must be strictly increasing at index {b_idx}")
        prev_center = b.center

    cal = bundle.calibration
    cal_globals = (
        cal.lambda_var,
        cal.sigma_floor_ratio,
        cal.clamp_sigma_mult,
        cal.n_low,
        cal.n_high,
        cal.z_alpha,
        cal.gating_mode,
        cal.reserved,
    )
    if not all(math.isfinite(v) for v in cal_globals):
        raise PiqbFormatError("Non-finite global calibration hyperparameters")

    leaves_per_tree = 1 << D
    if bundle.split_thresholds.shape != (T, D):
        raise PiqbFormatError(f"split_thresholds shape {bundle.split_thresholds.shape} != ({T}, {D})")
    _check_finite_array("split_thresholds", bundle.split_thresholds)

    if bundle.leaf_values.shape != (T, leaves_per_tree, K):
        raise PiqbFormatError(
            f"leaf_values shape {bundle.leaf_values.shape} != ({T}, {leaves_per_tree}, {K})"
        )
    if bundle.leaf_dtype in (LEAF_DTYPE_FP16, LEAF_DTYPE_FP32):
        _check_finite_array("leaf_values", bundle.leaf_values)
    elif bundle.leaf_dtype == LEAF_DTYPE_INT16_HEAD:
        if bundle.leaf_int16_scales is None or bundle.leaf_int16_scales.shape != (K,):
            raise PiqbFormatError("INT16_HEAD requires leaf_int16_scales of shape (K,)")
        _check_finite_array("leaf_int16_scales", bundle.leaf_int16_scales)

    if bundle.leaf_weights is not None:
        if bundle.leaf_weights.shape != (T, leaves_per_tree):
            raise PiqbFormatError(
                f"leaf_weights shape {bundle.leaf_weights.shape} != ({T}, {leaves_per_tree})"
            )

    if bundle.split_features.shape != (T, D):
        raise PiqbFormatError(f"split_features shape {bundle.split_features.shape} != ({T}, {D})")
    if np.any(bundle.split_features >= F):
        raise PiqbFormatError(f"split_features contains out-of-range slot >= F={F}")


def serialize_piqb_v1(bundle: PiqbBundle) -> bytes:
    """Serialize a `PiqbBundle` into strictly aligned Little-Endian PIQB v1 bytes."""
    _validate_bundle(bundle)

    T, D, K, F = bundle.num_trees, bundle.depth, bundle.num_heads, bundle.num_features
    B = len(bundle.calibration.buckets)
    has_weights = bundle.leaf_weights is not None
    flags = FLAG_HAS_LEAF_WEIGHTS if has_weights else 0

    # Segment 1: GlobalAffine (8B aligned)
    seg1_parts = [
        struct.pack("<d", float(bundle.scale)),
        np.ascontiguousarray(bundle.biases, dtype="<f8").tobytes(),
        np.ascontiguousarray(bundle.base_expectation, dtype="<f8").tobytes(),
    ]
    seg1 = b"".join(seg1_parts)

    # Segment 2: FeatureMeta (4B aligned, each 16B)
    seg2 = b"".join(
        _FEATURE_META_STRUCT.pack(
            fm.feat_slot,
            fm.nan_mode,
            fm.signal_kind,
            fm.flags,
            float(fm.valid_min),
            float(fm.valid_max),
            float(fm.fallback_val),
        )
        for fm in bundle.feature_meta
    )

    # Segment 3: CalibrationCQR (8B aligned)
    cal = bundle.calibration
    seg3_parts = [
        _BUCKET_STRUCT.pack(b.center, b.c_scale, b.q_lo, b.q_hi) for b in cal.buckets
    ]
    seg3_parts.append(
        _GLOBAL_CAL_STRUCT.pack(
            cal.lambda_var,
            cal.sigma_floor_ratio,
            cal.clamp_sigma_mult,
            cal.n_low,
            cal.n_high,
            cal.z_alpha,
            cal.gating_mode,
            cal.reserved,
        )
    )
    seg3 = b"".join(seg3_parts)

    # Segment 4: SplitThresholds (4B aligned, native float32)
    seg4 = np.ascontiguousarray(bundle.split_thresholds, dtype="<f4").tobytes()

    # Segment 5: LeafValues (8B aligned)
    if bundle.leaf_dtype == LEAF_DTYPE_FP32:
        seg5 = np.ascontiguousarray(bundle.leaf_values, dtype="<f4").tobytes()
    elif bundle.leaf_dtype == LEAF_DTYPE_FP16:
        seg5 = np.ascontiguousarray(bundle.leaf_values, dtype="<f2").tobytes()
    else:
        assert bundle.leaf_int16_scales is not None
        seg5 = (
            np.ascontiguousarray(bundle.leaf_int16_scales, dtype="<f8").tobytes()
            + np.ascontiguousarray(bundle.leaf_values, dtype="<i2").tobytes()
        )

    # Segment 6: LeafWeights (2B aligned, optional)
    seg6 = (
        np.ascontiguousarray(bundle.leaf_weights, dtype="<u2").tobytes()
        if has_weights and bundle.leaf_weights is not None
        else b""
    )

    # Segment 7: SplitFeatures (1B aligned)
    seg7 = np.ascontiguousarray(bundle.split_features, dtype="<u1").tobytes()

    # Compute exact aligned offsets
    off1 = _align_up(PIQB_HEADER_SIZE, 8)
    off2 = _align_up(off1 + len(seg1), 4)
    off3 = _align_up(off2 + len(seg2), 8)
    off4 = _align_up(off3 + len(seg3), 4)
    off5 = _align_up(off4 + len(seg4), 8)
    off6 = _align_up(off5 + len(seg5), 2) if has_weights else 0
    end5_or_6 = (off6 + len(seg6)) if has_weights else (off5 + len(seg5))
    off7 = end5_or_6
    raw_end = off7 + len(seg7)
    total_bytes = _align_up(raw_end, 8)

    header = _HEADER_STRUCT.pack(
        PIQB_MAGIC,
        PIQB_FORMAT_VER,
        flags,
        T,
        D,
        K,
        F,
        bundle.tree_type,
        bundle.leaf_dtype,
        B,
        off1,
        off2,
        off3,
        off4,
        off5,
        off6,
        off7,
        total_bytes,
        0,  # off_shap_lut
        0,  # len_shap_lut
        b"\x00" * 8,
    )

    buf = bytearray(total_bytes)
    buf[0:PIQB_HEADER_SIZE] = header
    buf[off1 : off1 + len(seg1)] = seg1
    buf[off2 : off2 + len(seg2)] = seg2
    buf[off3 : off3 + len(seg3)] = seg3
    buf[off4 : off4 + len(seg4)] = seg4
    buf[off5 : off5 + len(seg5)] = seg5
    if has_weights:
        buf[off6 : off6 + len(seg6)] = seg6
    buf[off7 : off7 + len(seg7)] = seg7
    return bytes(buf)


def deserialize_piqb_v1(data: bytes | bytearray | memoryview) -> PiqbBundle:
    """Parse and strictly validate a PIQB v1 binary buffer."""
    view = memoryview(data)
    if len(view) < PIQB_HEADER_SIZE:
        raise PiqbFormatError(f"Buffer too small ({len(view)} B < {PIQB_HEADER_SIZE} B)")

    (
        magic,
        format_ver,
        flags,
        T,
        D,
        K,
        F,
        tree_type,
        leaf_dtype,
        B,
        off1,
        off2,
        off3,
        off4,
        off5,
        off6,
        off7,
        total_bytes,
        _off_shap_lut,
        _len_shap_lut,
        _reserved,
    ) = _HEADER_STRUCT.unpack_from(view, 0)

    if magic != PIQB_MAGIC:
        raise PiqbFormatError(f"Invalid magic: {magic!r} != {PIQB_MAGIC!r}")
    if format_ver != PIQB_FORMAT_VER:
        raise PiqbFormatError(f"Unsupported PIQB format_ver={format_ver}")
    if total_bytes != len(view):
        raise PiqbFormatError(f"Length mismatch: header total_bytes={total_bytes}, actual={len(view)}")
    if total_bytes % 8 != 0:
        raise PiqbFormatError(f"total_bytes={total_bytes} is not 8-byte aligned")

    has_weights = bool(flags & FLAG_HAS_LEAF_WEIGHTS)
    leaves_per_tree = 1 << D

    # Alignment checks matching Dart TypedData view invariants
    if off1 < PIQB_HEADER_SIZE or off1 % 8 != 0:
        raise PiqbFormatError(f"off1={off1} violates 8-byte alignment")
    if off2 % 4 != 0:
        raise PiqbFormatError(f"off2={off2} violates 4-byte alignment")
    if off3 % 8 != 0:
        raise PiqbFormatError(f"off3={off3} violates 8-byte alignment")
    if off4 % 4 != 0:
        raise PiqbFormatError(f"off4={off4} violates 4-byte alignment")
    if off5 % 8 != 0:
        raise PiqbFormatError(f"off5={off5} violates 8-byte alignment")
    if has_weights and off6 % 2 != 0:
        raise PiqbFormatError(f"off6={off6} violates 2-byte alignment")

    # Expected segment byte sizes
    len1 = (1 + 2 * K) * 8
    len2 = F * 16
    len3 = (4 * B + 8) * 8
    len4 = T * D * 4
    if leaf_dtype == LEAF_DTYPE_FP32:
        len5 = T * leaves_per_tree * K * 4
    elif leaf_dtype == LEAF_DTYPE_FP16:
        len5 = T * leaves_per_tree * K * 2
    elif leaf_dtype == LEAF_DTYPE_INT16_HEAD:
        len5 = K * 8 + T * leaves_per_tree * K * 2
    else:
        raise PiqbFormatError(f"Unsupported leaf_dtype={leaf_dtype}")
    len6 = (T * leaves_per_tree * 2) if has_weights else 0
    len7 = T * D

    # Bounds and non-overlap monotonicity checks
    if off1 + len1 > off2:
        raise PiqbFormatError("Segment 1 overlaps Segment 2")
    if off2 + len2 > off3:
        raise PiqbFormatError("Segment 2 overlaps Segment 3")
    if off3 + len3 > off4:
        raise PiqbFormatError("Segment 3 overlaps Segment 4")
    if off4 + len4 > off5:
        raise PiqbFormatError("Segment 4 overlaps Segment 5")
    if has_weights:
        if off5 + len5 > off6:
            raise PiqbFormatError("Segment 5 overlaps Segment 6")
        if off6 + len6 > off7:
            raise PiqbFormatError("Segment 6 overlaps Segment 7")
    else:
        if off5 + len5 > off7:
            raise PiqbFormatError("Segment 5 overlaps Segment 7")
    if off7 + len7 > total_bytes:
        raise PiqbFormatError("Segment 7 exceeds total_bytes")

    # Decode Segment 1: GlobalAffine
    g_aff = np.frombuffer(view[off1 : off1 + len1], dtype="<f8").copy()
    scale = float(g_aff[0])
    biases = g_aff[1 : 1 + K]
    base_expectation = g_aff[1 + K : 1 + 2 * K]

    # Decode Segment 2: FeatureMeta
    feature_meta: list[FeatureMeta] = []
    for i in range(F):
        slot, nan_mode, sig_kind, f_flags, vmin, vmax, fback = _FEATURE_META_STRUCT.unpack_from(
            view, off2 + i * 16
        )
        feature_meta.append(FeatureMeta(slot, nan_mode, sig_kind, f_flags, vmin, vmax, fback))

    # Decode Segment 3: CalibrationCQR
    buckets: list[CalibrationBucket] = []
    for b_idx in range(B):
        c, cs, qlo, qhi = _BUCKET_STRUCT.unpack_from(view, off3 + b_idx * 32)
        buckets.append(CalibrationBucket(c, cs, qlo, qhi))
    g_cal = _GLOBAL_CAL_STRUCT.unpack_from(view, off3 + B * 32)
    calibration = CalibrationCQR(
        buckets=tuple(buckets),
        lambda_var=g_cal[0],
        sigma_floor_ratio=g_cal[1],
        clamp_sigma_mult=g_cal[2],
        n_low=g_cal[3],
        n_high=g_cal[4],
        z_alpha=g_cal[5],
        gating_mode=g_cal[6],
        reserved=g_cal[7],
    )

    # Decode Segment 4: SplitThresholds
    split_thresholds = np.frombuffer(view[off4 : off4 + len4], dtype="<f4").reshape(T, D).copy()

    # Decode Segment 5: LeafValues
    leaf_int16_scales: np.ndarray | None = None
    if leaf_dtype == LEAF_DTYPE_FP32:
        leaf_values = (
            np.frombuffer(view[off5 : off5 + len5], dtype="<f4")
            .reshape(T, leaves_per_tree, K)
            .copy()
        )
    elif leaf_dtype == LEAF_DTYPE_FP16:
        leaf_values = (
            np.frombuffer(view[off5 : off5 + len5], dtype="<f2")
            .reshape(T, leaves_per_tree, K)
            .copy()
        )
    else:
        leaf_int16_scales = np.frombuffer(view[off5 : off5 + K * 8], dtype="<f8").copy()
        leaf_values = (
            np.frombuffer(view[off5 + K * 8 : off5 + len5], dtype="<i2")
            .reshape(T, leaves_per_tree, K)
            .copy()
        )

    # Decode Segment 6: LeafWeights
    leaf_weights: np.ndarray | None = None
    if has_weights:
        leaf_weights = (
            np.frombuffer(view[off6 : off6 + len6], dtype="<u2")
            .reshape(T, leaves_per_tree)
            .copy()
        )

    # Decode Segment 7: SplitFeatures
    split_features = np.frombuffer(view[off7 : off7 + len7], dtype="<u1").reshape(T, D).copy()

    bundle = PiqbBundle(
        num_trees=T,
        depth=D,
        num_heads=K,
        num_features=F,
        tree_type=tree_type,
        leaf_dtype=leaf_dtype,
        scale=scale,
        biases=biases,
        base_expectation=base_expectation,
        feature_meta=tuple(feature_meta),
        calibration=calibration,
        split_thresholds=split_thresholds,
        leaf_values=leaf_values,
        split_features=split_features,
        leaf_weights=leaf_weights,
        leaf_int16_scales=leaf_int16_scales,
    )
    _validate_bundle(bundle)
    return bundle


def eval_oblivious_tree_f32(bundle: PiqbBundle, x: Sequence[float] | np.ndarray) -> np.ndarray:
    """Evaluate a CatBoost oblivious tree PIQB bundle with exact binary32 narrowing & NaN routing.

    Matches Dart `evalCatBoostOblivious` bit-for-bit:
    - Input features narrowed to IEEE-754 float32 (`np.float32`).
    - Depth `d` maps to bit `1 << d` (LSB depth 0).
    - `AsTrue` (2): `not (xv <= thr)` routes NaN -> 1.
    - `AsFalse` (1) / `AsIs` (0): `xv > thr` routes NaN -> 0.
    - Sequential float64 accumulation across trees, then `scale * sum + biases`.
    """
    if bundle.tree_type != TREE_TYPE_CATBOOST_OBLIVIOUS:
        raise PiqbFormatError(f"eval_oblivious_tree_f32 requires tree_type=0, got {bundle.tree_type}")
    x_f32 = np.asarray(x, dtype=np.float32)
    if x_f32.shape != (bundle.num_features,):
        raise ValueError(f"Expected input length {bundle.num_features}, got {x_f32.shape}")

    nan_modes = [fm.nan_mode for fm in bundle.feature_meta]
    K = bundle.num_heads
    if bundle.leaf_dtype == LEAF_DTYPE_INT16_HEAD:
        assert bundle.leaf_int16_scales is not None
        leaves_f64 = bundle.leaf_values.astype(np.float64) * bundle.leaf_int16_scales[None, None, :]
    else:
        leaves_f64 = bundle.leaf_values.astype(np.float64)

    out = np.zeros(K, dtype=np.float64)
    for t in range(bundle.num_trees):
        leaf_idx = 0
        for d in range(bundle.depth):
            f = int(bundle.split_features[t, d])
            xv = float(x_f32[f])
            thr = float(bundle.split_thresholds[t, d])
            if nan_modes[f] == NAN_MODE_AS_TRUE:
                cond = not (xv <= thr)
            else:
                cond = xv > thr
            if cond:
                leaf_idx |= 1 << d
        for k in range(K):
            out[k] += float(leaves_f64[t, leaf_idx, k])

    for k in range(K):
        out[k] = bundle.scale * out[k] + float(bundle.biases[k])
    return out
