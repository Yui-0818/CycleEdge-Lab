# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Model bundle manifest.json contract, pure SHA-256 verification, and 5-gate Fail-Closed validator."""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import asdict, dataclass
from typing import Any, Collection

import numpy as np

from .piqb_v1 import (
    PIQB_HEADER_SIZE,
    PiqbBundle,
    PiqbFormatError,
    deserialize_piqb_v1,
    eval_oblivious_tree_f32,
)

SUPPORTED_BUNDLE_MAJOR = 1
DEFAULT_MAX_BUNDLE_BYTES = 204800  # 200 KB soft default (configurable per DECISIONS.md D-10)


class ManifestVerificationError(ValueError):
    """Raised when any of the 5 Fail-Closed bundle verification gates fails."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(f"[{reason_code}] {message}")
        self.reason_code = reason_code


@dataclass(frozen=True, slots=True)
class FeatureSchemaEntry:
    slot: int
    key: str
    source: str
    signal_kind: str
    required: bool
    nan_treatment: str
    missing_encoding: str
    family: str
    fallback_value: float | None = None


@dataclass(frozen=True, slots=True)
class CanarySelfTest:
    input_f32: tuple[float, ...]
    expected_raw_q: tuple[float, ...]
    tolerance: float = 1e-12


@dataclass(frozen=True, slots=True)
class BundleManifest:
    bundle_schema_version: str
    model_id: str
    model_version: str
    engine_id: str
    base_engine_id: str
    min_host_domain_semver: str
    max_host_domain_major: int
    tree_spec: dict[str, Any]
    feature_schema: tuple[FeatureSchemaEntry, ...]
    calibration_summary: dict[str, Any]
    artifacts: dict[str, Any]
    canary_self_test: CanarySelfTest
    provenance: dict[str, Any]

    def to_json(self, indent: int = 2) -> str:
        data = {
            "bundle_schema_version": self.bundle_schema_version,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "engine_id": self.engine_id,
            "base_engine_id": self.base_engine_id,
            "min_host_domain_semver": self.min_host_domain_semver,
            "max_host_domain_major": self.max_host_domain_major,
            "tree_spec": self.tree_spec,
            "feature_schema": [asdict(f) for f in self.feature_schema],
            "calibration_summary": self.calibration_summary,
            "artifacts": self.artifacts,
            "canary_self_test": {
                "input_f32": list(self.canary_self_test.input_f32),
                "expected_raw_q": list(self.canary_self_test.expected_raw_q),
                "tolerance": self.canary_self_test.tolerance,
            },
            "provenance": self.provenance,
        }
        return json.dumps(data, indent=indent)

    @classmethod
    def from_json(cls, raw: str) -> BundleManifest:
        d = json.loads(raw)
        entries = tuple(FeatureSchemaEntry(**item) for item in d["feature_schema"])
        c = d["canary_self_test"]
        canary = CanarySelfTest(
            input_f32=tuple(float(v) for v in c["input_f32"]),
            expected_raw_q=tuple(float(v) for v in c["expected_raw_q"]),
            tolerance=float(c.get("tolerance", 1e-12)),
        )
        return cls(
            bundle_schema_version=str(d["bundle_schema_version"]),
            model_id=str(d["model_id"]),
            model_version=str(d["model_version"]),
            engine_id=str(d["engine_id"]),
            base_engine_id=str(d["base_engine_id"]),
            min_host_domain_semver=str(d["min_host_domain_semver"]),
            max_host_domain_major=int(d["max_host_domain_major"]),
            tree_spec=dict(d["tree_spec"]),
            feature_schema=entries,
            calibration_summary=dict(d["calibration_summary"]),
            artifacts=dict(d["artifacts"]),
            canary_self_test=canary,
            provenance=dict(d["provenance"]),
        )


def compute_sha256_hex(data: bytes | bytearray | memoryview) -> str:
    """Compute lowercase 64-hex FIPS 180-4 SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def verify_sha256_constant_time(data: bytes | bytearray | memoryview, expected_hex: str) -> bool:
    """Constant-time SHA-256 digest verification."""
    actual = compute_sha256_hex(data)
    return hmac.compare_digest(actual, expected_hex.strip().lower())


def _parse_semver_major(version: str) -> int:
    parts = version.strip().split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise ManifestVerificationError("invalid_semver", f"Invalid SemVer: {version!r}")
    return int(parts[0])


def verify_bundle_fail_closed(
    manifest: BundleManifest,
    weights_bytes: bytes,
    *,
    registered_feature_keys: Collection[str] | None = None,
    max_bundle_bytes: int = DEFAULT_MAX_BUNDLE_BYTES,
) -> PiqbBundle:
    """Execute all 5 Fail-Closed loading gates (Blueprint §3.2) and return parsed PiqbBundle.

    Gate 1: Size bounds (`PIQB_HEADER_SIZE <= len <= max_bundle_bytes`).
    Gate 2: SemVer major compatibility & required feature registration.
    Gate 3: Constant-time SHA-256 verification against `manifest.artifacts["weights_sha256"]`.
    Gate 4: PIQB v1 header/alignment/finiteness/bucket-monotonicity & cross-check vs manifest.
    Gate 5: Canary self-test execution within `canary_self_test.tolerance` (default <= 1e-12).
    """
    # Gate 1: Size gate
    n_bytes = len(weights_bytes)
    if n_bytes < PIQB_HEADER_SIZE or n_bytes > max_bundle_bytes:
        raise ManifestVerificationError(
            "size_out_of_bounds",
            f"weights size {n_bytes} B outside [{PIQB_HEADER_SIZE}, {max_bundle_bytes}]",
        )
    expected_size = manifest.artifacts.get("weights_size_bytes")
    if expected_size is not None and int(expected_size) != n_bytes:
        raise ManifestVerificationError(
            "size_mismatch",
            f"manifest weights_size_bytes={expected_size} != actual={n_bytes}",
        )

    # Gate 2: SemVer & feature contract gate
    major = _parse_semver_major(manifest.bundle_schema_version)
    if major != SUPPORTED_BUNDLE_MAJOR:
        raise ManifestVerificationError(
            "unsupported_schema_major",
            f"bundle_schema_version major={major} != supported {SUPPORTED_BUNDLE_MAJOR}",
        )
    if registered_feature_keys is not None:
        reg_set = set(registered_feature_keys)
        for entry in manifest.feature_schema:
            if entry.required and entry.key not in reg_set:
                raise ManifestVerificationError(
                    "missing_required_feature",
                    f"Required feature {entry.key!r} (slot {entry.slot}) is not registered",
                )

    # Gate 3: Pure SHA-256 gate
    expected_sha = str(manifest.artifacts.get("weights_sha256", ""))
    if len(expected_sha) != 64 or not verify_sha256_constant_time(weights_bytes, expected_sha):
        raise ManifestVerificationError("sha256_mismatch", "weights.piqb SHA-256 verification failed")

    # Gate 4: Structural & numerical PIQB gate
    try:
        bundle = deserialize_piqb_v1(weights_bytes)
    except PiqbFormatError as exc:
        raise ManifestVerificationError("piqb_format_invalid", str(exc)) from exc

    if len(manifest.feature_schema) != bundle.num_features:
        raise ManifestVerificationError(
            "feature_count_mismatch",
            f"manifest has {len(manifest.feature_schema)} features, PIQB has {bundle.num_features}",
        )
    ts = manifest.tree_spec
    if int(ts.get("num_trees", bundle.num_trees)) != bundle.num_trees:
        raise ManifestVerificationError("tree_count_mismatch", "manifest num_trees != PIQB T")
    if int(ts.get("depth", bundle.depth)) != bundle.depth:
        raise ManifestVerificationError("depth_mismatch", "manifest depth != PIQB D")
    if len(ts.get("quantiles", [0] * bundle.num_heads)) != bundle.num_heads:
        raise ManifestVerificationError("head_count_mismatch", "manifest quantiles len != PIQB K")

    # Gate 5: Canary self-test
    canary = manifest.canary_self_test
    actual_q = eval_oblivious_tree_f32(bundle, canary.input_f32)
    expected_q = np.asarray(canary.expected_raw_q, dtype=np.float64)
    if actual_q.shape != expected_q.shape:
        raise ManifestVerificationError(
            "canary_shape_mismatch",
            f"canary output shape {actual_q.shape} != expected {expected_q.shape}",
        )
    max_err = float(np.max(np.abs(actual_q - expected_q)))
    if not np.isfinite(max_err) or max_err > canary.tolerance:
        raise ManifestVerificationError(
            "canary_failed",
            f"canary max_abs_err={max_err:.3e} > tolerance={canary.tolerance:.3e}",
        )

    return bundle
