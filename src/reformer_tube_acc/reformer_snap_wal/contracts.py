"""SQLite WAL boundary policy ledger, checkpoint snapshot, and rollback contracts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


class LedgerConflictError(RuntimeError):
    """Raised on optimistic lock revision mismatch, frozen batch, or payload collision."""


class LedgerNotFoundError(LookupError):
    """Raised when a target revision, policy version, or batch record does not exist."""


@dataclass(frozen=True)
class BoundaryPolicy:
    """Versioned thermal boundary, scaling anchor, and clipping policy."""

    policy_version: str
    lr_base: float
    lr_decay: float
    l1_clip_norm: float
    huber_delta: float
    temp_alarm_c: float
    long_tail_z: float
    trip_z: float
    min_scale_floor: float
    max_parity_delta: float
    late_grace_ms: int
    sentinels: tuple[float, ...]
    feature_anchors: tuple[float, float, float, float, float]
    policy_digest: str = ""

    def __post_init__(self) -> None:
        if not self.policy_digest:
            object.__setattr__(self, "policy_digest", compute_policy_digest(self))

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "lr_base": self.lr_base,
            "lr_decay": self.lr_decay,
            "l1_clip_norm": self.l1_clip_norm,
            "huber_delta": self.huber_delta,
            "temp_alarm_c": self.temp_alarm_c,
            "long_tail_z": self.long_tail_z,
            "trip_z": self.trip_z,
            "min_scale_floor": self.min_scale_floor,
            "max_parity_delta": self.max_parity_delta,
            "late_grace_ms": self.late_grace_ms,
            "sentinels": list(self.sentinels),
            "feature_anchors": list(self.feature_anchors),
            "policy_digest": self.policy_digest,
        }


def compute_policy_digest(policy: BoundaryPolicy) -> str:
    """Compute a deterministic SHA-256 digest over all boundary policy fields."""
    payload = {
        "policy_version": policy.policy_version,
        "lr_base": policy.lr_base,
        "lr_decay": policy.lr_decay,
        "l1_clip_norm": policy.l1_clip_norm,
        "huber_delta": policy.huber_delta,
        "temp_alarm_c": policy.temp_alarm_c,
        "long_tail_z": policy.long_tail_z,
        "trip_z": policy.trip_z,
        "min_scale_floor": policy.min_scale_floor,
        "max_parity_delta": policy.max_parity_delta,
        "late_grace_ms": policy.late_grace_ms,
        "sentinels": list(policy.sentinels),
        "feature_anchors": list(policy.feature_anchors),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_payload_sha256(payload: Any) -> str:
    """Compute deterministic payload hash for batch idempotency verification."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class CheckpointSnapshot:
    """Persisted model state snapshot bound to a revision and boundary policy."""

    revision: int
    policy_version: str
    policy_digest: str
    weights: tuple[float, float, float, float, float]
    bias: float
    grad_accum: tuple[float, float, float, float, float]
    step: int
    overtemp_trip_active: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "policy_version": self.policy_version,
            "policy_digest": self.policy_digest,
            "weights": list(self.weights),
            "bias": self.bias,
            "grad_accum": list(self.grad_accum),
            "step": self.step,
            "overtemp_trip_active": self.overtemp_trip_active,
        }


@dataclass(frozen=True)
class BatchCommitResult:
    """Outcome of a transactional batch commit or idempotent replay."""

    batch_id: str
    status: str
    revision: int
    policy_version: str
    deduplicated: bool
    frozen: bool


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of a revision rollback or batch retraction."""

    action: str
    previous_revision: int
    restored_revision: int
    new_revision: int
    frozen_batch_ids: tuple[str, ...]
    policy_version: str


@dataclass(frozen=True)
class AuditJournalEntry:
    """Structured audit log entry stored alongside WAL ledger commits."""

    event_id: int
    event_type: str
    batch_id: str
    revision: int
    policy_version: str
    summary_json: dict[str, Any]
    created_ms: int
