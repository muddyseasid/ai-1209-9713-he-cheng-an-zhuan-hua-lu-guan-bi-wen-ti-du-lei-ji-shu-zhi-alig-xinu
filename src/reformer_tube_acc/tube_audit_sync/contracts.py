"""Batch reconciliation summary and audit journal contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ReconciliationSummary:
    """Pre- and post-batch numerical reconciliation report for one reformer batch."""

    batch_id: str
    policy_version: str
    pre_revision: int
    post_revision: int
    weight_l1_before: float
    weight_l1_after: float
    weight_delta_l1: float
    grad_norm: float
    active_count: int
    masked_count: int
    quarantined_count: int
    long_tail_count: int
    parity_delta: float
    overtemp_trip_active: bool
    canonical_digest: str
    approved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "policy_version": self.policy_version,
            "pre_revision": self.pre_revision,
            "post_revision": self.post_revision,
            "weight_l1_before": self.weight_l1_before,
            "weight_l1_after": self.weight_l1_after,
            "weight_delta_l1": self.weight_delta_l1,
            "grad_norm": self.grad_norm,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "quarantined_count": self.quarantined_count,
            "long_tail_count": self.long_tail_count,
            "parity_delta": self.parity_delta,
            "overtemp_trip_active": self.overtemp_trip_active,
            "canonical_digest": self.canonical_digest,
            "approved": self.approved,
        }


@dataclass(frozen=True)
class AuditSyncView:
    """Aggregated audit journal view with active revision and freeze counters."""

    active_revision: int
    active_policy_version: str
    frozen_batch_count: int
    total_events: int
    events: tuple[dict[str, Any], ...]
