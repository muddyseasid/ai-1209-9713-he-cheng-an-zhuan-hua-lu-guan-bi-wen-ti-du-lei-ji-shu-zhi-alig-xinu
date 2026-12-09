"""Hotspot outlier quarantine, long-tail high-load preservation, and parity gate."""

from __future__ import annotations

from typing import Iterable

from reformer_tube_acc.creep_weight_sched.contracts import CreepWeightUpdate
from reformer_tube_acc.hotspot_trip_gate.contracts import (
    HotspotGateDecision,
    TubeOutlierSummary,
)
from reformer_tube_acc.reformer_snap_wal.contracts import BoundaryPolicy, CheckpointSnapshot


class HotspotTripGateService:
    """Enforces version lock, parity bounds, long-tail preservation, and overtemp trips."""

    def __init__(self, max_quarantine_ratio: float = 0.45) -> None:
        if not 0.0 < max_quarantine_ratio <= 1.0:
            raise ValueError("max_quarantine_ratio must be in (0, 1]")
        self.max_quarantine_ratio = max_quarantine_ratio

    @staticmethod
    def classify_tube_deviations(
        tube_z_scores: Iterable[tuple[str, float]],
        policy: BoundaryPolicy,
    ) -> TubeOutlierSummary:
        """Partition tube z-scores into normal, down-weighted long-tail, and quarantined."""
        normal: list[str] = []
        long_tail: list[str] = []
        quarantined: list[str] = []
        tail_weights: dict[str, float] = {}
        total = 0

        for label, z_val in tube_z_scores:
            total += 1
            z_abs = abs(float(z_val))
            if z_abs > policy.trip_z:
                quarantined.append(label)
            elif z_abs >= policy.long_tail_z:
                long_tail.append(label)
                tail_weights[label] = max(0.25, policy.long_tail_z / z_abs)
            else:
                normal.append(label)

        return TubeOutlierSummary(
            total_evaluated=total,
            normal_tubes=tuple(normal),
            long_tail_tubes=tuple(long_tail),
            quarantined_tubes=tuple(quarantined),
            long_tail_weights=tail_weights,
        )

    def evaluate_gate(
        self,
        update: CreepWeightUpdate,
        checkpoint: CheckpointSnapshot,
        policy: BoundaryPolicy,
        expected_revision: int,
        parity_delta: float = 0.0,
        batch_frozen: bool = False,
    ) -> HotspotGateDecision:
        """Verify version alignment, freeze status, parity tolerance, and overtemp trip."""
        q_count = len(update.quarantined_tubes)
        lt_count = len(update.long_tail_tubes)
        denom = max(1, update.active_count + q_count)
        q_ratio = q_count / denom
        overtemp_trip = (
            update.max_valid_skin_temp_c >= policy.temp_alarm_c
            or q_ratio >= self.max_quarantine_ratio
        )
        parity_ok = parity_delta <= policy.max_parity_delta

        if batch_frozen:
            return HotspotGateDecision(
                approved=False,
                rejection_reason="batch_frozen",
                policy_version=policy.policy_version,
                policy_digest=policy.policy_digest,
                expected_revision=expected_revision,
                overtemp_trip_active=overtemp_trip,
                quarantine_ratio=q_ratio,
                long_tail_preserved_count=lt_count,
                quarantined_count=q_count,
                parity_delta=parity_delta,
                parity_ok=parity_ok,
            )

        if checkpoint.revision != expected_revision or update.base_revision != expected_revision:
            return HotspotGateDecision(
                approved=False,
                rejection_reason="revision_mismatch",
                policy_version=policy.policy_version,
                policy_digest=policy.policy_digest,
                expected_revision=expected_revision,
                overtemp_trip_active=overtemp_trip,
                quarantine_ratio=q_ratio,
                long_tail_preserved_count=lt_count,
                quarantined_count=q_count,
                parity_delta=parity_delta,
                parity_ok=parity_ok,
            )

        if (
            update.policy_version != policy.policy_version
            or update.policy_digest != policy.policy_digest
            or checkpoint.policy_version != policy.policy_version
            or checkpoint.policy_digest != policy.policy_digest
        ):
            return HotspotGateDecision(
                approved=False,
                rejection_reason="stale_policy_version",
                policy_version=policy.policy_version,
                policy_digest=policy.policy_digest,
                expected_revision=expected_revision,
                overtemp_trip_active=overtemp_trip,
                quarantine_ratio=q_ratio,
                long_tail_preserved_count=lt_count,
                quarantined_count=q_count,
                parity_delta=parity_delta,
                parity_ok=parity_ok,
            )

        if not parity_ok:
            return HotspotGateDecision(
                approved=False,
                rejection_reason="parity_threshold_exceeded",
                policy_version=policy.policy_version,
                policy_digest=policy.policy_digest,
                expected_revision=expected_revision,
                overtemp_trip_active=overtemp_trip,
                quarantine_ratio=q_ratio,
                long_tail_preserved_count=lt_count,
                quarantined_count=q_count,
                parity_delta=parity_delta,
                parity_ok=False,
            )

        return HotspotGateDecision(
            approved=True,
            rejection_reason="",
            policy_version=policy.policy_version,
            policy_digest=policy.policy_digest,
            expected_revision=expected_revision,
            overtemp_trip_active=overtemp_trip,
            quarantine_ratio=q_ratio,
            long_tail_preserved_count=lt_count,
            quarantined_count=q_count,
            parity_delta=parity_delta,
            parity_ok=True,
        )
