"""Reconciliation summary builder and audit journal synchronization."""

from __future__ import annotations

from reformer_tube_acc.creep_weight_sched.contracts import CreepWeightUpdate
from reformer_tube_acc.hotspot_trip_gate.contracts import HotspotGateDecision
from reformer_tube_acc.reformer_snap_wal.contracts import CheckpointSnapshot, RollbackResult
from reformer_tube_acc.reformer_snap_wal.service import ReformerSnapWalService
from reformer_tube_acc.tube_audit_sync.contracts import (
    AuditSyncView,
    ReconciliationSummary,
)


class TubeAuditSyncService:
    """Produces pre/post-batch reconciliation metrics and syncs WAL audit events."""

    def __init__(self, wal: ReformerSnapWalService) -> None:
        self.wal = wal

    @staticmethod
    def build_reconciliation(
        batch_id: str,
        before_ckpt: CheckpointSnapshot,
        update: CreepWeightUpdate,
        decision: HotspotGateDecision,
        masked_count: int,
        post_revision: int,
    ) -> ReconciliationSummary:
        """Compute L1 weight norms, deltas, and counts across gate and update."""
        w_before = sum(abs(v) for v in before_ckpt.weights) + abs(before_ckpt.bias)
        w_after = sum(abs(v) for v in update.next_weights) + abs(update.next_bias)
        w_delta = sum(
            abs(update.next_weights[i] - before_ckpt.weights[i]) for i in range(5)
        ) + abs(update.next_bias - before_ckpt.bias)
        return ReconciliationSummary(
            batch_id=batch_id,
            policy_version=update.policy_version,
            pre_revision=before_ckpt.revision,
            post_revision=post_revision,
            weight_l1_before=round(w_before, 10),
            weight_l1_after=round(w_after, 10),
            weight_delta_l1=round(w_delta, 10),
            grad_norm=round(update.clipped_grad_norm, 10),
            active_count=update.active_count,
            masked_count=masked_count,
            quarantined_count=decision.quarantined_count,
            long_tail_count=decision.long_tail_preserved_count,
            parity_delta=decision.parity_delta,
            overtemp_trip_active=decision.overtemp_trip_active,
            canonical_digest=update.canonical_digest,
            approved=decision.approved,
        )

    def sync_reconciliation_event(self, summary: ReconciliationSummary) -> int:
        """Persist a reconciliation audit record into the WAL event log."""
        event_type = "RECONCILE_OK" if summary.approved else "RECONCILE_BLOCKED"
        return self.wal.append_audit_event(
            event_type=event_type,
            batch_id=summary.batch_id,
            revision=summary.post_revision,
            policy_version=summary.policy_version,
            summary=summary.to_dict(),
        )

    def sync_rollback_marker(self, rollback: RollbackResult) -> int:
        """Record downstream watermark freeze notification following rollback/retraction."""
        return self.wal.append_audit_event(
            event_type=f"WATERMARK_FREEZE_{rollback.action}",
            batch_id=",".join(rollback.frozen_batch_ids),
            revision=rollback.new_revision,
            policy_version=rollback.policy_version,
            summary={
                "restored_revision": rollback.restored_revision,
                "previous_revision": rollback.previous_revision,
                "frozen_count": len(rollback.frozen_batch_ids),
                "frozen_batch_ids": list(rollback.frozen_batch_ids),
            },
        )

    def get_audit_view(self, limit: int = 50) -> AuditSyncView:
        """Fetch latest audit events alongside active WAL state and frozen count."""
        policy, ckpt, frozen_cnt = self.wal.get_active_state()
        entries = self.wal.list_audit_events(limit=limit)
        serialized = tuple(
            {
                "event_id": e.event_id,
                "event_type": e.event_type,
                "batch_id": e.batch_id,
                "revision": e.revision,
                "policy_version": e.policy_version,
                "summary": e.summary_json,
                "created_ms": e.created_ms,
            }
            for e in entries
        )
        return AuditSyncView(
            active_revision=ckpt.revision,
            active_policy_version=policy.policy_version,
            frozen_batch_count=frozen_cnt,
            total_events=len(serialized),
            events=serialized,
        )
