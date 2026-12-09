"""Unit tests for tube_audit_sync reconciliation summaries and audit markers."""

from __future__ import annotations

import unittest

from reformer_tube_acc.creep_weight_sched import CreepWeightUpdate
from reformer_tube_acc.hotspot_trip_gate import HotspotGateDecision
from reformer_tube_acc.reformer_snap_wal import ReformerSnapWalService, RollbackResult
from reformer_tube_acc.tube_audit_sync import TubeAuditSyncService


class TestTubeAuditSync(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = ReformerSnapWalService(":memory:")
        self.audit = TubeAuditSyncService(self.wal)
        self.policy, self.ckpt, _ = self.wal.get_active_state()

    def tearDown(self) -> None:
        self.wal.close()

    def _sample_update_and_decision(self, approved: bool = True) -> tuple[CreepWeightUpdate, HotspotGateDecision]:
        upd = CreepWeightUpdate(
            policy_version=self.policy.policy_version,
            policy_digest=self.policy.policy_digest,
            base_revision=1,
            learning_rate=0.04,
            raw_grad_norm=0.25,
            clipped_grad_norm=0.25,
            clipped=False,
            accum_reset_on_version_change=False,
            next_weights=(0.20, -0.12, 0.13, 0.07, 0.10),
            next_bias=0.025,
            next_grad_accum=(0.01,) * 5,
            next_step=1,
            mean_loss=0.04,
            active_count=10,
            active_weight_sum=9.5,
            quarantined_tubes=("T-99",),
            long_tail_tubes=("T-11",),
            max_valid_skin_temp_c=972.0,
            canonical_digest="dig01",
        )
        dec = HotspotGateDecision(
            approved=approved,
            rejection_reason="" if approved else "parity_threshold_exceeded",
            policy_version=self.policy.policy_version,
            policy_digest=self.policy.policy_digest,
            expected_revision=1,
            overtemp_trip_active=False,
            quarantine_ratio=0.09,
            long_tail_preserved_count=1,
            quarantined_count=1,
            parity_delta=0.0 if approved else 1e-3,
            parity_ok=approved,
        )
        return upd, dec

    def test_build_reconciliation_computes_pre_post_weight_delta(self) -> None:
        upd, dec = self._sample_update_and_decision(approved=True)
        summary = self.audit.build_reconciliation("b-10", self.ckpt, upd, dec, masked_count=2, post_revision=2)
        self.assertEqual(summary.batch_id, "b-10")
        self.assertGreater(summary.weight_delta_l1, 0.0)
        self.assertEqual(summary.masked_count, 2)
        self.assertEqual(summary.quarantined_count, 1)
        self.assertEqual(summary.long_tail_count, 1)

    def test_sync_reconciliation_event_persists_ok_and_blocked_events(self) -> None:
        upd_ok, dec_ok = self._sample_update_and_decision(approved=True)
        s_ok = self.audit.build_reconciliation("b-ok", self.ckpt, upd_ok, dec_ok, 0, 2)
        self.audit.sync_reconciliation_event(s_ok)

        upd_bad, dec_bad = self._sample_update_and_decision(approved=False)
        s_bad = self.audit.build_reconciliation("b-bad", self.ckpt, upd_bad, dec_bad, 0, 1)
        self.audit.sync_reconciliation_event(s_bad)

        view = self.audit.get_audit_view(limit=10)
        types = [e["event_type"] for e in view.events]
        self.assertIn("RECONCILE_OK", types)
        self.assertIn("RECONCILE_BLOCKED", types)

    def test_sync_rollback_marker_records_frozen_batches(self) -> None:
        rb = RollbackResult(
            action="ROLLBACK",
            previous_revision=3,
            restored_revision=1,
            new_revision=4,
            frozen_batch_ids=("b-1", "b-2"),
            policy_version=self.policy.policy_version,
        )
        event_id = self.audit.sync_rollback_marker(rb)
        self.assertGreater(event_id, 0)
        view = self.audit.get_audit_view(limit=5)
        self.assertEqual(view.events[0]["event_type"], "WATERMARK_FREEZE_ROLLBACK")
        self.assertEqual(view.events[0]["summary"]["frozen_count"], 2)

    def test_audit_view_reports_active_revision_and_policy(self) -> None:
        view = self.audit.get_audit_view(limit=10)
        self.assertEqual(view.active_revision, 1)
        self.assertEqual(view.active_policy_version, self.policy.policy_version)
        self.assertEqual(view.frozen_batch_count, 0)

    def test_reconciliation_summary_serializes_cleanly(self) -> None:
        upd, dec = self._sample_update_and_decision(approved=True)
        summary = self.audit.build_reconciliation("b-ser", self.ckpt, upd, dec, 1, 2)
        as_dict = summary.to_dict()
        self.assertEqual(as_dict["canonical_digest"], "dig01")
        self.assertTrue(as_dict["approved"])

    def test_audit_view_limit_bounds_returned_events(self) -> None:
        upd, dec = self._sample_update_and_decision(approved=True)
        for i in range(6):
            summary = self.audit.build_reconciliation(f"b-{i}", self.ckpt, upd, dec, 0, 2)
            self.audit.sync_reconciliation_event(summary)
        view = self.audit.get_audit_view(limit=3)
        self.assertEqual(view.total_events, 3)


if __name__ == "__main__":
    unittest.main()
