"""Unit tests for reformer_snap_wal SQLite WAL ledger, locking, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from reformer_tube_acc.reformer_snap_wal import (
    BoundaryPolicy,
    LedgerConflictError,
    LedgerNotFoundError,
    ReformerSnapWalService,
    compute_payload_sha256,
)


class TestReformerSnapWal(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = ReformerSnapWalService(":memory:")
        self.policy, self.ckpt, _ = self.wal.get_active_state()

    def tearDown(self) -> None:
        self.wal.close()

    def test_idempotent_replay_deduplicates_without_bumping_revision(self) -> None:
        h = compute_payload_sha256({"samples": [1, 2, 3]})
        res1 = self.wal.commit_batch(
            "b-001", h, 1, self.policy.policy_version, self.policy.policy_digest,
            (0.2, -0.1, 0.1, 0.05, 0.08), 0.03, (0.01,) * 5, 1, False, {"active": 3},
        )
        res2 = self.wal.commit_batch(
            "b-001", h, 1, self.policy.policy_version, self.policy.policy_digest,
            (0.2, -0.1, 0.1, 0.05, 0.08), 0.03, (0.01,) * 5, 1, False, {"active": 3},
        )
        self.assertFalse(res1.deduplicated)
        self.assertTrue(res2.deduplicated)
        self.assertEqual(res1.revision, res2.revision)

    def test_optimistic_lock_rejects_stale_revision_and_payload_mismatch(self) -> None:
        h1 = compute_payload_sha256({"samples": [1]})
        h2 = compute_payload_sha256({"samples": [2]})
        self.wal.commit_batch(
            "b-001", h1, 1, self.policy.policy_version, self.policy.policy_digest,
            (0.2, -0.1, 0.1, 0.05, 0.08), 0.03, (0.01,) * 5, 1, False, {},
        )
        with self.assertRaises(LedgerConflictError):
            self.wal.commit_batch(
                "b-001", h2, 2, self.policy.policy_version, self.policy.policy_digest,
                (0.2, -0.1, 0.1, 0.05, 0.08), 0.03, (0.01,) * 5, 1, False, {},
            )
        with self.assertRaises(LedgerConflictError):
            self.wal.commit_batch(
                "b-002", h2, 1, self.policy.policy_version, self.policy.policy_digest,
                (0.2, -0.1, 0.1, 0.05, 0.08), 0.03, (0.01,) * 5, 1, False, {},
            )

    def test_rollback_restores_checkpoint_and_freezes_later_batches(self) -> None:
        h1 = compute_payload_sha256({"b": 1})
        h2 = compute_payload_sha256({"b": 2})
        self.wal.commit_batch(
            "b-1", h1, 1, self.policy.policy_version, self.policy.policy_digest,
            (0.21, -0.1, 0.1, 0.05, 0.08), 0.03, (0.01,) * 5, 1, False, {},
        )
        self.wal.commit_batch(
            "b-2", h2, 2, self.policy.policy_version, self.policy.policy_digest,
            (0.31, -0.2, 0.2, 0.07, 0.11), 0.05, (0.02,) * 5, 2, True, {},
        )
        rb = self.wal.rollback_to_revision(target_revision=1, expected_revision=3)
        self.assertEqual(rb.frozen_batch_ids, ("b-1", "b-2"))
        self.assertTrue(self.wal.is_batch_frozen("b-1"))
        self.assertTrue(self.wal.is_batch_frozen("b-2"))
        _, ckpt, frozen_cnt = self.wal.get_active_state()
        self.assertEqual(ckpt.weights, self.ckpt.weights)
        self.assertEqual(ckpt.step, 0)
        self.assertEqual(frozen_cnt, 2)

    def test_retract_batch_freezes_target_and_downstream_commits(self) -> None:
        h1 = compute_payload_sha256({"b": 1})
        h2 = compute_payload_sha256({"b": 2})
        self.wal.commit_batch(
            "b-1", h1, 1, self.policy.policy_version, self.policy.policy_digest,
            (0.25, -0.1, 0.1, 0.05, 0.08), 0.03, (0.01,) * 5, 1, False, {},
        )
        self.wal.commit_batch(
            "b-2", h2, 2, self.policy.policy_version, self.policy.policy_digest,
            (0.35, -0.2, 0.2, 0.07, 0.11), 0.05, (0.02,) * 5, 2, False, {},
        )
        res = self.wal.retract_batch("b-2", expected_revision=3)
        self.assertEqual(res.frozen_batch_ids, ("b-2",))
        self.assertFalse(self.wal.is_batch_frozen("b-1"))
        self.assertTrue(self.wal.is_batch_frozen("b-2"))
        _, ckpt, _ = self.wal.get_active_state()
        self.assertEqual(ckpt.step, 1)

    def test_publish_policy_version_clears_grad_accum_and_bumps_revision(self) -> None:
        v2 = BoundaryPolicy(
            policy_version="reformer-boundary-v2",
            lr_base=0.06,
            lr_decay=0.01,
            l1_clip_norm=1.5,
            huber_delta=0.8,
            temp_alarm_c=990.0,
            long_tail_z=2.5,
            trip_z=5.8,
            min_scale_floor=1e-4,
            max_parity_delta=1e-9,
            late_grace_ms=5000,
            sentinels=self.policy.sentinels,
            feature_anchors=self.policy.feature_anchors,
        )
        ckpt_v2 = self.wal.publish_policy_version(v2, expected_revision=1)
        self.assertEqual(ckpt_v2.revision, 2)
        self.assertEqual(ckpt_v2.policy_version, "reformer-boundary-v2")
        self.assertEqual(ckpt_v2.grad_accum, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_file_backed_wal_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "reformer_test.sqlite3")
            w1 = ReformerSnapWalService(db_file)
            pol, _, _ = w1.get_active_state()
            w1.commit_batch(
                "disk-b1", compute_payload_sha256({"k": 1}), 1,
                pol.policy_version, pol.policy_digest,
                (0.1, 0.1, 0.1, 0.1, 0.1), 0.01, (0.0,) * 5, 1, False, {},
            )
            w1.close()

            w2 = ReformerSnapWalService(db_file)
            _, ckpt, _ = w2.get_active_state()
            w2.close()
            self.assertEqual(ckpt.revision, 2)
            self.assertEqual(ckpt.step, 1)

    def test_rollback_missing_revision_raises_not_found(self) -> None:
        with self.assertRaises(LedgerNotFoundError):
            self.wal.rollback_to_revision(target_revision=999, expected_revision=1)


if __name__ == "__main__":
    unittest.main()
