"""Unit tests for hotspot_trip_gate quarantine, long-tail preservation, and version checks."""

from __future__ import annotations

import unittest

from reformer_tube_acc.creep_weight_sched import CreepWeightUpdate
from reformer_tube_acc.hotspot_trip_gate import HotspotTripGateService
from reformer_tube_acc.reformer_snap_wal import (
    BoundaryPolicy,
    CheckpointSnapshot,
    load_defaults_config,
    policy_from_config,
)


def _update(
    policy: BoundaryPolicy,
    rev: int = 1,
    max_temp: float = 940.0,
    quarantined: tuple[str, ...] = (),
    long_tail: tuple[str, ...] = (),
    active: int = 10,
) -> CreepWeightUpdate:
    return CreepWeightUpdate(
        policy_version=policy.policy_version,
        policy_digest=policy.policy_digest,
        base_revision=rev,
        learning_rate=0.04,
        raw_grad_norm=0.2,
        clipped_grad_norm=0.2,
        clipped=False,
        accum_reset_on_version_change=False,
        next_weights=(0.18, -0.14, 0.11, 0.06, 0.09),
        next_bias=0.02,
        next_grad_accum=(0.0, 0.0, 0.0, 0.0, 0.0),
        next_step=1,
        mean_loss=0.01,
        active_count=active,
        active_weight_sum=float(active),
        quarantined_tubes=quarantined,
        long_tail_tubes=long_tail,
        max_valid_skin_temp_c=max_temp,
        canonical_digest="abc123",
    )


class TestHotspotTripGate(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = policy_from_config(load_defaults_config())
        self.gate = HotspotTripGateService(max_quarantine_ratio=0.45)
        self.ckpt = CheckpointSnapshot(
            revision=1,
            policy_version=self.policy.policy_version,
            policy_digest=self.policy.policy_digest,
            weights=(0.18, -0.14, 0.11, 0.06, 0.09),
            bias=0.02,
            grad_accum=(0.0, 0.0, 0.0, 0.0, 0.0),
            step=0,
            overtemp_trip_active=False,
        )

    def test_outlier_quarantined_while_long_tail_tube_preserved_downweighted(self) -> None:
        summary = self.gate.classify_tube_deviations(
            [("T-01", 0.9), ("T-02", 3.2), ("T-03", 7.4)],
            self.policy,
        )
        self.assertEqual(summary.normal_tubes, ("T-01",))
        self.assertEqual(summary.long_tail_tubes, ("T-02",))
        self.assertEqual(summary.quarantined_tubes, ("T-03",))
        self.assertLess(summary.long_tail_weights["T-02"], 1.0)
        self.assertGreaterEqual(summary.long_tail_weights["T-02"], 0.25)

    def test_overtemp_threshold_activates_trip_flag(self) -> None:
        upd = _update(self.policy, max_temp=self.policy.temp_alarm_c + 5.0, long_tail=("T-02",))
        dec = self.gate.evaluate_gate(upd, self.ckpt, self.policy, expected_revision=1, parity_delta=0.0)
        self.assertTrue(dec.approved)
        self.assertTrue(dec.overtemp_trip_active)
        self.assertEqual(dec.long_tail_preserved_count, 1)

    def test_stale_policy_version_blocked_by_gate(self) -> None:
        other = BoundaryPolicy(
            policy_version="reformer-boundary-v2",
            lr_base=0.05,
            lr_decay=self.policy.lr_decay,
            l1_clip_norm=self.policy.l1_clip_norm,
            huber_delta=self.policy.huber_delta,
            temp_alarm_c=self.policy.temp_alarm_c,
            long_tail_z=self.policy.long_tail_z,
            trip_z=self.policy.trip_z,
            min_scale_floor=self.policy.min_scale_floor,
            max_parity_delta=self.policy.max_parity_delta,
            late_grace_ms=self.policy.late_grace_ms,
            sentinels=self.policy.sentinels,
            feature_anchors=self.policy.feature_anchors,
        )
        upd = _update(self.policy)
        dec = self.gate.evaluate_gate(upd, self.ckpt, other, expected_revision=1)
        self.assertFalse(dec.approved)
        self.assertEqual(dec.rejection_reason, "stale_policy_version")

    def test_parity_threshold_violation_rejects_commit(self) -> None:
        upd = _update(self.policy)
        dec = self.gate.evaluate_gate(upd, self.ckpt, self.policy, expected_revision=1, parity_delta=1e-4)
        self.assertFalse(dec.approved)
        self.assertFalse(dec.parity_ok)
        self.assertEqual(dec.rejection_reason, "parity_threshold_exceeded")

    def test_frozen_batch_is_rejected(self) -> None:
        upd = _update(self.policy)
        dec = self.gate.evaluate_gate(upd, self.ckpt, self.policy, expected_revision=1, batch_frozen=True)
        self.assertFalse(dec.approved)
        self.assertEqual(dec.rejection_reason, "batch_frozen")

    def test_revision_mismatch_is_rejected(self) -> None:
        upd = _update(self.policy, rev=1)
        dec = self.gate.evaluate_gate(upd, self.ckpt, self.policy, expected_revision=2)
        self.assertFalse(dec.approved)
        self.assertEqual(dec.rejection_reason, "revision_mismatch")


if __name__ == "__main__":
    unittest.main()
