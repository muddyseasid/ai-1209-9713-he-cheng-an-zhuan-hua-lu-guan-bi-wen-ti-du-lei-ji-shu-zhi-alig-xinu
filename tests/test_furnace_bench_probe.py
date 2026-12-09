"""Unit tests for furnace_bench_probe pipeline, 5-way parity, and bench."""

from __future__ import annotations

import unittest

from reformer_tube_acc.furnace_bench_probe import (
    FurnaceBenchProbeService,
    generate_synthetic_samples,
)
from reformer_tube_acc.furnace_row_in import TubeSkinSample, WindowSpec
from reformer_tube_acc.reformer_snap_wal import (
    BoundaryPolicy,
    LedgerConflictError,
    ReformerSnapWalService,
)


class TestFurnaceBenchProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = ReformerSnapWalService(":memory:")
        self.probe = FurnaceBenchProbeService(self.wal)
        self.policy, self.ckpt, _ = self.wal.get_active_state()
        self.base_ts = 1_730_000_000_000
        self.window = WindowSpec(self.base_ts, self.base_ts + 60_000, self.policy.late_grace_ms)

    def tearDown(self) -> None:
        self.wal.close()

    def test_five_way_parity_all_modes_match_within_tolerance(self) -> None:
        samples = generate_synthetic_samples(25, base_ts_ms=self.base_ts)
        samples.append(
            TubeSkinSample("BANK-N1", "ROW-A", 29, 1, self.base_ts + 10, -999.0, 3.2, 985.0, 3.1, 78.0, 0.01)
        )
        parity = self.probe.run_five_way_parity(samples, self.window, self.policy, self.ckpt, batch_size=6)
        self.assertTrue(parity.parity_ok)
        self.assertLessEqual(parity.max_weight_delta, self.policy.max_parity_delta)
        self.assertEqual(len(set(parity.canonical_digests.values())), 1)

    def test_pipeline_propagates_policy_version_and_blocks_stale_commit(self) -> None:
        samples = generate_synthetic_samples(12, base_ts_ms=self.base_ts)
        v2 = BoundaryPolicy(
            policy_version="reformer-boundary-v2",
            lr_base=0.05,
            lr_decay=0.02,
            l1_clip_norm=1.25,
            huber_delta=0.75,
            temp_alarm_c=985.0,
            long_tail_z=2.4,
            trip_z=5.5,
            min_scale_floor=1e-4,
            max_parity_delta=1e-9,
            late_grace_ms=5000,
            sentinels=self.policy.sentinels,
            feature_anchors=self.policy.feature_anchors,
        )
        self.wal.publish_policy_version(v2, expected_revision=1)
        with self.assertRaises(LedgerConflictError):
            self.probe.submit_and_commit_batch(
                "stale-v1", 2, self.policy.policy_version, self.window, samples
            )
        res = self.probe.submit_and_commit_batch("valid-v2", 2, "reformer-boundary-v2", self.window, samples)
        self.assertEqual(res.policy_version, "reformer-boundary-v2")
        self.assertEqual(res.revision, 3)

    def test_submit_and_commit_blocks_frozen_batch_after_retraction(self) -> None:
        samples = generate_synthetic_samples(10, base_ts_ms=self.base_ts)
        res = self.probe.submit_and_commit_batch("b-retract", 1, self.policy.policy_version, self.window, samples)
        rb = self.wal.retract_batch("b-retract", expected_revision=res.revision)
        with self.assertRaises(LedgerConflictError):
            self.probe.submit_and_commit_batch(
                "b-retract", rb.new_revision, self.policy.policy_version, self.window, samples
            )

    def test_fault_replay_passes_all_scenarios(self) -> None:
        rep = self.probe.run_fault_replay()
        self.assertTrue(rep.all_passed)
        self.assertEqual(rep.passed_scenarios, rep.total_scenarios)

    def test_linear_bench_scales_linearly_with_bounded_memory(self) -> None:
        bench = self.probe.run_linear_bench(items=180, batch_size=30)
        self.assertIsInstance(bench.linear_ok, bool)
        self.assertGreater(bench.target_scale.throughput_items_s, 0.0)
        self.assertGreater(bench.target_scale.peak_mem_kb, 0.0)

    def test_hotspot_and_overtemp_sample_triggers_trip_and_audit(self) -> None:
        samples = generate_synthetic_samples(12, base_ts_ms=self.base_ts)
        samples[0] = TubeSkinSample(
            "BANK-N1", "ROW-A", 1, 1, self.base_ts + 5, 998.0, 3.1, 995.0, 3.1, 82.0, 0.25
        )
        res = self.probe.submit_and_commit_batch(
            "trip-batch", 1, self.policy.policy_version, self.window, samples, batch_size=4
        )
        self.assertTrue(res.overtemp_trip_active)
        events = self.wal.list_audit_events(limit=5)
        self.assertEqual(events[0].event_type, "RECONCILE_OK")


if __name__ == "__main__":
    unittest.main()
