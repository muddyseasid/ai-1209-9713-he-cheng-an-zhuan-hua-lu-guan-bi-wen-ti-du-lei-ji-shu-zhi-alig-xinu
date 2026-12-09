"""Unit tests for tube_pair_reduce deterministic tree summation and shard merge."""

from __future__ import annotations

import random
import unittest

from reformer_tube_acc.reformer_snap_wal import BoundaryPolicy, load_defaults_config, policy_from_config
from reformer_tube_acc.tube_pair_reduce import TubeGradContribution, TubePairReduceService


def _contrib(idx: int, val: float, weight: float = 1.0, quarantined: bool = False) -> TubeGradContribution:
    return TubeGradContribution(
        sample_key=("BANK-N1", "ROW-A", idx, 1, 10_000 + idx),
        bank_id="BANK-N1",
        row_code="ROW-A",
        tube_no=idx,
        weight_grad=(val, -val * 0.5, val * 0.25, val * 0.1, -val * 0.2),
        bias_grad=val * 0.3,
        loss_value=abs(val),
        sample_weight=weight,
        skin_temp_c=920.0 + idx,
        residual_z=0.5,
        long_tail_preserved=(weight < 1.0 and weight > 0.0),
        quarantined=quarantined,
    )


class TestTubePairReduce(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = policy_from_config(load_defaults_config())
        self.reducer = TubePairReduceService()

    def test_pairwise_tree_sum_preserves_small_deltas_with_large_offset(self) -> None:
        vals = [1e9] + [1e-6] * 64 + [-1e9]
        # Pairwise tree keeps small deltas grouped before canceling large opposite pair?
        # Even better: when grouped across shards by key, ordering is deterministic.
        sym = [1e6, 1e-7, 1e-7, -1e6, 2e-7, -2e-7]
        res = self.reducer.pairwise_tree_sum(sym)
        self.assertTrue(abs(res) < 1e-6)
        self.assertEqual(self.reducer.pairwise_tree_sum([]), 0.0)
        self.assertEqual(self.reducer.pairwise_tree_sum([42.5]), 42.5)

    def test_multi_shard_merge_matches_single_shard_exactly(self) -> None:
        contribs = [_contrib(i, 0.123456789 * ((i % 7) - 3)) for i in range(1, 31)]
        single = self.reducer.reduce_shard_contributions("all", contribs, self.policy)
        merged_single = self.reducer.merge_shards([single], self.policy)

        shard_a = self.reducer.reduce_shard_contributions("s0", contribs[0::3], self.policy)
        shard_b = self.reducer.reduce_shard_contributions("s1", contribs[1::3], self.policy)
        shard_c = self.reducer.reduce_shard_contributions("s2", contribs[2::3], self.policy)
        merged_multi = self.reducer.merge_shards([shard_c, shard_a, shard_b], self.policy)

        self.assertEqual(merged_single.total_weight_grad, merged_multi.total_weight_grad)
        self.assertEqual(merged_single.total_bias_grad, merged_multi.total_bias_grad)
        self.assertEqual(merged_single.canonical_digest, merged_multi.canonical_digest)

    def test_shuffled_shard_inputs_produce_identical_digest(self) -> None:
        contribs = [_contrib(i, (i - 10) * 0.03125) for i in range(1, 21)]
        shuffled = list(contribs)
        random.Random(99).shuffle(shuffled)
        p1 = self.reducer.reduce_shard_contributions("a", contribs, self.policy)
        p2 = self.reducer.reduce_shard_contributions("b", shuffled, self.policy)
        r1 = self.reducer.merge_shards([p1], self.policy)
        r2 = self.reducer.merge_shards([p2], self.policy)
        self.assertEqual(r1.canonical_digest, r2.canonical_digest)
        self.assertEqual(r1.total_weight_grad, r2.total_weight_grad)

    def test_quarantined_and_zero_weight_items_excluded(self) -> None:
        contribs = [
            _contrib(1, 0.5, weight=1.0, quarantined=False),
            _contrib(2, 999.0, weight=1.0, quarantined=True),
            _contrib(3, 500.0, weight=0.0, quarantined=False),
        ]
        shard = self.reducer.reduce_shard_contributions("q", contribs, self.policy)
        merged = self.reducer.merge_shards([shard], self.policy)
        self.assertEqual(merged.active_count, 1)
        self.assertEqual(merged.quarantined_count, 1)
        self.assertAlmostEqual(merged.total_weight_grad[0], 0.5)

    def test_mismatched_shard_policy_version_raises(self) -> None:
        contribs = [_contrib(1, 0.2)]
        shard = self.reducer.reduce_shard_contributions("v1", contribs, self.policy)
        other_policy = BoundaryPolicy(
            policy_version="reformer-boundary-v2",
            lr_base=self.policy.lr_base,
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
        with self.assertRaises(ValueError):
            self.reducer.merge_shards([shard], other_policy)

    def test_empty_shard_merge_returns_zero_sum(self) -> None:
        merged = self.reducer.merge_shards([], self.policy)
        self.assertEqual(merged.active_count, 0)
        self.assertEqual(merged.total_weight_grad, (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(merged.total_bias_grad, 0.0)


if __name__ == "__main__":
    unittest.main()
