"""Unit tests for creep_weight_sched gradient clipping, LR decay, and policy resets."""

from __future__ import annotations

import unittest

from reformer_tube_acc.creep_weight_sched import CreepWeightSchedService
from reformer_tube_acc.furnace_row_in import FurnaceRowInService, TubeSkinSample
from reformer_tube_acc.pyro_sentinel_mask import PyroSentinelMaskService
from reformer_tube_acc.reformer_snap_wal import (
    BoundaryPolicy,
    CheckpointSnapshot,
    load_defaults_config,
    policy_from_config,
)
from reformer_tube_acc.tube_pair_reduce import TubePairReduceService


def _samples(n: int = 8) -> list[TubeSkinSample]:
    return [
        TubeSkinSample(
            bank_id="BANK-N1",
            row_code="ROW-A",
            tube_no=i + 1,
            scan_seq=1,
            ts_ms=10_000 + i * 20,
            skin_temp_c=916.0 + i * 2.0,
            steam_carbon_ratio=3.1 + i * 0.05,
            flue_gas_temp_c=980.0 + i * 1.5,
            tube_pressure_mpa=3.0 + i * 0.03,
            burner_firing_pct=75.0 + i * 1.0,
            creep_damage_rate=0.05 + i * 0.02,
        )
        for i in range(n)
    ]


class TestCreepWeightSched(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = policy_from_config(load_defaults_config())
        self.mask_svc = PyroSentinelMaskService(self.policy)
        self.reducer = TubePairReduceService()
        self.sched = CreepWeightSchedService()
        self.ckpt = CheckpointSnapshot(
            revision=1,
            policy_version=self.policy.policy_version,
            policy_digest=self.policy.policy_digest,
            weights=(0.18, -0.14, 0.11, 0.06, 0.09),
            bias=0.02,
            grad_accum=(0.5, -0.4, 0.3, 0.2, 0.1),
            step=3,
            overtemp_trip_active=False,
        )

    def test_piecewise_smooth_grad_transitions_linearly_beyond_delta(self) -> None:
        l_in, g_in = self.sched.piecewise_smooth_grad(0.5, 0.75)
        self.assertAlmostEqual(g_in, 0.5)
        self.assertAlmostEqual(l_in, 0.125)
        l_out, g_out = self.sched.piecewise_smooth_grad(-3.0, 0.75)
        self.assertAlmostEqual(g_out, -0.75)
        self.assertGreater(l_out, 0.0)

    def test_versioned_learning_rate_decays_monotonically(self) -> None:
        lr0 = self.sched.effective_learning_rate(self.policy, 0)
        lr5 = self.sched.effective_learning_rate(self.policy, 5)
        lr20 = self.sched.effective_learning_rate(self.policy, 20)
        self.assertGreater(lr0, lr5)
        self.assertGreater(lr5, lr20)

    def test_l1_clipping_caps_large_gradient_norm(self) -> None:
        tight = BoundaryPolicy(
            policy_version=self.policy.policy_version,
            lr_base=self.policy.lr_base,
            lr_decay=self.policy.lr_decay,
            l1_clip_norm=0.2,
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
        mask_tight = PyroSentinelMaskService(tight)
        masked = mask_tight.mask_and_scale(_samples(8))
        ckpt = CheckpointSnapshot(
            revision=1,
            policy_version=tight.policy_version,
            policy_digest=tight.policy_digest,
            weights=self.ckpt.weights,
            bias=self.ckpt.bias,
            grad_accum=(2.0, 2.0, 2.0, 2.0, 2.0),
            step=1,
            overtemp_trip_active=False,
        )
        contribs, plan = self.sched.build_contributions(masked, ckpt, tight)
        reduced = self.reducer.merge_shards(
            [self.reducer.reduce_shard_contributions("s", contribs, tight)], tight
        )
        upd = self.sched.apply_reduced_step(reduced, plan, ckpt, tight)
        self.assertTrue(upd.clipped)
        self.assertLessEqual(upd.clipped_grad_norm, 0.2 + 1e-12)

    def test_all_padding_batch_produces_zero_weight_update(self) -> None:
        pads = [FurnaceRowInService.build_padding_slot(10_000, i) for i in range(4)]
        masked = self.mask_svc.mask_and_scale(pads)
        contribs, plan = self.sched.build_contributions(masked, self.ckpt, self.policy)
        reduced = self.reducer.merge_shards(
            [self.reducer.reduce_shard_contributions("p", contribs, self.policy)], self.policy
        )
        upd = self.sched.apply_reduced_step(reduced, plan, self.ckpt, self.policy)
        self.assertEqual(upd.next_weights, self.ckpt.weights)
        self.assertEqual(upd.next_bias, self.ckpt.bias)
        self.assertEqual(upd.next_step, self.ckpt.step)

    def test_policy_version_change_resets_stale_grad_accum(self) -> None:
        v2 = BoundaryPolicy(
            policy_version="reformer-boundary-v2",
            lr_base=0.05,
            lr_decay=0.02,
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
        masked_v2 = PyroSentinelMaskService(v2).mask_and_scale(_samples(6))
        contribs, plan = self.sched.build_contributions(masked_v2, self.ckpt, v2)
        reduced = self.reducer.merge_shards(
            [self.reducer.reduce_shard_contributions("v2", contribs, v2)], v2
        )
        upd = self.sched.apply_reduced_step(reduced, plan, self.ckpt, v2)
        self.assertTrue(upd.accum_reset_on_version_change)

    def test_micro_batch_chunk_merge_matches_full_batch_update(self) -> None:
        samples = _samples(10)
        stats = self.mask_svc.compute_moments(samples)
        full_m = self.mask_svc.mask_and_scale(samples, reference_stats=stats)
        c_full, p_full = self.sched.build_contributions(full_m, self.ckpt, self.policy)
        r_full = self.reducer.merge_shards(
            [self.reducer.reduce_shard_contributions("f", c_full, self.policy)], self.policy
        )
        upd_full = self.sched.apply_reduced_step(r_full, p_full, self.ckpt, self.policy)

        partials = []
        for idx in range(0, len(samples), 3):
            chunk_m = self.mask_svc.mask_and_scale(samples[idx : idx + 3], reference_stats=stats)
            c_ch, _ = self.sched.build_contributions(chunk_m, self.ckpt, self.policy)
            partials.append(self.reducer.reduce_shard_contributions(f"c{idx}", c_ch, self.policy))
        r_micro = self.reducer.merge_shards(partials, self.policy)
        upd_micro = self.sched.apply_reduced_step(r_micro, p_full, self.ckpt, self.policy)
        self.assertEqual(upd_full.next_weights, upd_micro.next_weights)
        self.assertEqual(upd_full.next_bias, upd_micro.next_bias)


if __name__ == "__main__":
    unittest.main()
