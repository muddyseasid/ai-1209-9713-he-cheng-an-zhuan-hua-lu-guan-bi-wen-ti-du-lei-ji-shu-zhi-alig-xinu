"""Unit tests for pyro_sentinel_mask filtering, padding zero-mask, and scaling."""

from __future__ import annotations

import math
import unittest

from reformer_tube_acc.furnace_row_in import FurnaceRowInService, TubeSkinSample
from reformer_tube_acc.pyro_sentinel_mask import PyroSentinelMaskService
from reformer_tube_acc.reformer_snap_wal import load_defaults_config, policy_from_config


def _tube(tube_no: int, temp: float, sc: float = 3.2, padded: bool = False) -> TubeSkinSample:
    return TubeSkinSample(
        bank_id="BANK-N1",
        row_code="ROW-A",
        tube_no=tube_no,
        scan_seq=1,
        ts_ms=10_000 + tube_no,
        skin_temp_c=temp,
        steam_carbon_ratio=sc,
        flue_gas_temp_c=985.0 + tube_no * 0.4,
        tube_pressure_mpa=3.1 + tube_no * 0.02,
        burner_firing_pct=78.0 + tube_no * 0.5,
        creep_damage_rate=0.02,
        slot_padded=padded,
    )


class TestPyroSentinelMask(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = policy_from_config(load_defaults_config())
        self.svc = PyroSentinelMaskService(self.policy)

    def test_padding_slots_excluded_from_moments_and_zero_masked(self) -> None:
        valid = [_tube(1, 918.0), _tube(2, 922.0), _tube(3, 926.0)]
        padded = [FurnaceRowInService.build_padding_slot(10_010, i) for i in range(5)]
        stats_clean = self.svc.compute_moments(valid)
        masked = self.svc.mask_and_scale(valid + padded)
        self.assertEqual(masked.stats.valid_count, 3)
        self.assertEqual(masked.stats.padded_count, 5)
        self.assertAlmostEqual(masked.stats.means[0], stats_clean.means[0], places=12)
        self.assertAlmostEqual(masked.stats.stds[0], stats_clean.stds[0], places=12)
        pad_recs = [r for r in masked.records if r.sample.slot_padded]
        self.assertTrue(all(r.mask_weight == 0.0 and r.scaled_features == (0.0,) * 5 for r in pad_recs))

    def test_pyrometer_sentinels_and_non_finite_values_isolated(self) -> None:
        samples = [
            _tube(1, 919.0),
            _tube(2, 921.0),
            _tube(3, -999.0),
            _tube(4, 9999.0),
            _tube(5, float("nan")),
            _tube(6, 920.0, sc=0.0),
        ]
        masked = self.svc.mask_and_scale(samples)
        self.assertEqual(masked.stats.valid_count, 2)
        self.assertEqual(masked.stats.sentinel_count, 4)
        self.assertAlmostEqual(masked.stats.means[0], 920.0, places=12)

    def test_shifted_moments_resist_large_baseline_offset_cancellation(self) -> None:
        offset = 1_000_000.0
        base = [_tube(1, 918.0), _tube(2, 920.0), _tube(3, 922.0), _tube(4, 924.0)]
        shifted = [_tube(1, offset + 918.0), _tube(2, offset + 920.0), _tube(3, offset + 922.0), _tube(4, offset + 924.0)]
        s_base = self.svc.compute_moments(base)
        s_shift = self.svc.compute_moments(shifted)
        self.assertAlmostEqual(s_base.stds[0], s_shift.stds[0], places=10)
        self.assertAlmostEqual(s_shift.means[0] - offset, s_base.means[0], places=9)

    def test_zero_variance_features_apply_min_scale_floor(self) -> None:
        flat = [_tube(i, 920.0) for i in range(1, 5)]
        flat_same = [
            TubeSkinSample("BANK-N1", "ROW-A", i, 1, 10_000 + i, 920.0, 3.2, 985.0, 3.1, 78.0, 0.01)
            for i in range(1, 5)
        ]
        masked = self.svc.mask_and_scale(flat_same)
        self.assertEqual(masked.stats.zero_var_dims, (0, 1, 2, 3, 4))
        for d in range(5):
            self.assertAlmostEqual(masked.stats.stds[d], self.policy.min_scale_floor)
        for rec in masked.records:
            self.assertTrue(all(math.isfinite(x) for x in rec.scaled_features))

    def test_all_invalid_batch_returns_safe_fallback_stats(self) -> None:
        bad = [_tube(1, -999.0), FurnaceRowInService.build_padding_slot(10_000, 0)]
        masked = self.svc.mask_and_scale(bad)
        self.assertEqual(masked.stats.valid_count, 0)
        self.assertEqual(masked.stats.padded_count, 1)
        self.assertEqual(masked.stats.sentinel_count, 1)
        self.assertTrue(all(not r.valid for r in masked.records))

    def test_masked_output_binds_policy_version_and_digest(self) -> None:
        masked = self.svc.mask_and_scale([_tube(1, 920.0), _tube(2, 922.0)])
        self.assertEqual(masked.policy_version, self.policy.policy_version)
        self.assertEqual(masked.policy_digest, self.policy.policy_digest)


if __name__ == "__main__":
    unittest.main()
