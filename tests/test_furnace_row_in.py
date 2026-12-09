"""Unit tests for furnace_row_in ingestion, windowing, and micro-batching."""

from __future__ import annotations

import unittest

from reformer_tube_acc.furnace_row_in import (
    FurnaceRowInService,
    TubeSkinSample,
    WindowSpec,
)


def _sample(tube_no: int, ts_ms: int, bank: str = "BANK-N1", row: str = "ROW-A") -> TubeSkinSample:
    return TubeSkinSample(
        bank_id=bank,
        row_code=row,
        tube_no=tube_no,
        scan_seq=1,
        ts_ms=ts_ms,
        skin_temp_c=922.5 + tube_no * 0.5,
        steam_carbon_ratio=3.2,
        flue_gas_temp_c=985.0,
        tube_pressure_mpa=3.1,
        burner_firing_pct=78.0,
        creep_damage_rate=0.02,
    )


class TestFurnaceRowIn(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FurnaceRowInService(default_late_grace_ms=5000)
        self.window = WindowSpec(window_start_ms=10_000, window_end_ms=20_000, late_grace_ms=2_000)

    def test_future_window_samples_are_blocked(self) -> None:
        items = [_sample(1, 15_000), _sample(2, 20_001), _sample(3, 25_000)]
        report = self.svc.ingest_and_chunk(items, self.window, batch_size=4)
        self.assertEqual(report.future_rejected, 2)
        self.assertEqual(len(report.accepted_samples), 1)

    def test_expired_late_samples_rejected_and_grace_honored(self) -> None:
        items = [_sample(1, 8_000), _sample(2, 7_999), _sample(3, 12_000)]
        report = self.svc.ingest_and_chunk(items, self.window, batch_size=4)
        self.assertEqual(report.expired_rejected, 1)
        self.assertEqual([s.tube_no for s in report.accepted_samples], [1, 3])

    def test_tail_padding_slots_inserted_for_fixed_chunks(self) -> None:
        items = [_sample(i, 12_000 + i) for i in range(1, 6)]
        report = self.svc.ingest_and_chunk(items, self.window, batch_size=4, pad_tail=True)
        self.assertEqual(len(report.chunks), 2)
        self.assertEqual(report.chunks[0].real_count, 4)
        self.assertEqual(report.chunks[0].padded_count, 0)
        self.assertEqual(report.chunks[1].real_count, 1)
        self.assertEqual(report.chunks[1].padded_count, 3)
        self.assertTrue(all(s.slot_padded for s in report.chunks[1].samples[1:]))

    def test_canonical_ordering_independent_of_arrival_order(self) -> None:
        forward = [_sample(i, 11_000 + i) for i in range(1, 7)]
        reversed_items = list(reversed(forward))
        rep_a = self.svc.ingest_and_chunk(forward, self.window, batch_size=3)
        rep_b = self.svc.ingest_and_chunk(reversed_items, self.window, batch_size=3)
        self.assertEqual(rep_a.accepted_samples, rep_b.accepted_samples)

    def test_malformed_dict_entries_counted_and_skipped(self) -> None:
        raw = [
            {"bank_id": "BANK-N1", "row_code": "ROW-A", "tube_no": 1, "scan_seq": 1, "ts_ms": 15_000,
             "skin_temp_c": 920.0, "steam_carbon_ratio": 3.1, "flue_gas_temp_c": 980.0,
             "tube_pressure_mpa": 3.0, "burner_firing_pct": 75.0, "creep_damage_rate": 0.01},
            {"bank_id": "", "row_code": "ROW-A", "tube_no": 2},
            "not-a-dict",
        ]
        report = self.svc.ingest_and_chunk(raw, self.window, batch_size=4)
        self.assertEqual(report.malformed_rejected, 2)
        self.assertEqual(len(report.accepted_samples), 1)

    def test_bank_shard_partitioning_preserves_all_samples(self) -> None:
        items = [
            _sample(1, 12_000, bank="BANK-N1", row="ROW-A"),
            _sample(2, 12_100, bank="BANK-N2", row="ROW-B"),
            _sample(3, 12_200, bank="BANK-S1", row="ROW-C"),
            _sample(4, 12_300, bank="BANK-S2", row="ROW-D"),
        ]
        shards = self.svc.split_by_bank_shards(items, shard_count=3)
        flattened = [s for shard in shards for s in shard]
        self.assertEqual(len(flattened), 4)
        self.assertEqual(set(s.tube_no for s in flattened), {1, 2, 3, 4})


if __name__ == "__main__":
    unittest.main()
