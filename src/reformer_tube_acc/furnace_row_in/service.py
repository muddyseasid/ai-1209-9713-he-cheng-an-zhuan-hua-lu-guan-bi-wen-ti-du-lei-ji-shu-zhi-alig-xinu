"""Ingestion, window boundary checks, and padded micro-batch chunking."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from reformer_tube_acc.furnace_row_in.contracts import (
    IngestionReport,
    RowMicroBatch,
    TubeSkinSample,
    WindowSpec,
    canonical_sample_key,
    sample_from_mapping,
)


class FurnaceRowInService:
    """Validates tube-row sampling windows and emits padded canonical micro-batches."""

    def __init__(self, default_late_grace_ms: int = 5000) -> None:
        if default_late_grace_ms < 0:
            raise ValueError("default_late_grace_ms must be non-negative")
        self.default_late_grace_ms = default_late_grace_ms

    @staticmethod
    def build_padding_slot(anchor_ts_ms: int, slot_index: int) -> TubeSkinSample:
        """Create an explicit zero-contribution padding slot for fixed micro-batches."""
        return TubeSkinSample(
            bank_id="PAD-BANK",
            row_code="PAD-ROW",
            tube_no=-(slot_index + 1),
            scan_seq=-1,
            ts_ms=anchor_ts_ms,
            skin_temp_c=0.0,
            steam_carbon_ratio=0.0,
            flue_gas_temp_c=0.0,
            tube_pressure_mpa=0.0,
            burner_firing_pct=0.0,
            creep_damage_rate=0.0,
            slot_padded=True,
        )

    @staticmethod
    def _is_structurally_valid(sample: TubeSkinSample) -> bool:
        if not sample.bank_id or not sample.row_code:
            return False
        if not sample.slot_padded and sample.tube_no < 0:
            return False
        return True

    def coerce_samples(
        self, raw_items: Iterable[TubeSkinSample | dict[str, object]]
    ) -> tuple[list[TubeSkinSample], int]:
        """Convert raw mappings to TubeSkinSample instances, counting malformed items."""
        parsed: list[TubeSkinSample] = []
        malformed = 0
        for item in raw_items:
            if isinstance(item, TubeSkinSample):
                if self._is_structurally_valid(item):
                    parsed.append(item)
                else:
                    malformed += 1
                continue
            if isinstance(item, dict):
                try:
                    sample = sample_from_mapping(item)
                except (KeyError, TypeError, ValueError):
                    malformed += 1
                    continue
                if self._is_structurally_valid(sample):
                    parsed.append(sample)
                else:
                    malformed += 1
                continue
            malformed += 1
        return parsed, malformed

    def ingest_and_chunk(
        self,
        raw_items: Iterable[TubeSkinSample | dict[str, object]],
        window: WindowSpec,
        batch_size: int = 8,
        pad_tail: bool = True,
    ) -> IngestionReport:
        """Filter samples by time window, sort canonically, and slice micro-batches."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        parsed, malformed = self.coerce_samples(raw_items)
        lower_bound = window.window_start_ms - window.late_grace_ms
        upper_bound = window.window_end_ms

        accepted: list[TubeSkinSample] = []
        future_rejected = 0
        expired_rejected = 0
        total_input = len(parsed) + malformed

        for sample in parsed:
            if sample.ts_ms > upper_bound:
                future_rejected += 1
                continue
            if sample.ts_ms < lower_bound:
                expired_rejected += 1
                continue
            accepted.append(sample)

        real_samples = [s for s in accepted if not s.slot_padded]
        padded_inputs = [s for s in accepted if s.slot_padded]
        ordered = sorted(real_samples, key=canonical_sample_key) + sorted(
            padded_inputs, key=canonical_sample_key
        )

        chunks: list[RowMicroBatch] = []
        for idx in range(0, len(ordered), batch_size):
            slice_items = list(ordered[idx : idx + batch_size])
            real_count = sum(1 for item in slice_items if not item.slot_padded)
            padded_count = len(slice_items) - real_count
            if pad_tail and len(slice_items) < batch_size:
                pad_needed = batch_size - len(slice_items)
                for p_idx in range(pad_needed):
                    slice_items.append(self.build_padding_slot(window.window_end_ms, p_idx))
                padded_count += pad_needed
            chunks.append(
                RowMicroBatch(
                    chunk_index=len(chunks),
                    samples=tuple(slice_items),
                    real_count=real_count,
                    padded_count=padded_count,
                )
            )

        return IngestionReport(
            accepted_samples=tuple(ordered),
            chunks=tuple(chunks),
            future_rejected=future_rejected,
            expired_rejected=expired_rejected,
            malformed_rejected=malformed,
            total_input=total_input,
        )

    def split_by_bank_shards(
        self,
        samples: Iterable[TubeSkinSample],
        shard_count: int = 3,
    ) -> list[list[TubeSkinSample]]:
        """Partition samples across deterministic bank shards for distributed reduction."""
        if shard_count <= 0:
            raise ValueError("shard_count must be positive")
        buckets: dict[int, list[TubeSkinSample]] = defaultdict(list)
        for sample in samples:
            bank_sig = sum(ord(ch) for ch in sample.bank_id) + sum(ord(ch) for ch in sample.row_code)
            buckets[bank_sig % shard_count].append(sample)
        return [buckets[idx] for idx in range(shard_count) if buckets[idx]]
