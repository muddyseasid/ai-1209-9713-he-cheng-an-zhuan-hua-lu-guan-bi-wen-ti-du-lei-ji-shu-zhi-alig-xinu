"""Pyrometer sentinel isolation, padding zero-masking, and shifted moment scaling."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from reformer_tube_acc.furnace_row_in.contracts import TubeSkinSample, canonical_sample_key
from reformer_tube_acc.pyro_sentinel_mask.contracts import (
    MaskedBatchOutput,
    MaskedTubeRecord,
    MomentStats,
)
from reformer_tube_acc.reformer_snap_wal.contracts import BoundaryPolicy


def _pairwise_float_sum(values: Sequence[float]) -> float:
    """Deterministic balanced binary-tree float summation."""
    n = len(values)
    if n == 0:
        return 0.0
    if n == 1:
        return float(values[0])
    if n == 2:
        return float(values[0]) + float(values[1])
    mid = n // 2
    return _pairwise_float_sum(values[:mid]) + _pairwise_float_sum(values[mid:])


class PyroSentinelMaskService:
    """Filters pyrometer sentinels, masks padded tube slots, and scales features."""

    def __init__(self, policy: BoundaryPolicy) -> None:
        self.policy = policy

    def with_policy(self, policy: BoundaryPolicy) -> "PyroSentinelMaskService":
        """Return a mask service bound to the given boundary policy."""
        return PyroSentinelMaskService(policy)

    def inspect_sample(self, sample: TubeSkinSample) -> tuple[bool, str]:
        """Return (is_valid, rejection_reason) for a single tube sample."""
        if sample.slot_padded:
            return False, "slot_padded"
        values = sample.feature_vector() + (float(sample.creep_damage_rate),)
        for val in values:
            if not math.isfinite(val):
                return False, "non_finite"
            for sent in self.policy.sentinels:
                if math.isclose(val, sent, rel_tol=0.0, abs_tol=1e-9):
                    return False, "pyrometer_sentinel"
        if sample.steam_carbon_ratio <= 0.0:
            return False, "invalid_steam_carbon"
        if sample.tube_pressure_mpa < 0.0:
            return False, "invalid_pressure"
        return True, ""

    def compute_moments(self, samples: Iterable[TubeSkinSample]) -> MomentStats:
        """Compute shifted-anchor mean and std across valid non-padded samples only."""
        ordered = sorted(samples, key=canonical_sample_key)
        valid_samples: list[TubeSkinSample] = []
        padded_count = 0
        sentinel_count = 0

        for sample in ordered:
            ok, reason = self.inspect_sample(sample)
            if ok:
                valid_samples.append(sample)
            elif reason == "slot_padded":
                padded_count += 1
            else:
                sentinel_count += 1

        anchors = self.policy.feature_anchors
        if not valid_samples:
            return MomentStats(
                valid_count=0,
                padded_count=padded_count,
                sentinel_count=sentinel_count,
                anchors=anchors,
                means=anchors,
                stds=tuple(self.policy.min_scale_floor for _ in range(5)),  # type: ignore[arg-type]
                zero_var_dims=(0, 1, 2, 3, 4),
            )

        # Anchor around first valid canonical sample to eliminate catastrophic cancellation
        # even when samples carry huge baseline offsets (e.g. 1e6 + delta).
        first_vec = valid_samples[0].feature_vector()
        local_anchors = tuple(
            first_vec[d] if abs(first_vec[d] - anchors[d]) > 100.0 else anchors[d]
            for d in range(5)
        )

        shifted_cols: list[list[float]] = [[] for _ in range(5)]
        for sample in valid_samples:
            vec = sample.feature_vector()
            for dim in range(5):
                shifted_cols[dim].append(vec[dim] - local_anchors[dim])

        count = float(len(valid_samples))
        means_list: list[float] = []
        stds_list: list[float] = []
        zero_var_dims: list[int] = []
        floor = self.policy.min_scale_floor

        for dim in range(5):
            col = shifted_cols[dim]
            delta_mean = _pairwise_float_sum(col) / count
            mean_val = local_anchors[dim] + delta_mean
            means_list.append(mean_val)
            sq_diffs = [(x - delta_mean) * (x - delta_mean) for x in col]
            var_val = max(0.0, _pairwise_float_sum(sq_diffs) / count)
            raw_std = math.sqrt(var_val)
            if raw_std < floor:
                zero_var_dims.append(dim)
                stds_list.append(floor)
            else:
                stds_list.append(raw_std)

        return MomentStats(
            valid_count=len(valid_samples),
            padded_count=padded_count,
            sentinel_count=sentinel_count,
            anchors=(
                local_anchors[0],
                local_anchors[1],
                local_anchors[2],
                local_anchors[3],
                local_anchors[4],
            ),
            means=(means_list[0], means_list[1], means_list[2], means_list[3], means_list[4]),
            stds=(stds_list[0], stds_list[1], stds_list[2], stds_list[3], stds_list[4]),
            zero_var_dims=tuple(zero_var_dims),
        )

    def mask_and_scale(
        self,
        samples: Iterable[TubeSkinSample],
        reference_stats: MomentStats | None = None,
    ) -> MaskedBatchOutput:
        """Mask invalid/padded slots to exact zero and normalize valid features."""
        ordered = sorted(samples, key=canonical_sample_key)
        stats = reference_stats if reference_stats is not None else self.compute_moments(ordered)
        zeros = (0.0, 0.0, 0.0, 0.0, 0.0)
        records: list[MaskedTubeRecord] = []

        for sample in ordered:
            ok, reason = self.inspect_sample(sample)
            if not ok:
                records.append(
                    MaskedTubeRecord(
                        sample=sample,
                        valid=False,
                        mask_weight=0.0,
                        shifted_features=zeros,
                        scaled_features=zeros,
                        quarantine_reason=reason,
                    )
                )
                continue

            vec = sample.feature_vector()
            shifted = tuple(vec[d] - stats.means[d] for d in range(5))
            scaled = tuple(shifted[d] / stats.stds[d] for d in range(5))
            records.append(
                MaskedTubeRecord(
                    sample=sample,
                    valid=True,
                    mask_weight=1.0,
                    shifted_features=(shifted[0], shifted[1], shifted[2], shifted[3], shifted[4]),
                    scaled_features=(scaled[0], scaled[1], scaled[2], scaled[3], scaled[4]),
                    quarantine_reason="",
                )
            )

        return MaskedBatchOutput(
            policy_version=self.policy.policy_version,
            policy_digest=self.policy.policy_digest,
            records=tuple(records),
            stats=stats,
        )
