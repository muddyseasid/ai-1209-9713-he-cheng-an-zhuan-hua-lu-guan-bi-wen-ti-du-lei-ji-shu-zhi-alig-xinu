"""Pyrometer sentinel filtering, zero-padding mask, and shifted scaling contracts."""

from __future__ import annotations

from dataclasses import dataclass

from reformer_tube_acc.furnace_row_in.contracts import TubeSkinSample


@dataclass(frozen=True)
class MaskedTubeRecord:
    """Normalized reformer tube sample with explicit validity mask and raw anchor delta."""

    sample: TubeSkinSample
    valid: bool
    mask_weight: float
    shifted_features: tuple[float, float, float, float, float]
    scaled_features: tuple[float, float, float, float, float]
    quarantine_reason: str = ""


@dataclass(frozen=True)
class MomentStats:
    """Shifted-anchor feature statistics computed exclusively over valid tube slots."""

    valid_count: int
    padded_count: int
    sentinel_count: int
    anchors: tuple[float, float, float, float, float]
    means: tuple[float, float, float, float, float]
    stds: tuple[float, float, float, float, float]
    zero_var_dims: tuple[int, ...]


@dataclass(frozen=True)
class MaskedBatchOutput:
    """Masked and normalized batch bound to an active BoundaryPolicy."""

    policy_version: str
    policy_digest: str
    records: tuple[MaskedTubeRecord, ...]
    stats: MomentStats
