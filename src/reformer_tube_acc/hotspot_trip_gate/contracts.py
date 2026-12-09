"""Hotspot outlier quarantine, long-tail preservation, and parity gate contracts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TubeOutlierSummary:
    """Breakdown of tube deviations across normal, long-tail, and quarantined tiers."""

    total_evaluated: int
    normal_tubes: tuple[str, ...]
    long_tail_tubes: tuple[str, ...]
    quarantined_tubes: tuple[str, ...]
    long_tail_weights: dict[str, float]


@dataclass(frozen=True)
class HotspotGateDecision:
    """Commit admission decision emitted by the reformer hotspot trip gate."""

    approved: bool
    rejection_reason: str
    policy_version: str
    policy_digest: str
    expected_revision: int
    overtemp_trip_active: bool
    quarantine_ratio: float
    long_tail_preserved_count: int
    quarantined_count: int
    parity_delta: float
    parity_ok: bool
