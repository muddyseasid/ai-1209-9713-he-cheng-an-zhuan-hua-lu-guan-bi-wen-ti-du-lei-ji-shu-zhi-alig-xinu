"""Public facade for reformer hotspot trip gate and long-tail preservation."""

from reformer_tube_acc.hotspot_trip_gate.contracts import (
    HotspotGateDecision,
    TubeOutlierSummary,
)
from reformer_tube_acc.hotspot_trip_gate.service import HotspotTripGateService

__all__ = [
    "HotspotGateDecision",
    "HotspotTripGateService",
    "TubeOutlierSummary",
]
