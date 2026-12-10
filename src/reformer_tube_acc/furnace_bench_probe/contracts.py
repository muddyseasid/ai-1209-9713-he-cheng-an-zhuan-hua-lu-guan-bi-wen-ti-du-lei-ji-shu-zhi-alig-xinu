"""End-to-end reformer pipeline, 5-way parity, fault replay, and bench contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FiveWayParityReport:
    """Comparison across single-item, micro-batch, full-batch, shuffled, and sharded modes."""

    max_weight_delta: float
    max_bias_delta: float
    parity_ok: bool
    canonical_digests: dict[str, str]
    mode_steps: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_weight_delta": self.max_weight_delta,
            "max_bias_delta": self.max_bias_delta,
            "parity_ok": self.parity_ok,
            "canonical_digests": self.canonical_digests,
            "mode_steps": self.mode_steps,
        }


@dataclass(frozen=True)
class PipelineCommitResponse:
    """Result of executing and persisting a reformer tube batch."""

    batch_id: str
    status: str
    revision: int
    policy_version: str
    deduplicated: bool
    overtemp_trip_active: bool
    parity_delta: float
    active_count: int
    masked_count: int
    quarantined_count: int
    long_tail_count: int
    future_rejected: int
    expired_rejected: int
    weights: tuple[float, float, float, float, float]
    bias: float
    step: int
    canonical_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "status": self.status,
            "revision": self.revision,
            "policy_version": self.policy_version,
            "deduplicated": self.deduplicated,
            "overtemp_trip_active": self.overtemp_trip_active,
            "parity_delta": self.parity_delta,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "quarantined_count": self.quarantined_count,
            "long_tail_count": self.long_tail_count,
            "future_rejected": self.future_rejected,
            "expired_rejected": self.expired_rejected,
            "weights": list(self.weights),
            "bias": self.bias,
            "step": self.step,
            "canonical_digest": self.canonical_digest,
        }


@dataclass(frozen=True)
class BenchScalePoint:
    """Single scale measurement for throughput, P95 batch latency, and peak memory."""

    items: int
    batch_size: int
    elapsed_ms: float
    throughput_items_s: float
    p95_batch_ms: float
    peak_mem_kb: float


@dataclass(frozen=True)
class LinearBenchReport:
    """Multi-scale O(N) performance and tracemalloc memory budget report."""

    small_scale: BenchScalePoint
    target_scale: BenchScalePoint
    latency_scale_ratio: float
    memory_scale_ratio: float
    linear_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "small_scale": self.small_scale.__dict__,
            "target_scale": self.target_scale.__dict__,
            "latency_scale_ratio": round(self.latency_scale_ratio, 4),
            "memory_scale_ratio": round(self.memory_scale_ratio, 4),
            "linear_ok": self.linear_ok,
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Summary of adversarial fault-replay checks across numerical and ledger paths."""

    total_scenarios: int
    passed_scenarios: int
    all_passed: bool
    scenarios: dict[str, bool]
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_scenarios": self.total_scenarios,
            "passed_scenarios": self.passed_scenarios,
            "all_passed": self.all_passed,
            "scenarios": self.scenarios,
            "details": self.details,
        }
