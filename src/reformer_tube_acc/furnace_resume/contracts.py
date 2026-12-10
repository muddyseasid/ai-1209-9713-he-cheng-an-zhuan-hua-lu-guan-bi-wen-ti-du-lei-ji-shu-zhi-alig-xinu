"""Contracts for infrared-line resume transmission, round-wise row completion, and once-only settlement.

The resume flow models one logical furnace scan epoch whose tube-row samples arrive
over several transport rounds after an infrared link outage.  Partial tube rows are
*suspended* (never settled or published); once every expected tube position is covered
the coordinator settles the canonical deduplicated whole-furnace dataset exactly once
through the existing batch commit entry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from reformer_tube_acc.furnace_row_in.contracts import (
    TubeSkinSample,
    canonical_sample_key,
    sample_to_dict,
)
from reformer_tube_acc.reformer_snap_wal.contracts import compute_payload_sha256

#: Resume session lifecycle phases.
SESSION_PENDING = "pending"          # 未收齐：管排挂起，不结清、不发布权威状态
SESSION_READY = "ready"              # 已收齐：等待系统按结清策略发布
SESSION_SETTLED = "settled"         # 收齐后一次性结清并发布
SESSION_FORCED = "forced_settled"   # 交班时限到达，按覆盖策略强制结清并显式标记

SETTLEMENT_STATUS_COMMITTED = "SETTLED"
SETTLEMENT_STATUS_DEDUPED = "DEDUPED"

#: Public aliases used by the coordinator and HTTP/CLI surfaces.
RESUME_SESSION_PENDING = SESSION_PENDING
RESUME_SESSION_READY = SESSION_READY
RESUME_SESSION_SETTLED = SESSION_SETTLED
RESUME_SESSION_FORCED = SESSION_FORCED


class ResumeError(RuntimeError):
    """Base class for resume coordination failures."""


class ResumeSessionNotFoundError(ResumeError, LookupError):
    """Raised when a resume session id is unknown."""


class ResumePacketConflictError(ResumeError):
    """Raised when a reused packet id carries a different payload digest."""


class ResumeNotCompleteError(ResumeError):
    """Raised by a strict settle attempt while expected tube rows are still missing."""

    def __init__(
        self,
        resume_id: str,
        missing_rows: Sequence[dict[str, Any]] = (),
        coverage_ratio: float = 0.0,
    ) -> None:
        self.resume_id = resume_id
        self.missing_rows = tuple(missing_rows)
        self.coverage_ratio = float(coverage_ratio)
        super().__init__(
            f"resume session {resume_id} not complete: coverage={coverage_ratio:.3f}, "
            f"missing_rows={len(self.missing_rows)}"
        )


class ResumeSessionClosedError(ResumeError):
    """Raised when a brand-new packet arrives after the session has been settled."""


#: Canonical identity of one tube scan measurement: (bank, row, tube, scan round, ts).
SampleKey = tuple[str, str, int, int, int]


def normalize_sample_items(items: Iterable[Any]) -> list[dict[str, Any]]:
    """Normalize TubeSkinSample instances and mappings into JSON-safe dictionaries."""
    normalized: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, TubeSkinSample):
            normalized.append(sample_to_dict(item))
        elif isinstance(item, dict):
            normalized.append(dict(item))
        else:
            raise TypeError(f"unsupported sample item type: {type(item).__name__}")
    return normalized


@dataclass(frozen=True)
class RowExpectation:
    """Expected tube positions of one furnace tube row within one infrared scan round."""

    bank_id: str
    row_code: str
    tube_nos: tuple[int, ...] = ()
    scan_seq: int = 1

    @classmethod
    def grid(
        cls,
        bank_id: str,
        row_code: str,
        tube_count: int,
        scan_seq: int = 1,
    ) -> "RowExpectation":
        """Build a contiguous ``1..tube_count`` position expectation."""
        if tube_count <= 0:
            raise ValueError("tube_count must be positive")
        return cls(
            bank_id=str(bank_id).strip(),
            row_code=str(row_code).strip(),
            tube_nos=tuple(range(1, int(tube_count) + 1)),
            scan_seq=int(scan_seq),
        )

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "RowExpectation":
        """Parse a row expectation from a JSON-like mapping."""
        bank_id = str(raw["bank_id"]).strip()
        row_code = str(raw["row_code"]).strip()
        scan_seq = int(raw.get("scan_seq", 1))
        tube_nos_raw = raw.get("tube_nos")
        if tube_nos_raw is not None:
            tube_nos = tuple(int(v) for v in tube_nos_raw)
        else:
            tube_count = int(raw.get("tube_count", 0))
            if tube_count > 0:
                tube_nos = tuple(range(1, tube_count + 1))
            else:
                tube_nos = ()
        return cls(bank_id=bank_id, row_code=row_code, tube_nos=tube_nos, scan_seq=scan_seq)

    def expected_keys(self) -> tuple[SampleKey, ...]:
        """Return the canonical 5-tuple keys with a zero timestamp placeholder."""
        return tuple(
            (self.bank_id, self.row_code, int(tube_no), int(self.scan_seq), 0)
            for tube_no in self.tube_nos
        )

    def position_keys(self) -> tuple[tuple[str, str, int, int], ...]:
        """Return the stable tube-position identity ``(bank, row, tube, scan round)``."""
        return tuple(
            (self.bank_id, self.row_code, int(tube_no), int(self.scan_seq))
            for tube_no in self.tube_nos
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "bank_id": self.bank_id,
            "row_code": self.row_code,
            "tube_nos": list(self.tube_nos),
            "tube_count": len(self.tube_nos),
            "scan_seq": self.scan_seq,
        }


@dataclass(frozen=True)
class ResumeSettlementPolicy:
    """System-side decision rule for when a collected resume epoch may be settled/published.

    The default policy waits for 100% row coverage and auto-settles as soon as the last
    expected position arrives, so partial furnaces are never published.  A shift-handover
    deadline may explicitly force a partial settlement (``allow_force_settle``); the
    resulting report is flagged ``forced`` and carries the achieved coverage ratio.
    """

    auto_settle: bool = True
    required_coverage_ratio: float = 1.0
    allow_force_settle: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < float(self.required_coverage_ratio) <= 1.0:
            raise ValueError("required_coverage_ratio must be in (0, 1]")

    @classmethod
    def from_mapping(cls, raw: Any) -> "ResumeSettlementPolicy | None":
        if raw is None:
            return None
        if isinstance(raw, ResumeSettlementPolicy):
            return raw
        if not isinstance(raw, dict):
            raise ValueError("settlement policy must be an object")
        return cls(
            auto_settle=bool(raw.get("auto_settle", True)),
            required_coverage_ratio=float(raw.get("required_coverage_ratio", 1.0)),
            allow_force_settle=bool(raw.get("allow_force_settle", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "auto_settle": self.auto_settle,
            "required_coverage_ratio": self.required_coverage_ratio,
            "allow_force_settle": self.allow_force_settle,
        }


@dataclass(frozen=True)
class ResumePacket:
    """One fragmented continuation packet belonging to a resume session.

    ``packet_id`` is the client-side idempotency key: retries reuse the same id and the
    same payload digest.  Sample-level canonical keys provide a second dedup line so a
    retried packet re-wrapped under a new id still cannot double-count tubes.
    """

    packet_id: str
    samples: tuple[Any, ...] = ()
    round_seq: int = 0
    chunk_index: int = 0
    chunk_total: int = 0
    attempt: int = 1

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "ResumePacket":
        """Build a packet from a request mapping (``samples`` may be mappings or samples)."""
        if not isinstance(payload, dict):
            raise ValueError("resume packet payload must be an object")
        packet_id = str(payload.get("packet_id") or payload.get("packet_ref") or "").strip()
        if not packet_id:
            raise ValueError("packet_id is required for resume packets")
        raw_samples = payload.get("samples", ())
        if not isinstance(raw_samples, (list, tuple)):
            raise ValueError("packet samples must be a list")
        return cls(
            packet_id=packet_id,
            samples=tuple(raw_samples),
            round_seq=int(payload.get("round_seq", payload.get("round", 0)) or 0),
            chunk_index=int(payload.get("chunk_index", 0) or 0),
            chunk_total=int(payload.get("chunk_total", 0) or 0),
            attempt=int(payload.get("attempt", 1) or 1),
        )

    def normalized_samples(self) -> list[dict[str, Any]]:
        return normalize_sample_items(self.samples)

    def digest(self) -> str:
        """Deterministic SHA-256 over the packet sample payload.

        Delivery metadata (``attempt``/``round_seq``/chunk counters) is intentionally
        excluded: a transport retry may redeliver the same data with a new attempt marker
        and must still be recognized as the same idempotent packet.
        """
        return compute_payload_sha256({"samples": self.normalized_samples()})

    def to_dict(self) -> dict[str, Any]:
        return {
            "packet_id": self.packet_id,
            "round_seq": self.round_seq,
            "chunk_index": self.chunk_index,
            "chunk_total": self.chunk_total,
            "attempt": self.attempt,
            "sample_count": len(self.samples),
            "payload_sha256": self.digest(),
        }


@dataclass(frozen=True)
class ResumeRowCoverage:
    """Coverage detail for one expected tube row / scan round."""

    bank_id: str
    row_code: str
    scan_seq: int
    expected_tube_nos: tuple[int, ...]
    covered_tube_nos: tuple[int, ...]
    missing_tube_nos: tuple[int, ...]
    complete: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "bank_id": self.bank_id,
            "row_code": self.row_code,
            "scan_seq": self.scan_seq,
            "expected_tube_nos": list(self.expected_tube_nos),
            "covered_tube_nos": list(self.covered_tube_nos),
            "missing_tube_nos": list(self.missing_tube_nos),
            "complete": self.complete,
        }


@dataclass(frozen=True)
class ResumeSessionSnapshot:
    """Immutable-ish public view of a resume session and its collection progress."""

    resume_id: str
    status: str
    window_start_ms: int
    window_end_ms: int
    late_grace_ms: int
    batch_size: int
    settlement_policy: dict[str, Any]
    expected_row_count: int
    complete_row_count: int
    expected_position_count: int
    covered_position_count: int
    coverage_ratio: float
    rows: tuple[ResumeRowCoverage, ...]
    missing_rows: tuple[dict[str, Any], ...]
    unique_sample_count: int
    real_sample_count: int
    padded_sample_count: int
    packet_count: int
    packet_replay_count: int
    duplicate_sample_count: int
    future_rejected: int
    expired_rejected: int
    malformed_rejected: int
    rounds_seen: tuple[int, ...]
    settled: bool
    forced: bool
    settlement: dict[str, Any] | None
    created_ms: int
    updated_ms: int

    def is_complete(self) -> bool:
        return self.coverage_ratio >= 1.0 and self.expected_position_count > 0

    @property
    def complete(self) -> bool:
        """Attribute-style completeness flag for callers and HTTP consumers."""
        return self.is_complete()

    def to_dict(self) -> dict[str, Any]:
        return {
            "resume_id": self.resume_id,
            "status": self.status,
            "complete": self.is_complete(),
            "window_start_ms": self.window_start_ms,
            "window_end_ms": self.window_end_ms,
            "late_grace_ms": self.late_grace_ms,
            "batch_size": self.batch_size,
            "settlement_policy": dict(self.settlement_policy),
            "expected_row_count": self.expected_row_count,
            "complete_row_count": self.complete_row_count,
            "expected_position_count": self.expected_position_count,
            "covered_position_count": self.covered_position_count,
            "coverage_ratio": round(self.coverage_ratio, 12),
            "rows": [row.to_dict() for row in self.rows],
            "missing_rows": [dict(row) for row in self.missing_rows],
            "unique_sample_count": self.unique_sample_count,
            "real_sample_count": self.real_sample_count,
            "padded_sample_count": self.padded_sample_count,
            "packet_count": self.packet_count,
            "packet_replay_count": self.packet_replay_count,
            "duplicate_sample_count": self.duplicate_sample_count,
            "future_rejected": self.future_rejected,
            "expired_rejected": self.expired_rejected,
            "malformed_rejected": self.malformed_rejected,
            "rounds_seen": list(self.rounds_seen),
            "settled": self.settled,
            "forced": self.forced,
            "settlement": dict(self.settlement) if self.settlement else None,
            "created_ms": self.created_ms,
            "updated_ms": self.updated_ms,
        }


@dataclass(frozen=True)
class ResumeIngestReport:
    """Result of ingesting one continuation packet into a resume session."""

    resume_id: str
    packet_id: str
    packet_replayed: bool
    packet_digest: str
    accepted_new_samples: int
    duplicate_samples: int
    future_rejected: int
    expired_rejected: int
    malformed_rejected: int
    session: ResumeSessionSnapshot
    settlement: "ResumeSettlementReport | None" = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "resume_id": self.resume_id,
            "packet_id": self.packet_id,
            "packet_replayed": self.packet_replayed,
            "packet_digest": self.packet_digest,
            "accepted_new_samples": self.accepted_new_samples,
            "duplicate_samples": self.duplicate_samples,
            "future_rejected": self.future_rejected,
            "expired_rejected": self.expired_rejected,
            "malformed_rejected": self.malformed_rejected,
            "session": self.session.to_dict(),
            "settlement": self.settlement.to_dict() if self.settlement else None,
        }


@dataclass(frozen=True)
class ResumeSettlementReport:
    """The single once-only whole-furnace settlement result (life state + trip refresh)."""

    resume_id: str
    batch_id: str
    status: str
    revision: int
    policy_version: str
    already_settled: bool
    deduplicated: bool
    forced: bool
    coverage_ratio: float
    complete_row_count: int
    expected_row_count: int
    sample_count: int
    duplicate_sample_count: int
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
    canonical_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "resume_id": self.resume_id,
            "batch_id": self.batch_id,
            "status": self.status,
            "revision": self.revision,
            "policy_version": self.policy_version,
            "settled_once": not self.already_settled or self.deduplicated,
            "already_settled": self.already_settled,
            "deduplicated": self.deduplicated,
            "forced": self.forced,
            "coverage_ratio": round(self.coverage_ratio, 12),
            "complete_row_count": self.complete_row_count,
            "expected_row_count": self.expected_row_count,
            "sample_count": self.sample_count,
            "duplicate_sample_count": self.duplicate_sample_count,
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
class ResumeReplayReport:
    """Adversarial resume verification summary across the required invariants."""

    total_scenarios: int
    passed_scenarios: int
    all_passed: bool
    scenarios: dict[str, bool]
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_scenarios": self.total_scenarios,
            "passed_scenarios": self.passed_scenarios,
            "all_passed": self.all_passed,
            "scenarios": dict(self.scenarios),
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class ResumeScalePoint:
    """Single resume scale measurement for throughput and tracemalloc memory."""

    items: int
    packets: int
    retries: int
    elapsed_ms: float
    throughput_items_s: float
    p95_packet_ms: float
    peak_mem_kb: float


@dataclass(frozen=True)
class ResumeScaleReport:
    """O(N) resume transmission scale report with time and memory ratio budgets."""

    small_scale: ResumeScalePoint
    target_scale: ResumeScalePoint
    latency_scale_ratio: float
    memory_scale_ratio: float
    linear_ok: bool
    memory_cap_kb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "small_scale": self.small_scale.__dict__,
            "target_scale": self.target_scale.__dict__,
            "latency_scale_ratio": round(self.latency_scale_ratio, 4),
            "memory_scale_ratio": round(self.memory_scale_ratio, 4),
            "memory_cap_kb": self.memory_cap_kb,
            "linear_ok": self.linear_ok,
        }


def row_key_of(sample: TubeSkinSample) -> tuple[str, str]:
    """Return the canonical tube-row identity ``(bank_id, row_code)``."""
    return (sample.bank_id, sample.row_code)


def sample_identity(sample: TubeSkinSample) -> SampleKey:
    """Return the canonical dedup identity of a sample."""
    return canonical_sample_key(sample)


# ---------------------------------------------------------------------------
# Concise aliases for callers that think in terms of a resume "session/settlement".
# ---------------------------------------------------------------------------
ResumeSession = ResumeSessionSnapshot
ResumeSettlement = ResumeSettlementReport
ResumeRoundPacket = ResumePacket
