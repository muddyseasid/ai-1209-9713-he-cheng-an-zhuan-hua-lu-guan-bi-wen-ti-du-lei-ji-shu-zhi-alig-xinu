"""Round-wise resume coordinator: suspend incomplete rows, settle the whole furnace once.

The coordinator is a stateful orchestrator over the existing batch entry
:meth:`FurnaceBenchProbeService.submit_and_commit_batch` and therefore over the same
masking, deterministic reduction, creep update, hotspot gate, SQLite WAL idempotency
and audit path.  It never commits a partial furnace: while expected tube rows are
missing the session stays ``pending`` and no checkpoint revision or authoritative trip
flag is published.
"""

from __future__ import annotations

import math
import threading
import time
import tracemalloc
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Sequence

from reformer_tube_acc.furnace_bench_probe.service import FurnaceBenchProbeService
from reformer_tube_acc.furnace_row_in.contracts import (
    TubeSkinSample,
    WindowSpec,
    canonical_sample_key,
)
from reformer_tube_acc.reformer_snap_wal.service import ReformerSnapWalService

from .contracts import (
    RESUME_SESSION_PENDING,
    RESUME_SESSION_READY,
    RESUME_SESSION_SETTLED,
    RESUME_SESSION_FORCED,
    ResumeIngestReport,
    ResumeNotCompleteError,
    ResumePacket,
    ResumePacketConflictError,
    ResumeReplayReport,
    ResumeRowCoverage,
    ResumeSettlementPolicy,
    ResumeSettlementReport,
    ResumeSessionClosedError,
    ResumeSessionNotFoundError,
    ResumeSessionSnapshot,
    ResumeScalePoint,
    ResumeScaleReport,
    RowExpectation,
    SampleKey,
)
from .scenario import (
    build_standard_resume_scenario,
    build_scale_workload,
    build_furnace_grid,
    manifest_from_grid,
)

#: Logical tube-position identity within one infrared scan round.
PositionKey = tuple[str, str, int, int]

#: Absolute tracemalloc peak budget for a 1000-tube resume run (256 MiB).
RESUME_MEMORY_CAP_KB = 256 * 1024
#: Generous wall-clock budget for the target-scale resume workload (30 s).
RESUME_TARGET_ELAPSED_CAP_MS = 30_000.0


def _position_key_from(value: Sequence[Any]) -> PositionKey:
    """Normalize a 4- or 5-element canonical key into a position identity."""
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        raise ValueError(f"invalid position key: {value!r}")
    return (str(value[0]), str(value[1]), int(value[2]), int(value[3]))


@dataclass
class _ResumeSession:
    """Mutable in-process session state guarded by the coordinator lock."""

    resume_id: str
    window: WindowSpec
    batch_size: int
    policy: ResumeSettlementPolicy
    row_expectations: tuple[RowExpectation, ...]
    expected_positions: frozenset[PositionKey]
    policy_version: str | None
    expected_revision: int | None
    created_ms: int
    updated_ms: int
    packets: dict[str, str] = field(default_factory=dict)
    # Dedup store keyed by the platform canonical sample identity (bank, row, tube,
    # scan round, timestamp); tube-position coverage is derived from its 4-prefix.
    samples: dict[SampleKey, TubeSkinSample] = field(default_factory=dict)
    packet_replay_count: int = 0
    duplicate_sample_count: int = 0
    future_rejected: int = 0
    expired_rejected: int = 0
    malformed_rejected: int = 0
    rounds_seen: set[int] = field(default_factory=set)
    status: str = RESUME_SESSION_PENDING
    settlement: ResumeSettlementReport | None = None
    forced: bool = False


class FurnaceResumeCoordinator:
    """Coordinates round-wise continuation packets and exactly-once furnace settlement."""

    def __init__(
        self,
        wal: ReformerSnapWalService,
        probe: FurnaceBenchProbeService | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self.wal = wal
        self.probe = probe or FurnaceBenchProbeService(wal)
        self._sessions: dict[str, _ResumeSession] = {}
        self._lock = threading.RLock()
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))

    # ------------------------------------------------------------------ sessions
    def start_session(
        self,
        resume_id: str,
        window: WindowSpec | None = None,
        *,
        window_start_ms: int | None = None,
        window_end_ms: int | None = None,
        late_grace_ms: int = 5000,
        expected_rows: Sequence[RowExpectation | dict[str, Any]] = (),
        expected_positions: Sequence[Sequence[Any]] = (),
        settlement_policy: ResumeSettlementPolicy | dict[str, Any] | None = None,
        auto_settle: bool | None = None,
        required_coverage_ratio: float | None = None,
        batch_size: int = 8,
        expected_revision: int | None = None,
        policy_version: str | None = None,
        replace_existing: bool = False,
    ) -> ResumeSessionSnapshot:
        """Create (or idempotently return) a resume session with its row completion manifest."""
        if not resume_id or not str(resume_id).strip():
            raise ValueError("resume_id must be non-empty")
        resume_id = str(resume_id).strip()
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        with self._lock:
            existing = self._sessions.get(resume_id)
            if existing is not None and not replace_existing:
                return self._snapshot_locked(existing)

            if window is None:
                if window_start_ms is None or window_end_ms is None:
                    raise ValueError("window or window_start/window_end is required")
                window = WindowSpec(
                    int(window_start_ms), int(window_end_ms), late_grace_ms=int(late_grace_ms)
                )

            policy = ResumeSettlementPolicy.from_mapping(settlement_policy) or ResumeSettlementPolicy()
            if auto_settle is not None or required_coverage_ratio is not None:
                policy = replace(
                    policy,
                    auto_settle=policy.auto_settle if auto_settle is None else bool(auto_settle),
                    required_coverage_ratio=(
                        policy.required_coverage_ratio
                        if required_coverage_ratio is None
                        else float(required_coverage_ratio)
                    ),
                )

            row_exps = tuple(
                r if isinstance(r, RowExpectation) else RowExpectation.from_mapping(r)
                for r in expected_rows
            )
            positions: set[PositionKey] = set()
            for rex in row_exps:
                positions.update(rex.position_keys())
            for raw_key in expected_positions:
                positions.add(_position_key_from(raw_key))

            now_ms = self._clock_ms()
            sess = _ResumeSession(
                resume_id=resume_id,
                window=window,
                batch_size=int(batch_size),
                policy=policy,
                row_expectations=row_exps,
                expected_positions=frozenset(positions),
                policy_version=str(policy_version).strip() if policy_version else None,
                expected_revision=int(expected_revision) if expected_revision is not None else None,
                created_ms=now_ms,
                updated_ms=now_ms,
            )
            self._sessions[resume_id] = sess
            return self._snapshot_locked(sess)

    def get_session_snapshot(self, resume_id: str) -> ResumeSessionSnapshot:
        """Return the current public snapshot of a resume session."""
        with self._lock:
            return self._snapshot_locked(self._require_locked(resume_id))

    def list_sessions(self) -> tuple[ResumeSessionSnapshot, ...]:
        """Return snapshots of all known resume sessions in creation order."""
        with self._lock:
            return tuple(self._snapshot_locked(sess) for sess in self._sessions.values())

    def _require_locked(self, resume_id: str) -> _ResumeSession:
        sess = self._sessions.get(resume_id)
        if sess is None:
            raise ResumeSessionNotFoundError(f"unknown resume session: {resume_id}")
        return sess

    # ------------------------------------------------------------------- packets
    def submit_packet(
        self,
        resume_id: str,
        packet: ResumePacket | dict[str, Any],
    ) -> ResumeIngestReport:
        """Ingest one continuation packet with packet + sample dedup and coverage tracking."""
        if isinstance(packet, dict):
            packet = ResumePacket.from_payload(packet)

        with self._lock:
            sess = self._require_locked(resume_id)
            digest = packet.digest()
            prior_digest = sess.packets.get(packet.packet_id)

            # Exact packet retry (same id + same sample payload): never re-merge.
            if prior_digest is not None:
                if prior_digest != digest:
                    raise ResumePacketConflictError(
                        f"packet {packet.packet_id} was already accepted with a different payload"
                    )
                sess.packet_replay_count += 1
                sess.updated_ms = self._clock_ms()
                return ResumeIngestReport(
                    resume_id=resume_id,
                    packet_id=packet.packet_id,
                    packet_replayed=True,
                    packet_digest=digest,
                    accepted_new_samples=0,
                    duplicate_samples=0,
                    future_rejected=0,
                    expired_rejected=0,
                    malformed_rejected=0,
                    session=self._snapshot_locked(sess),
                    settlement=self._repeat_settlement_locked(sess),
                )

            # A brand-new packet after the session is closed cannot change the result.
            if sess.settlement is not None:
                raise ResumeSessionClosedError(
                    f"resume session {resume_id} is already settled; "
                    "only identical packet retries are accepted"
                )

            parsed, malformed = self.probe.row_in.coerce_samples(packet.samples)
            lower_bound = sess.window.window_start_ms - sess.window.late_grace_ms
            upper_bound = sess.window.window_end_ms

            accepted_new = 0
            duplicate_samples = 0
            future_rejected = 0
            expired_rejected = 0
            for sample in parsed:
                if sample.ts_ms > upper_bound:
                    future_rejected += 1
                    continue
                if sample.ts_ms < lower_bound:
                    expired_rejected += 1
                    continue
                sample_key = canonical_sample_key(sample)
                if sample_key in sess.samples:
                    # Retried / re-wrapped measurement with the same canonical identity.
                    duplicate_samples += 1
                    continue
                sess.samples[sample_key] = sample
                accepted_new += 1

            sess.packets[packet.packet_id] = digest
            sess.malformed_rejected += int(malformed)
            sess.future_rejected += future_rejected
            sess.expired_rejected += expired_rejected
            sess.duplicate_sample_count += duplicate_samples
            if packet.round_seq > 0:
                sess.rounds_seen.add(int(packet.round_seq))
            sess.updated_ms = self._clock_ms()

            coverage = self._coverage_locked(sess)
            settlement_report: ResumeSettlementReport | None = None
            threshold_met = coverage.coverage_ratio >= sess.policy.required_coverage_ratio
            if threshold_met and sess.policy.auto_settle:
                settlement_report = self._settle_locked(
                    sess,
                    force=coverage.coverage_ratio < 1.0,
                    strict=False,
                )
            elif coverage.complete:
                sess.status = RESUME_SESSION_READY
            else:
                sess.status = RESUME_SESSION_PENDING

            return ResumeIngestReport(
                resume_id=resume_id,
                packet_id=packet.packet_id,
                packet_replayed=False,
                packet_digest=digest,
                accepted_new_samples=accepted_new,
                duplicate_samples=duplicate_samples,
                future_rejected=future_rejected,
                expired_rejected=expired_rejected,
                malformed_rejected=int(malformed),
                session=self._snapshot_locked(sess),
                settlement=settlement_report,
            )

    # ----------------------------------------------------------------- settlement
    def settle_session(
        self,
        resume_id: str,
        *,
        force: bool = False,
        expected_revision: int | None = None,
    ) -> ResumeSettlementReport:
        """Settle the collected whole-furnace state exactly once.

        Repeated calls return the original settlement report flagged ``already_settled``
        and never bump the ledger revision again.  A strict settle on an incomplete
        session raises :class:`ResumeNotCompleteError`; ``force=True`` is the explicit
        shift-handover deadline decision and is flagged in the report.
        """
        with self._lock:
            sess = self._require_locked(resume_id)
            if sess.settlement is not None:
                return self._repeat_settlement_locked(sess)
            return self._settle_locked(
                sess, force=force, strict=True, expected_revision=expected_revision
            )

    def preview_furnace_state(self, resume_id: str) -> dict[str, Any]:
        """Compute a read-only provisional trip/life view from currently collected rows.

        This never commits and never touches the WAL checkpoint; it exists so operators
        can distinguish a flickering half-furnace hint from the authoritative trip that
        is only published after the once-only whole-furnace settlement.
        """
        with self._lock:
            sess = self._require_locked(resume_id)
            policy, checkpoint, _ = self.wal.get_active_state()
            merged = self._canonical_samples_locked(sess)
            update, masked_count, future_rej, expired_rej = self.probe.execute_mode(
                merged,
                sess.window,
                policy,
                checkpoint,
                mode="micro_batch",
                batch_size=sess.batch_size,
            )
            decision = self.probe.gate.evaluate_gate(
                update,
                checkpoint,
                policy,
                expected_revision=checkpoint.revision,
                parity_delta=0.0,
                batch_frozen=False,
            )
            return {
                "resume_id": resume_id,
                "provisional": True,
                "settled": sess.settlement is not None,
                "sample_count": len(merged),
                "coverage_ratio": round(self._coverage_locked(sess).coverage_ratio, 12),
                "overtemp_trip_active": bool(decision.overtemp_trip_active),
                "max_valid_skin_temp_c": update.max_valid_skin_temp_c,
                "quarantine_ratio": round(decision.quarantine_ratio, 12),
                "active_count": update.active_count,
                "quarantined_count": decision.quarantined_count,
                "masked_count": masked_count,
                "future_rejected": future_rej,
                "expired_rejected": expired_rej,
                "published_revision": checkpoint.revision,
                "published_trip_active": bool(checkpoint.overtemp_trip_active),
            }

    # ------------------------------------------------------------- internals
    def _repeat_settlement_locked(
        self, sess: _ResumeSession
    ) -> ResumeSettlementReport | None:
        if sess.settlement is None:
            return None
        return replace(sess.settlement, already_settled=True)

    @staticmethod
    def _canonical_samples_locked(sess: _ResumeSession) -> list[TubeSkinSample]:
        samples = list(sess.samples.values())
        samples.sort(key=canonical_sample_key)
        return samples

    def _coverage_report_locked(self, sess: _ResumeSession) -> tuple[
        tuple[ResumeRowCoverage, ...],
        int,
        int,
        float,
        int,
        int,
        tuple[dict[str, Any], ...],
    ]:
        # Coverage is evaluated at tube-position granularity (bank, row, tube, scan).
        admitted: set[PositionKey] = {
            (key[0], key[1], key[2], key[3]) for key in sess.samples.keys()
        }
        coverage_rows: list[ResumeRowCoverage] = []
        covered_positions: set[PositionKey] = set()
        expected_positions: set[PositionKey] = set(sess.expected_positions)

        for rex in sess.row_expectations:
            row_expected = tuple(rex.position_keys())
            expected_positions.update(row_expected)
            covered_tubes: list[int] = []
            missing_tubes: list[int] = []
            for tube_no in rex.tube_nos:
                key = (rex.bank_id, rex.row_code, int(tube_no), int(rex.scan_seq))
                if key in admitted:
                    covered_tubes.append(int(tube_no))
                    covered_positions.add(key)
                else:
                    missing_tubes.append(int(tube_no))
            coverage_rows.append(
                ResumeRowCoverage(
                    bank_id=rex.bank_id,
                    row_code=rex.row_code,
                    scan_seq=rex.scan_seq,
                    expected_tube_nos=tuple(rex.tube_nos),
                    covered_tube_nos=tuple(covered_tubes),
                    missing_tube_nos=tuple(missing_tubes),
                    complete=not missing_tubes,
                )
            )

        # Extra manifest positions not described by a RowExpectation grid.
        described = {
            (row.bank_id, row.row_code, row.scan_seq, tube)
            for row in coverage_rows
            for tube in row.expected_tube_nos
        }
        extra_groups: dict[tuple[str, str, int], list[int]] = {}
        for key in sess.expected_positions:
            bank, row, tube_no, scan_seq = key
            if (bank, row, scan_seq, tube_no) in described:
                continue
            extra_groups.setdefault((bank, row, scan_seq), []).append(tube_no)
        for (bank, row, scan_seq), tubes in sorted(extra_groups.items()):
            tubes_sorted = tuple(sorted(tubes))
            covered = tuple(t for t in tubes_sorted if (bank, row, t, scan_seq) in admitted)
            missing = tuple(t for t in tubes_sorted if (bank, row, t, scan_seq) not in admitted)
            coverage_rows.append(
                ResumeRowCoverage(
                    bank_id=bank,
                    row_code=row,
                    scan_seq=scan_seq,
                    expected_tube_nos=tubes_sorted,
                    covered_tube_nos=covered,
                    missing_tube_nos=missing,
                    complete=not missing,
                )
            )
            for tube in covered:
                covered_positions.add((bank, row, tube, scan_seq))

        expected_count = len(expected_positions)
        covered_count = len(expected_positions & admitted)
        ratio = (covered_count / expected_count) if expected_count > 0 else 0.0
        complete_rows = sum(1 for row in coverage_rows if row.complete)
        missing_rows = tuple(
            {
                "bank_id": row.bank_id,
                "row_code": row.row_code,
                "scan_seq": row.scan_seq,
                "missing_tube_nos": list(row.missing_tube_nos),
            }
            for row in coverage_rows
            if not row.complete
        )
        return (
            tuple(coverage_rows),
            expected_count,
            covered_count,
            ratio,
            len(coverage_rows),
            complete_rows,
            missing_rows,
        )

    # Backwards-compatible thin wrapper used internally/by preview.
    def _coverage_locked(self, sess: _ResumeSession) -> "CoverageView":  # type: ignore[no-redef]
        rows, exp_n, cov_n, ratio, row_n, complete_rows, missing = self._coverage_report_locked(sess)
        return CoverageView(rows, exp_n, cov_n, ratio, row_n, complete_rows, missing)

    def _snapshot_locked(self, sess: _ResumeSession) -> ResumeSessionSnapshot:
        (
            rows,
            expected_count,
            covered_count,
            ratio,
            row_count,
            complete_rows,
            missing_rows,
        ) = self._coverage_report_locked(sess)
        real_count = sum(1 for sample in sess.samples.values() if not sample.slot_padded)
        padded_count = len(sess.samples) - real_count
        settlement_dict = sess.settlement.to_dict() if sess.settlement is not None else None
        return ResumeSessionSnapshot(
            resume_id=sess.resume_id,
            status=sess.status,
            window_start_ms=sess.window.window_start_ms,
            window_end_ms=sess.window.window_end_ms,
            late_grace_ms=sess.window.late_grace_ms,
            batch_size=sess.batch_size,
            settlement_policy=sess.policy.to_dict(),
            expected_row_count=row_count,
            complete_row_count=complete_rows,
            expected_position_count=expected_count,
            covered_position_count=covered_count,
            coverage_ratio=ratio,
            rows=rows,
            missing_rows=missing_rows,
            unique_sample_count=len(sess.samples),
            real_sample_count=real_count,
            padded_sample_count=padded_count,
            packet_count=len(sess.packets),
            packet_replay_count=sess.packet_replay_count,
            duplicate_sample_count=sess.duplicate_sample_count,
            future_rejected=sess.future_rejected,
            expired_rejected=sess.expired_rejected,
            malformed_rejected=sess.malformed_rejected,
            rounds_seen=tuple(sorted(sess.rounds_seen)),
            settled=sess.settlement is not None,
            forced=sess.forced,
            settlement=settlement_dict,
            created_ms=sess.created_ms,
            updated_ms=sess.updated_ms,
        )

    def _settle_locked(
        self,
        sess: _ResumeSession,
        *,
        force: bool,
        strict: bool,
        expected_revision: int | None = None,
    ) -> ResumeSettlementReport | None:
        if sess.settlement is not None:
            return self._repeat_settlement_locked(sess)

        (
            _rows,
            expected_count,
            covered_count,
            ratio,
            row_count,
            complete_rows,
            missing_rows,
        ) = self._coverage_report_locked(sess)

        complete = expected_count > 0 and covered_count == expected_count
        if not complete and not force:
            if strict:
                raise ResumeNotCompleteError(sess.resume_id, missing_rows, ratio)
            sess.status = RESUME_SESSION_PENDING
            return None
        if not complete and force and not sess.policy.allow_force_settle:
            raise ResumeNotCompleteError(
                sess.resume_id, missing_rows, ratio
            ) from None

        policy, checkpoint, _frozen = self.wal.get_active_state()
        revision = (
            expected_revision
            if expected_revision is not None
            else (sess.expected_revision if sess.expected_revision is not None else checkpoint.revision)
        )
        policy_version = sess.policy_version or policy.policy_version
        merged = self._canonical_samples_locked(sess)

        commit = self.probe.submit_and_commit_batch(
            batch_id=sess.resume_id,
            expected_revision=int(revision),
            policy_version=policy_version,
            window=sess.window,
            raw_samples=merged,
            batch_size=sess.batch_size,
        )

        forced_publish = bool(force or ratio < 1.0)
        report = ResumeSettlementReport(
            resume_id=sess.resume_id,
            batch_id=commit.batch_id,
            status="SETTLED" if not commit.deduplicated else "DEDUPED",
            revision=commit.revision,
            policy_version=commit.policy_version,
            already_settled=False,
            deduplicated=commit.deduplicated,
            forced=forced_publish,
            coverage_ratio=ratio,
            complete_row_count=complete_rows,
            expected_row_count=row_count,
            sample_count=len(merged),
            duplicate_sample_count=sess.duplicate_sample_count,
            overtemp_trip_active=commit.overtemp_trip_active,
            parity_delta=commit.parity_delta,
            active_count=commit.active_count,
            masked_count=commit.masked_count,
            quarantined_count=commit.quarantined_count,
            long_tail_count=commit.long_tail_count,
            future_rejected=sess.future_rejected,
            expired_rejected=sess.expired_rejected,
            weights=tuple(commit.weights),
            bias=commit.bias,
            step=commit.step,
            canonical_digest=getattr(commit, "canonical_digest", ""),
        )
        sess.settlement = report
        sess.forced = forced_publish
        sess.status = RESUME_SESSION_FORCED if forced_publish else RESUME_SESSION_SETTLED
        sess.updated_ms = self._clock_ms()
        return report

    # ------------------------------------------------------------- verification
    def run_resume_replay(self) -> ResumeReplayReport:
        """Run the adversarial resume invariant suite against isolated in-memory WALs."""
        return run_resume_replay()

    def run_resume_bench(self, items: int = 1000) -> ResumeScaleReport:
        """Run the O(N) thousand-tube resume time/memory scale probe."""
        return run_resume_scale_bench(items=items)


@dataclass(frozen=True)
class CoverageView:
    """Small internal coverage bundle returned by ``_coverage_locked``."""

    rows: tuple[ResumeRowCoverage, ...]
    expected_position_count: int
    covered_position_count: int
    coverage_ratio: float
    expected_row_count: int
    complete_row_count: int
    missing_rows: tuple[dict[str, Any], ...]

    @property
    def complete(self) -> bool:
        return (
            self.expected_position_count > 0
            and self.covered_position_count == self.expected_position_count
        )


# ---------------------------------------------------------------------------
# Standalone adversarial replay and scale benchmark
# ---------------------------------------------------------------------------


def run_resume_replay() -> ResumeReplayReport:
    """Verify every resume invariant from the task brief in deterministic scenarios."""
    scenarios: dict[str, bool] = {}
    details: dict[str, Any] = {}

    def check(name: str, fn: Callable[[], dict[str, Any]]) -> None:
        try:
            details[name] = fn()
            scenarios[name] = True
        except Exception as exc:  # noqa: BLE001 - replay must report all failures
            scenarios[name] = False
            details[name] = {"error": f"{type(exc).__name__}: {exc}"}

    # 1-3. Headline scenario: suspend partial rows, dedup retries, settle once equal oracle.
    def headline() -> dict[str, Any]:
        wal = ReformerSnapWalService(":memory:")
        oracle_wal = ReformerSnapWalService(":memory:")
        try:
            coord = FurnaceResumeCoordinator(wal)
            oracle_probe = FurnaceBenchProbeService(oracle_wal)
            scenario = build_standard_resume_scenario()

            coord.start_session(
                scenario.resume_id,
                window=scenario.window,
                expected_rows=scenario.manifest_rows,
                batch_size=8,
            )
            for packet in scenario.phases[0].packets:
                coord.submit_packet(scenario.resume_id, packet)

            partial = coord.get_session_snapshot(scenario.resume_id)
            if partial.status != RESUME_SESSION_PENDING:
                raise AssertionError(f"partial session status={partial.status}")
            if partial.complete:
                raise AssertionError("partial furnace incorrectly reported complete")
            if not partial.missing_rows:
                raise AssertionError("held row not reported missing")
            _, ckpt_before, _ = wal.get_active_state()
            if ckpt_before.revision != 1:
                raise AssertionError("partial ingestion bumped ledger revision")
            strict_blocked = False
            try:
                coord.settle_session(scenario.resume_id)
            except ResumeNotCompleteError:
                strict_blocked = True
            if not strict_blocked:
                raise AssertionError("strict settle on incomplete session was allowed")

            for phase in scenario.phases[1:3]:
                for packet in phase.packets:
                    coord.submit_packet(scenario.resume_id, packet)

            settled = coord.get_session_snapshot(scenario.resume_id)
            if settled.status != RESUME_SESSION_SETTLED or not settled.settled:
                raise AssertionError(f"session not settled after complete waves: {settled.status}")
            if settled.unique_sample_count != len(scenario.canonical_samples):
                raise AssertionError(
                    f"unique samples {settled.unique_sample_count} != canonical "
                    f"{len(scenario.canonical_samples)}"
                )
            if settled.duplicate_sample_count != scenario.rewrapped_duplicate_count:
                raise AssertionError(
                    f"duplicate samples {settled.duplicate_sample_count} != "
                    f"{scenario.rewrapped_duplicate_count}"
                )
            if settled.future_rejected != 1 or settled.expired_rejected != 1:
                raise AssertionError(
                    f"window rejection counts wrong: future={settled.future_rejected} "
                    f"expired={settled.expired_rejected}"
                )
            if settled.malformed_rejected != 1:
                raise AssertionError(f"malformed count={settled.malformed_rejected}")
            if settled.packet_replay_count < 1:
                raise AssertionError(f"pre-settlement packet replay count={settled.packet_replay_count}")

            _, ckpt_after, _ = wal.get_active_state()
            if ckpt_after.revision != 2:
                raise AssertionError(f"settle revision={ckpt_after.revision}, expected 2")

            reconcile_events = [
                e
                for e in wal.list_audit_events(limit=500)
                if e.batch_id == scenario.resume_id and e.event_type == "RECONCILE_OK"
            ]
            if len(reconcile_events) != 1:
                raise AssertionError(f"reconcile events for session={len(reconcile_events)}")

            # Post-settlement same-id replays stay idempotent and change nothing.
            for packet in scenario.phases[3].packets:
                report = coord.submit_packet(scenario.resume_id, packet)
                if not report.packet_replayed:
                    raise AssertionError("post-settle identical retry was not recognized")
            final_snap = coord.get_session_snapshot(scenario.resume_id)
            if final_snap.packet_replay_count != 3:
                raise AssertionError(
                    f"total packet replay count={final_snap.packet_replay_count}, expected 3"
                )
            repeat = coord.settle_session(scenario.resume_id)
            if not repeat.already_settled:
                raise AssertionError("repeat settle not flagged already_settled")
            _, ckpt_repeat, _ = wal.get_active_state()
            if ckpt_repeat.revision != 2:
                raise AssertionError("repeat settle bumped revision")

            # Canonical oracle: one direct batch commit of the complete disturbance-free set.
            policy, _oracle_ckpt, _ = oracle_wal.get_active_state()
            oracle = oracle_probe.submit_and_commit_batch(
                "canonical-oracle",
                1,
                policy.policy_version,
                scenario.window,
                list(scenario.canonical_samples),
                batch_size=8,
            )
            rep = settled.settlement
            assert rep is not None
            w_delta = max(
                abs(float(rep["weights"][d]) - float(oracle.weights[d])) for d in range(5)
            )
            b_delta = abs(float(rep["bias"]) - float(oracle.bias))
            if w_delta > 1e-12 or b_delta > 1e-12:
                raise AssertionError(
                    f"resume result diverges from canonical: w_delta={w_delta}, b_delta={b_delta}"
                )
            if int(rep["step"]) != int(oracle.step):
                raise AssertionError("resume step differs from canonical step")
            if bool(rep["overtemp_trip_active"]) != bool(oracle.overtemp_trip_active):
                raise AssertionError("resume trip differs from canonical trip")

            return {
                "unique_samples": settled.unique_sample_count,
                "duplicate_samples_absorbed": settled.duplicate_sample_count,
                "packet_replays": final_snap.packet_replay_count,
                "weight_delta_vs_canonical": w_delta,
                "bias_delta_vs_canonical": b_delta,
                "revision": ckpt_after.revision,
                "trip_active": rep["overtemp_trip_active"],
                "oracle_trip_active": oracle.overtemp_trip_active,
            }
        finally:
            oracle_wal.close()
            wal.close()

    check("partial_rows_suspended_without_commit", headline)

    # 4. Trip must be refreshed from the complete furnace, not the half-furnace hint.
    def trip_refresh() -> dict[str, Any]:
        wal = ReformerSnapWalService(":memory:")
        oracle_wal = ReformerSnapWalService(":memory:")
        try:
            from reformer_tube_acc.furnace_bench_probe import generate_synthetic_samples

            base_ts = 1_730_000_000_000
            window = WindowSpec(base_ts, base_ts + 60_000, 5000)
            base12 = generate_synthetic_samples(12, base_ts_ms=base_ts)
            hot = TubeSkinSample(
                "BANK-N1", "ROW-A", 1, 1, base_ts + 5,
                998.0, 3.1, 995.0, 3.1, 82.0, 0.25,
            )
            full = tuple([hot] + list(base12[1:]))
            positions = [(s.bank_id, s.row_code, s.tube_no, s.scan_seq) for s in full]

            coord = FurnaceResumeCoordinator(wal)
            coord.start_session(
                "resume-trip-refresh",
                window=window,
                expected_positions=positions,
                batch_size=4,
            )
            coord.submit_packet(
                "resume-trip-refresh",
                ResumePacket("good-half", samples=tuple(base12[1:]), round_seq=1),
            )
            partial_snap = coord.get_session_snapshot("resume-trip-refresh")
            if partial_snap.complete:
                raise AssertionError("hot row should still be missing")
            preview = coord.preview_furnace_state("resume-trip-refresh")
            if preview["overtemp_trip_active"]:
                raise AssertionError("half-furnace provisional trip already active")
            _, ckpt_partial, _ = wal.get_active_state()
            if ckpt_partial.overtemp_trip_active or ckpt_partial.revision != 1:
                raise AssertionError("half-furnace trip/revision was published")

            ingest = coord.submit_packet(
                "resume-trip-refresh",
                ResumePacket("hot-row-fill", samples=(hot,), round_seq=2),
            )
            if ingest.settlement is None:
                raise AssertionError("complete hot row did not trigger settlement")
            if not ingest.settlement.overtemp_trip_active:
                raise AssertionError("full-furnace settlement did not refresh trip")
            _, ckpt_full, _ = wal.get_active_state()
            if not ckpt_full.overtemp_trip_active or ckpt_full.revision != 2:
                raise AssertionError("published checkpoint trip not refreshed")

            oracle_probe = FurnaceBenchProbeService(oracle_wal)
            policy, _oracle_ckpt, _frozen = oracle_wal.get_active_state()
            oracle = oracle_probe.submit_and_commit_batch(
                "trip-oracle", 1, policy.policy_version, window, list(full), batch_size=4
            )
            if not oracle.overtemp_trip_active:
                raise AssertionError("canonical oracle did not trip")
            w_delta = max(
                abs(float(ingest.settlement.weights[d]) - float(oracle.weights[d])) for d in range(5)
            )
            if w_delta > 1e-9:
                raise AssertionError(f"trip scenario weight delta={w_delta}")
            return {
                "partial_provisional_trip": preview["overtemp_trip_active"],
                "settled_trip": ingest.settlement.overtemp_trip_active,
                "oracle_trip": oracle.overtemp_trip_active,
                "weight_delta": w_delta,
            }
        finally:
            oracle_wal.close()
            wal.close()

    check("final_trip_refreshed_from_full_furnace", trip_refresh)

    # 5. Shift-handover deadline force-publish is an explicit, flagged, one-time decision.
    def deadline_force() -> dict[str, Any]:
        wal = ReformerSnapWalService(":memory:")
        try:
            grid = build_furnace_grid(
                banks=("BANK-D1",), rows=("ROW-A", "ROW-B"),
                tubes_per_row=8, seed=5,
            )
            window = WindowSpec(1_730_000_000_000, 1_730_000_060_000, 5000)
            manifest = manifest_from_grid(grid)
            coord = FurnaceResumeCoordinator(wal)
            coord.start_session(
                "resume-deadline",
                window=window,
                expected_rows=manifest,
                settlement_policy=ResumeSettlementPolicy(auto_settle=False),
                batch_size=4,
            )
            good = tuple(s for s in grid if s.row_code == "ROW-A")
            coord.submit_packet("resume-deadline", ResumePacket("row-a", samples=good))
            snap = coord.get_session_snapshot("resume-deadline")
            if snap.coverage_ratio != 0.5 or snap.settled:
                raise AssertionError("expected 50% coverage and no settlement")
            blocked = False
            try:
                coord.settle_session("resume-deadline")
            except ResumeNotCompleteError:
                blocked = True
            if not blocked:
                raise AssertionError("default settle must wait for completeness")
            forced = coord.settle_session("resume-deadline", force=True)
            if not forced.forced or forced.coverage_ratio != 0.5:
                raise AssertionError("force settlement not flagged/covered")
            if forced.revision != 2:
                raise AssertionError(f"forced revision={forced.revision}")
            again = coord.settle_session("resume-deadline", force=True)
            if not again.already_settled or again.revision != 2:
                raise AssertionError("forced session not settled exactly once")
            snap2 = coord.get_session_snapshot("resume-deadline")
            if snap2.status != RESUME_SESSION_FORCED:
                raise AssertionError(f"status={snap2.status}")
            return {"forced_coverage": forced.coverage_ratio, "revision": forced.revision}
        finally:
            wal.close()

    check("deadline_force_publish_once", deadline_force)

    # 6. Packet-id collision with different payload is a conflict, not a silent merge.
    def packet_conflict() -> dict[str, Any]:
        wal = ReformerSnapWalService(":memory:")
        try:
            grid = build_furnace_grid(banks=("BANK-C1",), rows=("ROW-A",), tubes_per_row=4, seed=9)
            window = WindowSpec(1_730_000_000_000, 1_730_000_060_000, 5000)
            coord = FurnaceResumeCoordinator(wal)
            coord.start_session("resume-conflict", window=window, expected_positions=[], auto_settle=False)
            coord.submit_packet("resume-conflict", ResumePacket("p1", samples=grid[:2]))
            conflict = False
            try:
                coord.submit_packet("resume-conflict", ResumePacket("p1", samples=grid[2:]))
            except ResumePacketConflictError:
                conflict = True
            if not conflict:
                raise AssertionError("payload collision not rejected")
            snap = coord.get_session_snapshot("resume-conflict")
            if snap.unique_sample_count != 2:
                raise AssertionError("conflicting packet mutated the session")
            return {"unique_samples": snap.unique_sample_count}
        finally:
            wal.close()

    check("packet_payload_conflict_rejected", packet_conflict)

    # 7. Thousand-tube resume stays linear and within the time/memory budget.
    def scale() -> dict[str, Any]:
        report = run_resume_scale_bench(items=1000)
        if not report.linear_ok:
            raise AssertionError(
                f"scale not linear: lat={report.latency_scale_ratio}, "
                f"mem={report.memory_scale_ratio}, target_mem_kb={report.target_scale.peak_mem_kb}"
            )
        return report.to_dict()

    check("thousand_tube_resume_time_memory_budget", scale)

    passed = sum(1 for ok in scenarios.values() if ok)
    return ResumeReplayReport(
        total_scenarios=len(scenarios),
        passed_scenarios=passed,
        all_passed=(passed == len(scenarios)),
        scenarios=scenarios,
        details=details,
    )


def _measure_resume_scale(n: int) -> ResumeScalePoint:
    window, manifest, packets, retry_dups = build_scale_workload(n)
    actual_n = sum(len(row.tube_nos) for row in manifest)
    wal = ReformerSnapWalService(":memory:")
    try:
        coord = FurnaceResumeCoordinator(wal)
        coord.start_session(
            "resume-scale",
            window=window,
            expected_rows=manifest,
            settlement_policy=ResumeSettlementPolicy(auto_settle=False),
            batch_size=16,
        )
        tracemalloc.start()
        t0 = time.perf_counter()
        packet_times: list[float] = []
        for packet in packets:
            c0 = time.perf_counter()
            coord.submit_packet("resume-scale", packet)
            packet_times.append((time.perf_counter() - c0) * 1000.0)
        coord.settle_session("resume-scale")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        snap = coord.get_session_snapshot("resume-scale")
        if not snap.settled:
            raise AssertionError("scale session did not settle")
        if snap.unique_sample_count != actual_n:
            raise AssertionError(
                f"scale unique={snap.unique_sample_count} expected={actual_n} (requested {n})"
            )
        sorted_lat = sorted(packet_times) or [0.0]
        p95_idx = min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1)
        return ResumeScalePoint(
            items=actual_n,
            packets=len(packets),
            retries=1,
            elapsed_ms=round(elapsed_ms, 3),
            throughput_items_s=round(actual_n / max(elapsed_ms / 1000.0, 1e-6), 1),
            p95_packet_ms=round(sorted_lat[p95_idx], 3),
            peak_mem_kb=round(peak_bytes / 1024.0, 2),
        )
    finally:
        wal.close()


def run_resume_scale_bench(items: int = 1000) -> ResumeScaleReport:
    """Measure small/target resume workloads and enforce linear time and memory ratios."""
    items = max(60, int(items))
    small_n = max(60, items // 4)
    small_point = _measure_resume_scale(small_n)
    target_point = _measure_resume_scale(items)
    lat_ratio = target_point.elapsed_ms / max(small_point.elapsed_ms, 1e-3)
    mem_ratio = target_point.peak_mem_kb / max(small_point.peak_mem_kb, 1e-3)
    linear_ok = (
        lat_ratio <= 6.0
        and mem_ratio <= 6.0
        and target_point.peak_mem_kb <= RESUME_MEMORY_CAP_KB
        and target_point.elapsed_ms <= RESUME_TARGET_ELAPSED_CAP_MS
    )
    return ResumeScaleReport(
        small_scale=small_point,
        target_scale=target_point,
        latency_scale_ratio=lat_ratio,
        memory_scale_ratio=mem_ratio,
        linear_ok=linear_ok,
        memory_cap_kb=float(RESUME_MEMORY_CAP_KB),
    )


# ---------------------------------------------------------------------------
# Module-level naming aliases so callers can import the coordinator directly from
# ``furnace_resume.service`` under the domain names used by the task vocabulary.
# ---------------------------------------------------------------------------
ResumeCoordinator = FurnaceResumeCoordinator
FurnaceResumeService = FurnaceResumeCoordinator
ResumeService = FurnaceResumeCoordinator
RoundResumeCoordinator = FurnaceResumeCoordinator
TubeRoundResumeService = FurnaceResumeCoordinator
FurnaceResumeSyncService = FurnaceResumeCoordinator
ResumeSessionManager = FurnaceResumeCoordinator
RoundResumeService = FurnaceResumeCoordinator
