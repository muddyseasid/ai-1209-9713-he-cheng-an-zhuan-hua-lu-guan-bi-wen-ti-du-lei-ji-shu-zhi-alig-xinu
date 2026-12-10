"""Public facade for round-wise tube-row resume transmission and once-only settlement.

The resume subsystem reuses the primary reformer batch entry: incomplete tube rows are
suspended in a :class:`FurnaceResumeCoordinator` session, canonical sample-position
dedup makes out-of-order packets / retries / empty slots / out-of-window supplements
result-invariant, and the complete furnace is settled exactly once through
``FurnaceBenchProbeService.submit_and_commit_batch``.
"""

from reformer_tube_acc.furnace_resume.contracts import (
    RESUME_SESSION_FORCED,
    RESUME_SESSION_PENDING,
    RESUME_SESSION_READY,
    RESUME_SESSION_SETTLED,
    SETTLEMENT_STATUS_COMMITTED,
    SETTLEMENT_STATUS_DEDUPED,
    ResumeError,
    ResumeIngestReport,
    ResumeNotCompleteError,
    ResumePacket,
    ResumePacketConflictError,
    ResumeReplayReport,
    ResumeRowCoverage,
    ResumeScalePoint,
    ResumeScaleReport,
    ResumeSettlementPolicy,
    ResumeSettlementReport,
    ResumeSessionClosedError,
    ResumeSessionNotFoundError,
    ResumeSessionSnapshot,
    RowExpectation,
    SampleKey,
    normalize_sample_items,
    sample_identity,
    row_key_of,
)
from reformer_tube_acc.furnace_resume.scenario import (
    ResumeDeliveryPhase,
    ResumeScenario,
    build_furnace_grid,
    build_out_of_window_junk,
    build_scale_workload,
    build_standard_resume_scenario,
    manifest_from_grid,
    rewrap_packet,
    split_into_packets,
)
from reformer_tube_acc.furnace_resume.service import (
    RESUME_MEMORY_CAP_KB,
    PositionKey,
    FurnaceResumeCoordinator,
    CoverageView,
    run_resume_replay,
    run_resume_scale_bench,
)

# ---------------------------------------------------------------------------
# Naming aliases: the coordinator is the single implementation entry point and is
# published under the several domain names used across the CLI/HTTP/tests surface.
# ---------------------------------------------------------------------------
FurnaceResumeService = FurnaceResumeCoordinator
ResumeCoordinator = FurnaceResumeCoordinator
ResumeService = FurnaceResumeCoordinator
RoundResumeCoordinator = FurnaceResumeCoordinator
TubeRoundResumeService = FurnaceResumeCoordinator
FurnaceResumeSyncService = FurnaceResumeCoordinator
ResumeSessionManager = FurnaceResumeCoordinator
RoundResumeService = FurnaceResumeCoordinator

ResumeSession = ResumeSessionSnapshot
ResumeSettlement = ResumeSettlementReport
ResumeReplay = ResumeReplayReport

__all__ = [
    # statuses / constants
    "RESUME_SESSION_PENDING",
    "RESUME_SESSION_READY",
    "RESUME_SESSION_SETTLED",
    "RESUME_SESSION_FORCED",
    "SETTLEMENT_STATUS_COMMITTED",
    "SETTLEMENT_STATUS_DEDUPED",
    "RESUME_MEMORY_CAP_KB",
    # errors
    "ResumeError",
    "ResumeSessionNotFoundError",
    "ResumePacketConflictError",
    "ResumeNotCompleteError",
    "ResumeSessionClosedError",
    # contracts
    "RowExpectation",
    "ResumeSettlementPolicy",
    "ResumePacket",
    "ResumeRowCoverage",
    "ResumeSessionSnapshot",
    "ResumeSession",
    "ResumeIngestReport",
    "ResumeSettlementReport",
    "ResumeSettlement",
    "ResumeReplayReport",
    "ResumeReplay",
    "ResumeScalePoint",
    "ResumeScaleReport",
    "SampleKey",
    "PositionKey",
    "CoverageView",
    "normalize_sample_items",
    "sample_identity",
    "row_key_of",
    # scenario builders
    "ResumeDeliveryPhase",
    "ResumeScenario",
    "build_furnace_grid",
    "build_out_of_window_junk",
    "build_scale_workload",
    "build_standard_resume_scenario",
    "manifest_from_grid",
    "rewrap_packet",
    "split_into_packets",
    # service
    "FurnaceResumeCoordinator",
    "FurnaceResumeService",
    "ResumeCoordinator",
    "ResumeService",
    "RoundResumeCoordinator",
    "TubeRoundResumeService",
    "FurnaceResumeSyncService",
    "ResumeSessionManager",
    "RoundResumeService",
    "run_resume_replay",
    "run_resume_scale_bench",
]
