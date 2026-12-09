"""Public facade for reformer pipeline execution, parity probe, and bench."""

from reformer_tube_acc.furnace_bench_probe.contracts import (
    BenchScalePoint,
    FaultReplayReport,
    FiveWayParityReport,
    LinearBenchReport,
    PipelineCommitResponse,
)
from reformer_tube_acc.furnace_bench_probe.service import (
    FurnaceBenchProbeService,
    generate_synthetic_samples,
)

__all__ = [
    "BenchScalePoint",
    "FaultReplayReport",
    "FiveWayParityReport",
    "FurnaceBenchProbeService",
    "LinearBenchReport",
    "PipelineCommitResponse",
    "generate_synthetic_samples",
]
