"""Public facade for pairwise deterministic tube bank gradient reduction."""

from reformer_tube_acc.tube_pair_reduce.contracts import (
    ReducedGradientSum,
    ShardPartialSum,
    TubeGradContribution,
)
from reformer_tube_acc.tube_pair_reduce.service import TubePairReduceService

__all__ = [
    "ReducedGradientSum",
    "ShardPartialSum",
    "TubeGradContribution",
    "TubePairReduceService",
]
