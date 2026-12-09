"""Pairwise deterministic tree reduction contracts across tube banks and shards."""

from __future__ import annotations

from dataclasses import dataclass

from reformer_tube_acc.pyro_sentinel_mask.contracts import MaskedTubeRecord


@dataclass(frozen=True)
class TubeGradContribution:
    """Per-tube unnormalized gradient vector before global tree reduction."""

    sample_key: tuple[str, str, int, int, int]
    bank_id: str
    row_code: str
    tube_no: int
    weight_grad: tuple[float, float, float, float, float]
    bias_grad: float
    loss_value: float
    sample_weight: float
    skin_temp_c: float
    residual_z: float
    long_tail_preserved: bool = False
    quarantined: bool = False

    @classmethod
    def from_masked_zero(cls, rec: MaskedTubeRecord, reason_quarantined: bool = False) -> "TubeGradContribution":
        s = rec.sample
        return cls(
            sample_key=(s.bank_id, s.row_code, s.tube_no, s.scan_seq, s.ts_ms),
            bank_id=s.bank_id,
            row_code=s.row_code,
            tube_no=s.tube_no,
            weight_grad=(0.0, 0.0, 0.0, 0.0, 0.0),
            bias_grad=0.0,
            loss_value=0.0,
            sample_weight=0.0,
            skin_temp_c=float(s.skin_temp_c),
            residual_z=0.0,
            long_tail_preserved=False,
            quarantined=reason_quarantined,
        )


@dataclass(frozen=True)
class ShardPartialSum:
    """Partial contribution bucket for a single furnace bank shard or micro-batch."""

    shard_id: str
    policy_version: str
    policy_digest: str
    contributions: tuple[TubeGradContribution, ...]
    partial_weight_grad: tuple[float, float, float, float, float]
    partial_bias_grad: float
    partial_loss_sum: float
    active_weight_sum: float
    active_count: int


@dataclass(frozen=True)
class ReducedGradientSum:
    """Deterministic globally reduced gradient sum invariant to batching and sharding."""

    policy_version: str
    policy_digest: str
    total_weight_grad: tuple[float, float, float, float, float]
    total_bias_grad: float
    total_loss: float
    active_weight_sum: float
    active_count: int
    quarantined_count: int
    long_tail_count: int
    canonical_digest: str
