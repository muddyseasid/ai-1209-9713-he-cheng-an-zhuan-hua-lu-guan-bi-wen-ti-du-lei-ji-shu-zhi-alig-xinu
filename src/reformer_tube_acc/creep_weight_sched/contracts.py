"""Clipped piecewise L1/Huber gradient accumulation and versioned LR decay contracts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CreepGradBatchPlan:
    """Intermediate per-batch gradient evaluation metadata before clipping."""

    policy_version: str
    policy_digest: str
    active_count: int
    quarantined_tubes: tuple[str, ...]
    long_tail_tubes: tuple[str, ...]
    max_valid_skin_temp_c: float
    mean_residual_z: float


@dataclass(frozen=True)
class CreepWeightUpdate:
    """Version-bound weight, bias, and gradient accumulation update result."""

    policy_version: str
    policy_digest: str
    base_revision: int
    learning_rate: float
    raw_grad_norm: float
    clipped_grad_norm: float
    clipped: bool
    accum_reset_on_version_change: bool
    next_weights: tuple[float, float, float, float, float]
    next_bias: float
    next_grad_accum: tuple[float, float, float, float, float]
    next_step: int
    mean_loss: float
    active_count: int
    active_weight_sum: float
    quarantined_tubes: tuple[str, ...]
    long_tail_tubes: tuple[str, ...]
    max_valid_skin_temp_c: float
    canonical_digest: str
