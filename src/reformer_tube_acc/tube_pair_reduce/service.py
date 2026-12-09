"""Pairwise balanced binary-tree reduction for batch-size and shard invariance."""

from __future__ import annotations

import hashlib
import json
from typing import Iterable, Sequence

from reformer_tube_acc.reformer_snap_wal.contracts import BoundaryPolicy
from reformer_tube_acc.tube_pair_reduce.contracts import (
    ReducedGradientSum,
    ShardPartialSum,
    TubeGradContribution,
)


class TubePairReduceService:
    """Deterministic pairwise tree reducer across furnace tube banks and shards."""

    @staticmethod
    def pairwise_tree_sum(values: Sequence[float]) -> float:
        """Sum a sequence of floats via balanced binary pairwise reduction."""
        length = len(values)
        if length == 0:
            return 0.0
        if length == 1:
            return float(values[0])
        if length == 2:
            return float(values[0]) + float(values[1])
        mid = length // 2
        return TubePairReduceService.pairwise_tree_sum(
            values[:mid]
        ) + TubePairReduceService.pairwise_tree_sum(values[mid:])

    @classmethod
    def pairwise_tree_sum_vectors(
        cls,
        vectors: Sequence[tuple[float, float, float, float, float]],
    ) -> tuple[float, float, float, float, float]:
        """Sum 5-D gradient vectors coordinate-wise using pairwise binary tree reduction."""
        if not vectors:
            return (0.0, 0.0, 0.0, 0.0, 0.0)
        dims = [
            cls.pairwise_tree_sum([vec[d] for vec in vectors])
            for d in range(5)
        ]
        return (dims[0], dims[1], dims[2], dims[3], dims[4])

    @classmethod
    def _reduce_canonical_list(
        cls,
        ordered: list[TubeGradContribution],
        policy: BoundaryPolicy,
    ) -> ReducedGradientSum:
        active = [c for c in ordered if c.sample_weight > 0.0 and not c.quarantined]
        quarantined_count = sum(1 for c in ordered if c.quarantined)
        long_tail_count = sum(1 for c in active if c.long_tail_preserved)

        if not active:
            empty_digest = hashlib.sha256(
                f"{policy.policy_version}:{policy.policy_digest}:empty".encode("utf-8")
            ).hexdigest()[:16]
            return ReducedGradientSum(
                policy_version=policy.policy_version,
                policy_digest=policy.policy_digest,
                total_weight_grad=(0.0, 0.0, 0.0, 0.0, 0.0),
                total_bias_grad=0.0,
                total_loss=0.0,
                active_weight_sum=0.0,
                active_count=0,
                quarantined_count=quarantined_count,
                long_tail_count=0,
                canonical_digest=empty_digest,
            )

        grad_vecs = [c.weight_grad for c in active]
        total_w = cls.pairwise_tree_sum_vectors(grad_vecs)
        total_b = cls.pairwise_tree_sum([c.bias_grad for c in active])
        total_loss = cls.pairwise_tree_sum([c.loss_value for c in active])
        weight_sum = cls.pairwise_tree_sum([c.sample_weight for c in active])

        digest_payload = json.dumps(
            {
                "pv": policy.policy_version,
                "pd": policy.policy_digest,
                "w": [round(x, 12) for x in total_w],
                "b": round(total_b, 12),
                "n": len(active),
            },
            sort_keys=True,
        ).encode("utf-8")
        canonical_digest = hashlib.sha256(digest_payload).hexdigest()[:16]

        return ReducedGradientSum(
            policy_version=policy.policy_version,
            policy_digest=policy.policy_digest,
            total_weight_grad=total_w,
            total_bias_grad=total_b,
            total_loss=total_loss,
            active_weight_sum=weight_sum,
            active_count=len(active),
            quarantined_count=quarantined_count,
            long_tail_count=long_tail_count,
            canonical_digest=canonical_digest,
        )

    def reduce_shard_contributions(
        self,
        shard_id: str,
        contributions: Iterable[TubeGradContribution],
        policy: BoundaryPolicy,
    ) -> ShardPartialSum:
        """Canonically order shard contributions and compute a partial pairwise tree sum."""
        ordered = sorted(contributions, key=lambda c: c.sample_key)
        reduced = self._reduce_canonical_list(ordered, policy)
        return ShardPartialSum(
            shard_id=shard_id,
            policy_version=policy.policy_version,
            policy_digest=policy.policy_digest,
            contributions=tuple(ordered),
            partial_weight_grad=reduced.total_weight_grad,
            partial_bias_grad=reduced.total_bias_grad,
            partial_loss_sum=reduced.total_loss,
            active_weight_sum=reduced.active_weight_sum,
            active_count=reduced.active_count,
        )

    def merge_shards(
        self,
        partials: Iterable[ShardPartialSum],
        policy: BoundaryPolicy,
    ) -> ReducedGradientSum:
        """Merge shard partials under global canonical ordering and pairwise tree sum."""
        merged_items: list[TubeGradContribution] = []
        for partial in partials:
            if (
                partial.policy_version != policy.policy_version
                or partial.policy_digest != policy.policy_digest
            ):
                raise ValueError(
                    f"shard policy mismatch: {partial.policy_version} != {policy.policy_version}"
                )
            merged_items.extend(partial.contributions)

        merged_items.sort(key=lambda c: c.sample_key)
        return self._reduce_canonical_list(merged_items, policy)
