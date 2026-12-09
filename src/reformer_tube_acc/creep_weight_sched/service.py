"""Creep-life degradation gradient accumulation, norm clipping, and LR decay."""

from __future__ import annotations

import math

from reformer_tube_acc.creep_weight_sched.contracts import (
    CreepGradBatchPlan,
    CreepWeightUpdate,
)
from reformer_tube_acc.pyro_sentinel_mask.contracts import MaskedBatchOutput
from reformer_tube_acc.reformer_snap_wal.contracts import BoundaryPolicy, CheckpointSnapshot
from reformer_tube_acc.tube_pair_reduce.contracts import (
    ReducedGradientSum,
    TubeGradContribution,
)


class CreepWeightSchedService:
    """Computes clipped piecewise L1 gradients and versioned LR decay updates."""

    @staticmethod
    def effective_learning_rate(policy: BoundaryPolicy, step: int) -> float:
        """Compute monotonically decaying learning rate from policy and step."""
        safe_step = max(0, int(step))
        return float(policy.lr_base) / (1.0 + float(policy.lr_decay) * safe_step)

    @staticmethod
    def piecewise_smooth_grad(residual: float, delta: float) -> tuple[float, float]:
        """Return (loss, derivative_wrt_pred) for piecewise quadratic-linear loss."""
        abs_r = abs(residual)
        safe_delta = max(1e-6, float(delta))
        if abs_r <= safe_delta:
            return 0.5 * residual * residual, residual
        sign = 1.0 if residual > 0.0 else -1.0
        return safe_delta * (abs_r - 0.5 * safe_delta), safe_delta * sign

    def build_contributions(
        self,
        masked: MaskedBatchOutput,
        checkpoint: CheckpointSnapshot,
        policy: BoundaryPolicy,
    ) -> tuple[list[TubeGradContribution], CreepGradBatchPlan]:
        """Evaluate per-tube piecewise gradients with hotspot quarantine and tail weighting."""
        if (
            masked.policy_version != policy.policy_version
            or masked.policy_digest != policy.policy_digest
        ):
            raise ValueError(
                f"masked batch policy mismatch: {masked.policy_version} != {policy.policy_version}"
            )

        contributions: list[TubeGradContribution] = []
        quarantined_tubes: list[str] = []
        long_tail_tubes: list[str] = []
        max_skin_temp = 0.0
        z_sum = 0.0
        active_eval_count = 0

        w = checkpoint.weights
        b = checkpoint.bias
        temp_mean = masked.stats.means[0]
        temp_std = max(masked.stats.stds[0], policy.min_scale_floor)

        for rec in masked.records:
            s = rec.sample
            tube_label = f"{s.bank_id}:{s.row_code}:{s.tube_no}:{s.scan_seq}"
            if not rec.valid or rec.mask_weight <= 0.0:
                contributions.append(TubeGradContribution.from_masked_zero(rec, False))
                continue

            x = rec.scaled_features
            pred = (
                w[0] * x[0]
                + w[1] * x[1]
                + w[2] * x[2]
                + w[3] * x[3]
                + w[4] * x[4]
                + b
            )
            residual = pred - float(s.creep_damage_rate)
            temp_z = abs(float(s.skin_temp_c) - temp_mean) / temp_std
            res_z = abs(residual) / max(policy.huber_delta, 0.1)
            combined_z = max(temp_z, res_z)

            if combined_z > policy.trip_z:
                quarantined_tubes.append(tube_label)
                contributions.append(TubeGradContribution.from_masked_zero(rec, True))
                continue

            max_skin_temp = max(max_skin_temp, float(s.skin_temp_c))
            z_sum += combined_z
            active_eval_count += 1

            long_tail = combined_z >= policy.long_tail_z
            if long_tail:
                long_tail_tubes.append(tube_label)
                sample_weight = max(0.25, policy.long_tail_z / combined_z)
            else:
                sample_weight = 1.0

            loss_val, d_loss = self.piecewise_smooth_grad(residual, policy.huber_delta)
            weighted_d = sample_weight * d_loss
            w_grad = (
                weighted_d * x[0],
                weighted_d * x[1],
                weighted_d * x[2],
                weighted_d * x[3],
                weighted_d * x[4],
            )
            contributions.append(
                TubeGradContribution(
                    sample_key=(s.bank_id, s.row_code, s.tube_no, s.scan_seq, s.ts_ms),
                    bank_id=s.bank_id,
                    row_code=s.row_code,
                    tube_no=s.tube_no,
                    weight_grad=w_grad,
                    bias_grad=weighted_d,
                    loss_value=sample_weight * loss_val,
                    sample_weight=sample_weight,
                    skin_temp_c=float(s.skin_temp_c),
                    residual_z=combined_z,
                    long_tail_preserved=long_tail,
                    quarantined=False,
                )
            )

        mean_z = z_sum / active_eval_count if active_eval_count > 0 else 0.0
        plan = CreepGradBatchPlan(
            policy_version=policy.policy_version,
            policy_digest=policy.policy_digest,
            active_count=active_eval_count,
            quarantined_tubes=tuple(quarantined_tubes),
            long_tail_tubes=tuple(long_tail_tubes),
            max_valid_skin_temp_c=max_skin_temp,
            mean_residual_z=mean_z,
        )
        return contributions, plan

    def apply_reduced_step(
        self,
        reduced: ReducedGradientSum,
        plan: CreepGradBatchPlan,
        checkpoint: CheckpointSnapshot,
        policy: BoundaryPolicy,
    ) -> CreepWeightUpdate:
        """Apply clipped mean gradient update and reset accum if policy changed."""
        if (
            reduced.policy_version != policy.policy_version
            or reduced.policy_digest != policy.policy_digest
        ):
            raise ValueError("reduced gradient policy mismatch against active policy")

        policy_changed = (
            checkpoint.policy_version != policy.policy_version
            or checkpoint.policy_digest != policy.policy_digest
        )
        base_accum = (0.0, 0.0, 0.0, 0.0, 0.0) if policy_changed else checkpoint.grad_accum
        lr = self.effective_learning_rate(policy, checkpoint.step)

        if reduced.active_count == 0 or reduced.active_weight_sum <= 0.0:
            return CreepWeightUpdate(
                policy_version=policy.policy_version,
                policy_digest=policy.policy_digest,
                base_revision=checkpoint.revision,
                learning_rate=lr,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                clipped=False,
                accum_reset_on_version_change=policy_changed,
                next_weights=checkpoint.weights,
                next_bias=checkpoint.bias,
                next_grad_accum=base_accum,
                next_step=checkpoint.step,
                mean_loss=0.0,
                active_count=0,
                active_weight_sum=0.0,
                quarantined_tubes=plan.quarantined_tubes,
                long_tail_tubes=plan.long_tail_tubes,
                max_valid_skin_temp_c=plan.max_valid_skin_temp_c,
                canonical_digest=reduced.canonical_digest,
            )

        inv_w = 1.0 / reduced.active_weight_sum
        mean_w_grad = tuple(reduced.total_weight_grad[d] * inv_w for d in range(5))
        mean_b_grad = reduced.total_bias_grad * inv_w
        mean_loss = reduced.total_loss * inv_w

        # Blend version-aligned residual accumulation buffer with current step mean grad
        accum_blend = tuple(0.2 * base_accum[d] + mean_w_grad[d] for d in range(5))
        l1_norm = sum(abs(v) for v in accum_blend) + abs(mean_b_grad)
        clip_limit = max(1e-6, float(policy.l1_clip_norm))
        if l1_norm > clip_limit:
            scale = clip_limit / l1_norm
            clipped = True
        else:
            scale = 1.0
            clipped = False

        clipped_w = tuple(accum_blend[d] * scale for d in range(5))
        clipped_b = mean_b_grad * scale
        clipped_norm = sum(abs(v) for v in clipped_w) + abs(clipped_b)

        next_w = tuple(checkpoint.weights[d] - lr * clipped_w[d] for d in range(5))
        next_b = checkpoint.bias - lr * clipped_b

        return CreepWeightUpdate(
            policy_version=policy.policy_version,
            policy_digest=policy.policy_digest,
            base_revision=checkpoint.revision,
            learning_rate=lr,
            raw_grad_norm=l1_norm,
            clipped_grad_norm=clipped_norm,
            clipped=clipped,
            accum_reset_on_version_change=policy_changed,
            next_weights=(next_w[0], next_w[1], next_w[2], next_w[3], next_w[4]),
            next_bias=next_b,
            next_grad_accum=(
                clipped_w[0],
                clipped_w[1],
                clipped_w[2],
                clipped_w[3],
                clipped_w[4],
            ),
            next_step=checkpoint.step + 1,
            mean_loss=mean_loss,
            active_count=reduced.active_count,
            active_weight_sum=reduced.active_weight_sum,
            quarantined_tubes=plan.quarantined_tubes,
            long_tail_tubes=plan.long_tail_tubes,
            max_valid_skin_temp_c=plan.max_valid_skin_temp_c,
            canonical_digest=reduced.canonical_digest,
        )
