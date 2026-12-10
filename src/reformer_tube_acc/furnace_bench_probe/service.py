"""End-to-end reformer pipeline coordinator, 5-way parity, and O(N) bench."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Any, Iterable

from reformer_tube_acc.creep_weight_sched import CreepWeightSchedService, CreepWeightUpdate
from reformer_tube_acc.furnace_bench_probe.contracts import (
    BenchScalePoint,
    FaultReplayReport,
    FiveWayParityReport,
    LinearBenchReport,
    PipelineCommitResponse,
)
from reformer_tube_acc.furnace_row_in import (
    FurnaceRowInService,
    TubeSkinSample,
    WindowSpec,
)
from reformer_tube_acc.hotspot_trip_gate import HotspotTripGateService
from reformer_tube_acc.pyro_sentinel_mask import PyroSentinelMaskService
from reformer_tube_acc.reformer_snap_wal import (
    BoundaryPolicy,
    CheckpointSnapshot,
    LedgerConflictError,
    ReformerSnapWalService,
    compute_payload_sha256,
)
from reformer_tube_acc.tube_audit_sync import TubeAuditSyncService
from reformer_tube_acc.tube_pair_reduce import ShardPartialSum, TubePairReduceService


def generate_synthetic_samples(
    count: int,
    base_ts_ms: int = 1_730_000_000_000,
    temp_offset_c: float = 0.0,
) -> list[TubeSkinSample]:
    """Generate deterministic primary reformer tube readings across rows and banks."""
    banks = ("BANK-N1", "BANK-N2", "BANK-S1")
    rows = ("ROW-A", "ROW-B", "ROW-C", "ROW-D")
    items: list[TubeSkinSample] = []
    for idx in range(count):
        bank = banks[idx % len(banks)]
        row = rows[(idx // len(banks)) % len(rows)]
        tube_no = (idx % 24) + 1
        scan_seq = (idx // 24) + 1
        phase = (idx % 17) - 8
        skin_temp = 920.0 + temp_offset_c + phase * 2.1 + (idx % 5) * 0.45
        sc_ratio = 3.15 + ((idx % 9) - 4) * 0.04
        flue_temp = 985.0 + phase * 1.8
        pressure = 3.05 + (idx % 7) * 0.03
        firing = 76.0 + (idx % 11) * 0.9
        creep_rate = 0.015 * (skin_temp - (920.0 + temp_offset_c)) - 0.08 * (sc_ratio - 3.15)
        items.append(
            TubeSkinSample(
                bank_id=bank,
                row_code=row,
                tube_no=tube_no,
                scan_seq=scan_seq,
                ts_ms=base_ts_ms + (idx % 40) * 50,
                skin_temp_c=skin_temp,
                steam_carbon_ratio=sc_ratio,
                flue_gas_temp_c=flue_temp,
                tube_pressure_mpa=pressure,
                burner_firing_pct=firing,
                creep_damage_rate=creep_rate,
                slot_padded=False,
            )
        )
    return items


class FurnaceBenchProbeService:
    """Orchestrates reformer tube alignment, parity checks, fault replay, and bench."""

    def __init__(self, wal: ReformerSnapWalService) -> None:
        self.wal = wal
        self.row_in = FurnaceRowInService()
        self.reducer = TubePairReduceService()
        self.sched = CreepWeightSchedService()
        self.gate = HotspotTripGateService()
        self.audit = TubeAuditSyncService(wal)

    def create_resume_coordinator(self) -> "object":
        """Create a round-wise resume coordinator sharing this probe and WAL.

        The resume coordinator reuses :meth:`submit_and_commit_batch` as its single
        settlement entry so resume commits inherit the same parity, gate, idempotency
        and audit guarantees.
        """
        from reformer_tube_acc.furnace_resume import FurnaceResumeCoordinator

        return FurnaceResumeCoordinator(self.wal, probe=self)

    def execute_mode(
        self,
        raw_items: Iterable[TubeSkinSample | dict[str, Any]],
        window: WindowSpec,
        policy: BoundaryPolicy,
        checkpoint: CheckpointSnapshot,
        mode: str,
        batch_size: int = 8,
    ) -> tuple[CreepWeightUpdate, int, int, int]:
        """Run M1->M2->M4->M3->M4.apply in one of the five batching topologies."""
        parsed, _ = self.row_in.coerce_samples(raw_items)
        if mode == "shuffled":
            rng = random.Random(202611)
            parsed = list(parsed)
            rng.shuffle(parsed)

        chunk_size = 1 if mode == "single_item" else (max(1, len(parsed)) if mode == "full_batch" else batch_size)
        pad_tail = mode in {"micro_batch", "shuffled"}
        ingested = self.row_in.ingest_and_chunk(
            parsed, window, batch_size=chunk_size, pad_tail=pad_tail
        )

        mask_svc = PyroSentinelMaskService(policy)
        global_stats = mask_svc.compute_moments(ingested.accepted_samples)
        masked_count = global_stats.padded_count + global_stats.sentinel_count

        if mode == "sharded":
            shards = self.row_in.split_by_bank_shards(ingested.accepted_samples, shard_count=3)
            chunk_groups = shards if shards else [list(ingested.accepted_samples)]
        else:
            chunk_groups = [list(ch.samples) for ch in ingested.chunks]

        partials: list[ShardPartialSum] = []
        combined_quarantined: list[str] = []
        combined_long_tail: list[str] = []
        max_temp = 0.0
        z_weighted = 0.0
        total_eval = 0

        for idx, group in enumerate(chunk_groups):
            masked = mask_svc.mask_and_scale(group, reference_stats=global_stats)
            contribs, plan = self.sched.build_contributions(masked, checkpoint, policy)
            partials.append(
                self.reducer.reduce_shard_contributions(f"{mode}-{idx}", contribs, policy)
            )
            combined_quarantined.extend(plan.quarantined_tubes)
            combined_long_tail.extend(plan.long_tail_tubes)
            max_temp = max(max_temp, plan.max_valid_skin_temp_c)
            z_weighted += plan.mean_residual_z * plan.active_count
            total_eval += plan.active_count

        reduced = self.reducer.merge_shards(partials, policy)
        merged_plan = self.sched.build_contributions(
            mask_svc.mask_and_scale([], reference_stats=global_stats), checkpoint, policy
        )[1]
        # Replace merged metadata cleanly using combined shard observations
        from reformer_tube_acc.creep_weight_sched.contracts import CreepGradBatchPlan

        merged_plan = CreepGradBatchPlan(
            policy_version=policy.policy_version,
            policy_digest=policy.policy_digest,
            active_count=total_eval,
            quarantined_tubes=tuple(sorted(combined_quarantined)),
            long_tail_tubes=tuple(sorted(combined_long_tail)),
            max_valid_skin_temp_c=max_temp,
            mean_residual_z=(z_weighted / total_eval if total_eval > 0 else merged_plan.mean_residual_z),
        )
        update = self.sched.apply_reduced_step(reduced, merged_plan, checkpoint, policy)
        return update, masked_count, ingested.future_rejected, ingested.expired_rejected

    def run_five_way_parity(
        self,
        raw_items: Iterable[TubeSkinSample | dict[str, Any]],
        window: WindowSpec,
        policy: BoundaryPolicy,
        checkpoint: CheckpointSnapshot,
        batch_size: int = 8,
    ) -> FiveWayParityReport:
        """Verify strict numerical invariance across all five execution topologies."""
        items_list = list(raw_items)
        modes = ("single_item", "micro_batch", "full_batch", "shuffled", "sharded")
        results: dict[str, CreepWeightUpdate] = {}
        for mode in modes:
            update, _, _, _ = self.execute_mode(
                items_list, window, policy, checkpoint, mode=mode, batch_size=batch_size
            )
            results[mode] = update

        ref = results["full_batch"]
        max_w_delta = 0.0
        max_b_delta = 0.0
        for upd in results.values():
            for d in range(5):
                max_w_delta = max(max_w_delta, abs(upd.next_weights[d] - ref.next_weights[d]))
            max_b_delta = max(max_b_delta, abs(upd.next_bias - ref.next_bias))

        return FiveWayParityReport(
            max_weight_delta=max_w_delta,
            max_bias_delta=max_b_delta,
            parity_ok=(max_w_delta <= policy.max_parity_delta and max_b_delta <= policy.max_parity_delta),
            canonical_digests={m: results[m].canonical_digest for m in modes},
            mode_steps={m: results[m].next_step for m in modes},
        )

    def submit_and_commit_batch(
        self,
        batch_id: str,
        expected_revision: int,
        policy_version: str,
        window: WindowSpec,
        raw_samples: list[dict[str, Any]] | list[TubeSkinSample],
        batch_size: int = 8,
    ) -> PipelineCommitResponse:
        """Execute full reformer pipeline, verify gate, and atomically commit to WAL."""
        policy, ckpt, _ = self.wal.get_active_state()
        if self.wal.is_batch_frozen(batch_id):
            raise LedgerConflictError(f"batch {batch_id} is frozen and cannot be resubmitted")
        if ckpt.revision != expected_revision:
            raise LedgerConflictError(
                f"revision conflict: expected {expected_revision}, active {ckpt.revision}"
            )
        if policy.policy_version != policy_version:
            raise LedgerConflictError(
                f"stale policy_version: request={policy_version}, active={policy.policy_version}"
            )

        micro_upd, masked_cnt, fut_rej, exp_rej = self.execute_mode(
            raw_samples, window, policy, ckpt, mode="micro_batch", batch_size=batch_size
        )
        full_upd, _, _, _ = self.execute_mode(
            raw_samples, window, policy, ckpt, mode="full_batch", batch_size=batch_size
        )
        parity_delta = max(
            max(abs(micro_upd.next_weights[d] - full_upd.next_weights[d]) for d in range(5)),
            abs(micro_upd.next_bias - full_upd.next_bias),
        )

        decision = self.gate.evaluate_gate(
            micro_upd,
            ckpt,
            policy,
            expected_revision=expected_revision,
            parity_delta=parity_delta,
            batch_frozen=False,
        )
        if not decision.approved:
            raise LedgerConflictError(f"hotspot gate rejected batch: {decision.rejection_reason}")

        serialized_payload = {
            "policy_version": policy_version,
            "window_start_ms": window.window_start_ms,
            "window_end_ms": window.window_end_ms,
            "samples": [
                s if isinstance(s, dict) else s.__dict__ for s in raw_samples
            ],
        }
        payload_hash = compute_payload_sha256(serialized_payload)
        metrics = {
            "active_count": micro_upd.active_count,
            "masked_count": masked_cnt,
            "quarantined_count": decision.quarantined_count,
            "long_tail_count": decision.long_tail_preserved_count,
            "parity_delta": parity_delta,
            "overtemp_trip_active": decision.overtemp_trip_active,
        }
        commit_res = self.wal.commit_batch(
            batch_id=batch_id,
            payload_sha256=payload_hash,
            expected_revision=expected_revision,
            policy_version=policy.policy_version,
            policy_digest=policy.policy_digest,
            next_weights=micro_upd.next_weights,
            next_bias=micro_upd.next_bias,
            next_grad_accum=micro_upd.next_grad_accum,
            next_step=micro_upd.next_step,
            overtemp_trip_active=decision.overtemp_trip_active,
            metrics=metrics,
        )
        reconcile = self.audit.build_reconciliation(
            batch_id=batch_id,
            before_ckpt=ckpt,
            update=micro_upd,
            decision=decision,
            masked_count=masked_cnt,
            post_revision=commit_res.revision,
        )
        self.audit.sync_reconciliation_event(reconcile)

        return PipelineCommitResponse(
            batch_id=commit_res.batch_id,
            status=commit_res.status,
            revision=commit_res.revision,
            policy_version=commit_res.policy_version,
            deduplicated=commit_res.deduplicated,
            overtemp_trip_active=decision.overtemp_trip_active,
            parity_delta=parity_delta,
            active_count=micro_upd.active_count,
            masked_count=masked_cnt,
            quarantined_count=decision.quarantined_count,
            long_tail_count=decision.long_tail_preserved_count,
            future_rejected=fut_rej,
            expired_rejected=exp_rej,
            weights=micro_upd.next_weights,
            bias=micro_upd.next_bias,
            step=micro_upd.next_step,
            canonical_digest=micro_upd.canonical_digest,
        )

    def run_linear_bench(self, items: int = 1500, batch_size: int = 50) -> LinearBenchReport:
        """Measure throughput, P95 chunk latency, and tracemalloc memory across two scales."""
        if items < 60:
            items = 60
        small_n = max(30, items // 3)

        def _measure(n: int) -> BenchScalePoint:
            policy, ckpt, _ = self.wal.get_active_state()
            samples = generate_synthetic_samples(n)
            window = WindowSpec(1_730_000_000_000, 1_730_000_100_000, policy.late_grace_ms)
            tracemalloc.start()
            t0 = time.perf_counter()
            chunk_times: list[float] = []
            for start in range(0, n, batch_size):
                c0 = time.perf_counter()
                self.execute_mode(
                    samples[start : start + batch_size],
                    window,
                    policy,
                    ckpt,
                    mode="micro_batch",
                    batch_size=min(batch_size, 16),
                )
                chunk_times.append((time.perf_counter() - c0) * 1000.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            sorted_lat = sorted(chunk_times) or [0.0]
            p95_idx = min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat)) - 1))
            throughput = n / max(elapsed_ms / 1000.0, 1e-6)
            return BenchScalePoint(
                items=n,
                batch_size=batch_size,
                elapsed_ms=round(elapsed_ms, 3),
                throughput_items_s=round(throughput, 1),
                p95_batch_ms=round(sorted_lat[p95_idx], 3),
                peak_mem_kb=round(peak_bytes / 1024.0, 2),
            )

        small_pt = _measure(small_n)
        target_pt = _measure(items)
        lat_ratio = target_pt.elapsed_ms / max(small_pt.elapsed_ms, 1e-3)
        mem_ratio = target_pt.peak_mem_kb / max(small_pt.peak_mem_kb, 1e-3)
        linear_ok = lat_ratio <= 5.5 and mem_ratio <= 5.5
        return LinearBenchReport(
            small_scale=small_pt,
            target_scale=target_pt,
            latency_scale_ratio=lat_ratio,
            memory_scale_ratio=mem_ratio,
            linear_ok=linear_ok,
        )

    def run_fault_replay(self) -> FaultReplayReport:
        """Execute deterministic fault-replay checks in isolated in-memory WAL."""
        iso_wal = ReformerSnapWalService(":memory:")
        try:
            probe = FurnaceBenchProbeService(iso_wal)
            policy, ckpt, _ = iso_wal.get_active_state()
            window = WindowSpec(1_730_000_000_000, 1_730_000_100_000, policy.late_grace_ms)

            # 1. Five-way parity
            base_samples = generate_synthetic_samples(24)
            parity = probe.run_five_way_parity(base_samples, window, policy, ckpt, batch_size=5)

            # 2. Large baseline offset (1e6 °C synthetic shift)
            offset_samples = generate_synthetic_samples(18, temp_offset_c=1_000_000.0)
            offset_parity = probe.run_five_way_parity(offset_samples, window, policy, ckpt, batch_size=4)

            # 3. Sentinel + padding + zero-variance protection
            pad_only = [FurnaceRowInService.build_padding_slot(window.window_end_ms, i) for i in range(4)]
            pad_upd, _, _, _ = probe.execute_mode(pad_only, window, policy, ckpt, mode="micro_batch", batch_size=4)
            pad_zero_ok = pad_upd.next_step == ckpt.step and pad_upd.next_weights == ckpt.weights

            # 4. Window future / expired rejection
            bad_window = [
                TubeSkinSample("BANK-N1", "ROW-A", 1, 1, window.window_end_ms + 9999, 920.0, 3.2, 985.0, 3.1, 78.0, 0.01),
                TubeSkinSample("BANK-N1", "ROW-A", 2, 1, window.window_start_ms - 99999, 920.0, 3.2, 985.0, 3.1, 78.0, 0.01),
            ]
            ing = probe.row_in.ingest_and_chunk(bad_window, window, batch_size=4)
            window_ok = ing.future_rejected == 1 and ing.expired_rejected == 1 and len(ing.accepted_samples) == 0

            # 5. Commit, rollback, and frozen batch block
            probe.submit_and_commit_batch("replay-b1", 1, policy.policy_version, window, base_samples[:12])
            rb = iso_wal.rollback_to_revision(target_revision=1, expected_revision=2)
            probe.audit.sync_rollback_marker(rb)
            frozen_blocked = False
            try:
                probe.submit_and_commit_batch("replay-b1", rb.new_revision, policy.policy_version, window, base_samples[:12])
            except LedgerConflictError:
                frozen_blocked = True

            scenarios = {
                "five_way_parity": parity.parity_ok,
                "large_offset_parity": offset_parity.parity_ok,
                "padding_zero_step": pad_zero_ok,
                "window_boundary_guard": window_ok,
                "rollback_freeze_guard": frozen_blocked and "replay-b1" in rb.frozen_batch_ids,
            }
            passed = sum(1 for v in scenarios.values() if v)
            return FaultReplayReport(
                total_scenarios=len(scenarios),
                passed_scenarios=passed,
                all_passed=(passed == len(scenarios)),
                scenarios=scenarios,
                details={
                    "five_way_delta": parity.max_weight_delta,
                    "offset_delta": offset_parity.max_weight_delta,
                    "frozen_batches": list(rb.frozen_batch_ids),
                },
            )
        finally:
            iso_wal.close()
