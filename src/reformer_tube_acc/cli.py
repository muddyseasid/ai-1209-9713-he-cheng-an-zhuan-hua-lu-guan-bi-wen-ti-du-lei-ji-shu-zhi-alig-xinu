"""CLI entry point for reformer tube gradient accumulation and diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from reformer_tube_acc.furnace_bench_probe import (
    FurnaceBenchProbeService,
    generate_synthetic_samples,
)
from reformer_tube_acc.furnace_resume import (
    run_resume_replay as execute_resume_replay,
    run_resume_scale_bench,
)
from reformer_tube_acc.furnace_row_in import TubeSkinSample, WindowSpec
from reformer_tube_acc.http_api import create_server
from reformer_tube_acc.reformer_snap_wal import LedgerConflictError, ReformerSnapWalService
from reformer_tube_acc.tube_audit_sync import TubeAuditSyncService


def run_demo() -> dict[str, object]:
    """Execute end-to-end sample reformer pipeline with rollback freeze demonstration."""
    wal = ReformerSnapWalService(":memory:")
    try:
        probe = FurnaceBenchProbeService(wal)
        audit = TubeAuditSyncService(wal)
        policy, ckpt, _ = wal.get_active_state()
        base_ts = 1_730_000_000_000
        window = WindowSpec(base_ts, base_ts + 60_000, policy.late_grace_ms)

        samples = generate_synthetic_samples(16, base_ts_ms=base_ts)
        # Inject one pyrometer sentinel, one padded slot, one long-tail load, and one hotspot glitch
        samples.append(
            TubeSkinSample("BANK-N1", "ROW-A", 25, 1, base_ts + 100, -999.0, 3.2, 985.0, 3.1, 78.0, 0.01)
        )
        samples.append(
            TubeSkinSample("BANK-N1", "ROW-A", 26, 1, base_ts + 150, 920.0, 3.2, 985.0, 3.1, 78.0, 0.01, slot_padded=True)
        )
        samples.append(
            TubeSkinSample("BANK-S1", "ROW-C", 27, 1, base_ts + 180, 992.0, 3.0, 995.0, 3.1, 84.0, 2.3)
        )
        samples.append(
            TubeSkinSample("BANK-S1", "ROW-D", 28, 1, base_ts + 200, 1450.0, 3.2, 985.0, 3.1, 78.0, 8.5)
        )

        parity = probe.run_five_way_parity(samples, window, policy, ckpt, batch_size=5)
        commit_res = probe.submit_and_commit_batch(
            batch_id="demo-reformer-batch-001",
            expected_revision=1,
            policy_version=policy.policy_version,
            window=window,
            raw_samples=samples,
            batch_size=5,
        )
        rollback = wal.rollback_to_revision(target_revision=1, expected_revision=commit_res.revision)
        audit.sync_rollback_marker(rollback)

        stale_blocked = False
        try:
            probe.submit_and_commit_batch(
                batch_id="demo-reformer-batch-001",
                expected_revision=rollback.new_revision,
                policy_version=policy.policy_version,
                window=window,
                raw_samples=samples,
                batch_size=5,
            )
        except LedgerConflictError:
            stale_blocked = True

        view = audit.get_audit_view(limit=10)
        return {
            "command": "demo",
            "policy_version": policy.policy_version,
            "five_way_parity_ok": parity.parity_ok,
            "five_way_max_delta": parity.max_weight_delta,
            "committed_batch": commit_res.to_dict(),
            "rollback_new_revision": rollback.new_revision,
            "frozen_batches": list(rollback.frozen_batch_ids),
            "stale_resubmit_blocked": stale_blocked,
            "audit_events": view.total_events,
        }
    finally:
        wal.close()


def run_bench(items: int, batch_size: int) -> dict[str, object]:
    """Run O(N) linear scalability benchmark with tracemalloc."""
    wal = ReformerSnapWalService(":memory:")
    try:
        probe = FurnaceBenchProbeService(wal)
        report = probe.run_linear_bench(items=items, batch_size=batch_size)
        return {"command": "bench", **report.to_dict()}
    finally:
        wal.close()


def run_fault_replay() -> dict[str, object]:
    """Run adversarial fault-replay verification suite."""
    wal = ReformerSnapWalService(":memory:")
    try:
        probe = FurnaceBenchProbeService(wal)
        report = probe.run_fault_replay()
        return {"command": "fault-replay", **report.to_dict()}
    finally:
        wal.close()


def run_resume_replay() -> dict[str, object]:
    """Run round-wise resume invariant replay (suspend/once-settle/dedup/trip/scale)."""
    report = execute_resume_replay()
    return {"command": "resume-replay", **report.to_dict()}


def run_resume_bench(items: int = 1000) -> dict[str, object]:
    """Run the thousand-tube resume time/memory scale probe."""
    report = run_resume_scale_bench(items=items)
    return {"command": "resume-bench", **report.to_dict()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reformer-acc",
        description="Ammonia primary reformer tube skin gradient accumulation CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    sub.add_parser("demo", help="Run end-to-end reformer batch and rollback freeze demo")

    bench_p = sub.add_parser("bench", help="Run O(N) linear throughput and memory benchmark")
    bench_p.add_argument("--items", type=int, default=1500, help="Target sample count")
    bench_p.add_argument("--batch-size", type=int, default=50, help="Micro-batch size")

    sub.add_parser("fault-replay", aliases=["fuzz"], help="Run multi-scenario fault replay")

    resume_replay_p = sub.add_parser(
        "resume-replay",
        aliases=["resume-fault-replay", "resume-fuzz"],
        help="Run round-wise resume completion, dedup, once-settle and trip refresh replay",
    )
    resume_replay_p.set_defaults(resume_command="replay")

    resume_bench_p = sub.add_parser(
        "resume-bench", help="Run thousand-tube resume throughput and memory benchmark"
    )
    resume_bench_p.add_argument("--items", type=int, default=1000, help="Target tube count")

    serve_p = sub.add_parser("serve", help="Start standard-library HTTP server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument(
        "--db-path",
        default=os.environ.get("REFORMER_DB_PATH", "/data/reformer_ledger.sqlite3"),
        help="SQLite WAL ledger path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "demo":
        print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
        return 0
    if args.subcommand == "bench":
        out = run_bench(items=args.items, batch_size=args.batch_size)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if out.get("linear_ok") else 1
    if args.subcommand in {"fault-replay", "fuzz"}:
        out = run_fault_replay()
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if out.get("all_passed") else 1
    if args.subcommand in {"resume-replay", "resume-fault-replay", "resume-fuzz"}:
        out = run_resume_replay()
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if out.get("all_passed") else 1
    if args.subcommand == "resume-bench":
        out = run_resume_bench(items=args.items)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if out.get("linear_ok") else 1
    if args.subcommand == "serve":
        server, wal = create_server(args.host, args.port, db_path=args.db_path)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            wal.close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
