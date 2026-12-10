"""Tests for round-wise resume transmission, once-only settlement, and trip refresh."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from reformer_tube_acc.cli import run_resume_replay as cli_resume_replay
from reformer_tube_acc.furnace_resume import (
    FurnaceResumeCoordinator,
    ResumeNotCompleteError,
    ResumePacket,
    ResumePacketConflictError,
    ResumeSettlementPolicy,
    RowExpectation,
    build_standard_resume_scenario,
    build_furnace_grid,
    manifest_from_grid,
    run_resume_replay,
    run_resume_scale_bench,
)
from reformer_tube_acc.furnace_resume_sync import FurnaceResumeService as AliasSyncService
from reformer_tube_acc.tube_round_resume import TubeRoundResumeService
from reformer_tube_acc.furnace_bench_probe import FurnaceBenchProbeService
from reformer_tube_acc.furnace_row_in import TubeSkinSample, WindowSpec, sample_to_dict
from reformer_tube_acc.http_api import ReformerApiDispatcher, create_server
from reformer_tube_acc.reformer_snap_wal import ReformerSnapWalService


BASE_TS = 1_730_000_000_000


class TestResumeReplaySuite(unittest.TestCase):
    def test_embedded_replay_all_scenarios_pass(self) -> None:
        report = run_resume_replay()
        self.assertTrue(report.all_passed, msg=json.dumps(report.details, ensure_ascii=False, indent=2))
        self.assertEqual(report.passed_scenarios, report.total_scenarios)
        self.assertTrue(report.scenarios["partial_rows_suspended_without_commit"])
        self.assertTrue(report.scenarios["final_trip_refreshed_from_full_furnace"])
        self.assertTrue(report.scenarios["deadline_force_publish_once"])
        self.assertTrue(report.scenarios["packet_payload_conflict_rejected"])
        self.assertTrue(report.scenarios["thousand_tube_resume_time_memory_budget"])

    def test_cli_resume_replay_and_small_bench(self) -> None:
        out = cli_resume_replay()
        self.assertTrue(out["all_passed"])
        bench = run_resume_scale_bench(items=120)
        self.assertIsInstance(bench.linear_ok, bool)
        self.assertGreater(bench.target_scale.peak_mem_kb, 0.0)


class TestResumeCoordinatorInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = ReformerSnapWalService(":memory:")
        self.coord = FurnaceResumeCoordinator(self.wal)
        self.policy, self.ckpt, _ = self.wal.get_active_state()
        self.window = WindowSpec(BASE_TS, BASE_TS + 60_000, self.policy.late_grace_ms)

    def tearDown(self) -> None:
        self.wal.close()

    def test_alias_facades_point_to_same_implementation(self) -> None:
        self.assertIs(AliasSyncService, FurnaceResumeCoordinator)
        self.assertIs(TubeRoundResumeService, FurnaceResumeCoordinator)

    def test_partial_rows_suspend_and_never_publish(self) -> None:
        grid = build_furnace_grid(
            banks=("BANK-N1", "BANK-N2"), rows=("ROW-A", "ROW-B"),
            tubes_per_row=6, base_ts_ms=BASE_TS, seed=11,
        )
        manifest = manifest_from_grid(grid)
        self.coord.start_session("s-partial", window=self.window, expected_rows=manifest, batch_size=4)
        missing_row = ("BANK-N2", "ROW-B")
        partial = [s for s in grid if (s.bank_id, s.row_code) != missing_row]
        self.coord.submit_packet("s-partial", ResumePacket("p1", samples=tuple(partial)))

        snap = self.coord.get_session_snapshot("s-partial")
        self.assertFalse(snap.complete)
        self.assertEqual(snap.status, "pending")
        self.assertTrue(any(r["bank_id"] == missing_row[0] and r["row_code"] == missing_row[1]
                           for r in snap.missing_rows))
        _, ckpt, _ = self.wal.get_active_state()
        self.assertEqual(ckpt.revision, 1)
        self.assertFalse(ckpt.overtemp_trip_active)
        with self.assertRaises(ResumeNotCompleteError):
            self.coord.settle_session("s-partial")

    def test_complete_resume_settles_once_and_matches_canonical(self) -> None:
        scenario = build_standard_resume_scenario(resume_id="s-canonical")
        coord = FurnaceResumeCoordinator(self.wal)
        coord.start_session(
            scenario.resume_id, window=scenario.window,
            expected_rows=scenario.manifest_rows, batch_size=8,
        )
        for phase in scenario.phases[:3]:
            for packet in phase.packets:
                coord.submit_packet(scenario.resume_id, packet)

        snap = coord.get_session_snapshot(scenario.resume_id)
        self.assertEqual(snap.status, "settled")
        self.assertTrue(snap.settled)
        self.assertEqual(snap.unique_sample_count, len(scenario.canonical_samples))
        self.assertEqual(snap.duplicate_sample_count, scenario.rewrapped_duplicate_count)

        report = coord.settle_session(scenario.resume_id)
        self.assertTrue(report.already_settled)
        self.assertEqual(report.revision, 2)
        _, ckpt = self.wal.get_active_state()[:2]
        self.assertEqual(ckpt.revision, 2)
        reconcile = [
            e for e in self.wal.list_audit_events(limit=200)
            if e.batch_id == scenario.resume_id and e.event_type == "RECONCILE_OK"
        ]
        self.assertEqual(len(reconcile), 1)

        # Canonical oracle on an independent ledger from the same initial revision.
        oracle_wal = ReformerSnapWalService(":memory:")
        try:
            oracle = FurnaceBenchProbeService(oracle_wal)
            op, _ock, _ = oracle_wal.get_active_state()
            expected = oracle.submit_and_commit_batch(
                "oracle", 1, op.policy_version, scenario.window,
                list(scenario.canonical_samples), batch_size=8,
            )
            self.assertEqual(report.step, expected.step)
            self.assertEqual(report.overtemp_trip_active, expected.overtemp_trip_active)
            for d in range(5):
                self.assertAlmostEqual(report.weights[d], expected.weights[d], places=12)
            self.assertAlmostEqual(report.bias, expected.bias, places=12)
            self.assertEqual(report.canonical_digest, expected.canonical_digest)
        finally:
            oracle_wal.close()

    def test_out_of_order_empty_slots_and_oow_do_not_change_result(self) -> None:
        scenario = build_standard_resume_scenario(resume_id="s-disturb")
        coord = FurnaceResumeCoordinator(self.wal)
        coord.start_session(
            scenario.resume_id, window=scenario.window,
            expected_rows=scenario.manifest_rows, batch_size=8,
        )
        for phase in scenario.phases:
            for packet in phase.packets:
                result = coord.submit_packet(scenario.resume_id, packet)
                if phase.label.startswith("post-settlement"):
                    self.assertTrue(result.packet_replayed)

        snap = coord.get_session_snapshot(scenario.resume_id)
        self.assertEqual(snap.unique_sample_count, len(scenario.canonical_samples))
        self.assertEqual(snap.future_rejected, 1)
        self.assertEqual(snap.expired_rejected, 1)
        self.assertEqual(snap.malformed_rejected, 1)
        # Two explicit empty tube positions are carried as zero-contribution padded slots.
        self.assertGreaterEqual(snap.padded_sample_count, 2)
        self.assertEqual(snap.packet_replay_count, 3)
        self.assertEqual(snap.settlement["sample_count"], len(scenario.canonical_samples))

    def test_trip_refreshed_from_full_furnace_not_half_hint(self) -> None:
        from reformer_tube_acc.furnace_bench_probe import generate_synthetic_samples

        base_ts = BASE_TS
        window = WindowSpec(base_ts, base_ts + 60_000, 5000)
        base12 = generate_synthetic_samples(12, base_ts_ms=base_ts)
        hot_sample = TubeSkinSample(
            "BANK-N1", "ROW-A", 1, 1, base_ts + 5,
            998.0, 3.1, 995.0, 3.1, 82.0, 0.25,
        )
        full = [hot_sample] + list(base12[1:])
        positions = [(s.bank_id, s.row_code, s.tube_no, s.scan_seq) for s in full]

        coord = FurnaceResumeCoordinator(self.wal)
        coord.start_session("s-trip", window=window, expected_positions=positions, batch_size=4)
        coord.submit_packet("s-trip", ResumePacket("good", samples=tuple(base12[1:])))

        preview = coord.preview_furnace_state("s-trip")
        self.assertFalse(preview["overtemp_trip_active"])
        _, ckpt, _ = self.wal.get_active_state()
        self.assertFalse(ckpt.overtemp_trip_active)
        self.assertEqual(ckpt.revision, 1)

        ingest = coord.submit_packet("s-trip", ResumePacket("hot", samples=(hot_sample,)))
        self.assertIsNotNone(ingest.settlement)
        self.assertTrue(ingest.settlement.overtemp_trip_active)
        _, ckpt2, _ = self.wal.get_active_state()
        self.assertTrue(ckpt2.overtemp_trip_active)
        self.assertEqual(ckpt2.revision, 2)

    def test_force_settle_at_deadline_is_flagged_and_once(self) -> None:
        grid = build_furnace_grid(banks=("BANK-D1",), rows=("ROW-A", "ROW-B"),
                                 tubes_per_row=8, seed=5)
        manifest = manifest_from_grid(grid)
        coord = FurnaceResumeCoordinator(self.wal)
        coord.start_session(
            "s-deadline", window=self.window, expected_rows=manifest,
            settlement_policy=ResumeSettlementPolicy(auto_settle=False), batch_size=4,
        )
        row_a = tuple(s for s in grid if s.row_code == "ROW-A")
        coord.submit_packet("s-deadline", ResumePacket("a", samples=row_a))
        forced = coord.settle_session("s-deadline", force=True)
        self.assertTrue(forced.forced)
        self.assertAlmostEqual(forced.coverage_ratio, 0.5)
        again = coord.settle_session("s-deadline", force=True)
        self.assertTrue(again.already_settled)
        self.assertEqual(again.revision, forced.revision)
        snap = coord.get_session_snapshot("s-deadline")
        self.assertEqual(snap.status, "forced_settled")

    def test_same_packet_id_different_payload_conflicts(self) -> None:
        grid = build_furnace_grid(banks=("BANK-C1",), rows=("ROW-A",), tubes_per_row=4, seed=9)
        coord = FurnaceResumeCoordinator(self.wal)
        coord.start_session("s-conflict", window=self.window, expected_positions=[])
        coord.submit_packet("s-conflict", ResumePacket("p1", samples=grid[:2]))
        with self.assertRaises(ResumePacketConflictError):
            coord.submit_packet("s-conflict", ResumePacket("p1", samples=grid[2:]))
        self.assertEqual(coord.get_session_snapshot("s-conflict").unique_sample_count, 2)

    def test_unknown_session_raises_not_found(self) -> None:
        with self.assertRaises(Exception):
            self.coord.get_session_snapshot("does-not-exist")


class TestResumeHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = ReformerSnapWalService(":memory:")
        self.dispatcher = ReformerApiDispatcher(self.wal)
        self.base_ts = BASE_TS
        self.window_payload = {
            "window_start_ms": BASE_TS,
            "window_end_ms": BASE_TS + 60_000,
            "late_grace_ms": 5000,
        }
        self.grid = build_furnace_grid(
            banks=("BANK-H1",), rows=("ROW-A", "ROW-B"), tubes_per_row=4, seed=21,
        )
        self.manifest = [r.to_dict() for r in manifest_from_grid(self.grid)]

    def tearDown(self) -> None:
        self.wal.close()

    def _dict_samples(self, samples) -> list[dict]:
        return [sample_to_dict(s) for s in samples]

    def test_routes_listed(self) -> None:
        st, body = self.dispatcher.dispatch("GET", "/routes")
        self.assertEqual(st, 200)
        for route in (
            "POST /api/v1/reformer/resume/sessions",
            "GET /api/v1/reformer/resume/sessions/{resume_id}",
            "POST /api/v1/reformer/resume/sessions/{resume_id}/packets",
            "POST /api/v1/reformer/resume/sessions/{resume_id}/settle",
        ):
            self.assertIn(route, body["routes"])

    def test_full_resume_lifecycle_over_dedicated_routes(self) -> None:
        start_body = {"resume_id": "http-resume-1", **self.window_payload,
                      "expected_rows": self.manifest, "batch_size": 4}
        st, started = self.dispatcher.dispatch(
            "POST", "/api/v1/reformer/resume/sessions", start_body
        )
        self.assertEqual(st, 200, msg=started)
        self.assertEqual(started["status"], "pending")

        row_a = [s for s in self.grid if s.row_code == "ROW-A"]
        st, ing = self.dispatcher.dispatch(
            "POST", "/api/v1/reformer/resume/sessions/http-resume-1/packets",
            {"packet_id": "p-a", "samples": self._dict_samples(row_a)},
        )
        self.assertEqual(st, 200, msg=ing)
        self.assertFalse(ing["session"]["complete"])

        st, blocked = self.dispatcher.dispatch(
            "POST", "/api/v1/reformer/resume/sessions/http-resume-1/settle", {}
        )
        self.assertEqual(st, 409)
        self.assertEqual(blocked["error"], "resume_not_complete")

        row_b = [s for s in self.grid if s.row_code == "ROW-B"]
        st, ing2 = self.dispatcher.dispatch(
            "POST", "/api/v1/reformer/resume/sessions/http-resume-1/packets",
            {"packet_id": "p-b", "samples": self._dict_samples(row_b)},
        )
        self.assertEqual(st, 200, msg=ing2)
        self.assertIsNotNone(ing2["settlement"])
        self.assertEqual(ing2["session"]["status"], "settled")
        revision = ing2["settlement"]["revision"]
        self.assertEqual(revision, 2)

        # Idempotent settle replay.
        st, settled2 = self.dispatcher.dispatch(
            "POST", "/api/v1/reformer/resume/sessions/http-resume-1/settle", {}
        )
        self.assertEqual(st, 200)
        self.assertTrue(settled2["already_settled"])
        self.assertEqual(settled2["revision"], revision)

        # Identical packet retry is a replay and does not double samples.
        st, replay = self.dispatcher.dispatch(
            "POST", "/api/v1/reformer/resume/sessions/http-resume-1/packets",
            {"packet_id": "p-b", "samples": self._dict_samples(row_b)},
        )
        self.assertEqual(st, 200)
        self.assertTrue(replay["packet_replayed"])
        self.assertEqual(replay["session"]["unique_sample_count"], len(self.grid))

        st, detail = self.dispatcher.dispatch(
            "GET", "/api/v1/reformer/resume/sessions/http-resume-1"
        )
        self.assertEqual(st, 200)
        self.assertEqual(detail["unique_sample_count"], len(self.grid))

        st, listing = self.dispatcher.dispatch("GET", "/api/v1/reformer/resume")
        self.assertEqual(st, 200)
        self.assertGreaterEqual(listing["count"], 1)

    def test_resume_via_existing_batches_entry(self) -> None:
        state_st, state = self.dispatcher.dispatch("GET", "/api/v1/reformer/state")
        self.assertEqual(state_st, 200)
        rev = state["checkpoint"]["revision"]
        pol_ver = state["policy"]["policy_version"]

        row_a = [s for s in self.grid if s.row_code == "ROW-A"]
        payload_a = {
            "batch_id": "batch-packet-a",
            "resume_id": "batch-entry-resume",
            "expected_revision": rev,
            "policy_version": pol_ver,
            **self.window_payload,
            "expected_rows": self.manifest,
            "batch_size": 4,
            "samples": self._dict_samples(row_a),
        }
        st, res_a = self.dispatcher.dispatch("POST", "/api/v1/reformer/batches", payload_a)
        self.assertEqual(st, 200, msg=res_a)
        self.assertIn("session", res_a)
        self.assertIsNone(res_a["settlement"])

        row_b = [s for s in self.grid if s.row_code == "ROW-B"]
        payload_b = {
            **payload_a,
            "batch_id": "batch-packet-b",
            "samples": self._dict_samples(row_b),
        }
        st, res_b = self.dispatcher.dispatch("POST", "/api/v1/reformer/batches", payload_b)
        self.assertEqual(st, 200, msg=res_b)
        self.assertIsNotNone(res_b["settlement"])
        self.assertEqual(res_b["settlement"]["revision"], rev + 1)

        # Retry of the final batch-entry packet with the same batch_id is idempotent.
        st, retry = self.dispatcher.dispatch("POST", "/api/v1/reformer/batches", payload_b)
        self.assertEqual(st, 200)
        self.assertTrue(retry["packet_replayed"])
        self.assertEqual(retry["session"]["unique_sample_count"], len(self.grid))

        st, state2 = self.dispatcher.dispatch("GET", "/api/v1/reformer/state")
        self.assertEqual(st, 200)
        self.assertEqual(state2["checkpoint"]["revision"], rev + 1)

    def test_unknown_resume_session_returns_404(self) -> None:
        st, body = self.dispatcher.dispatch(
            "GET", "/api/v1/reformer/resume/sessions/missing"
        )
        self.assertEqual(st, 404)
        self.assertEqual(body["error"], "resume_session_not_found")

        st, body = self.dispatcher.dispatch(
            "POST", "/api/v1/reformer/resume/sessions/missing/settle", {}
        )
        self.assertEqual(st, 404)

    def test_bare_packets_route_and_preview(self) -> None:
        st, started = self.dispatcher.dispatch(
            "POST", "/api/v1/reformer/resume/sessions",
            {"resume_id": "bare-route", **self.window_payload,
             "expected_rows": self.manifest, "batch_size": 4},
        )
        self.assertEqual(st, 200, msg=started)

        # Bare /resume/packets route takes resume_id in the body.
        st, ing = self.dispatcher.dispatch(
            "POST", "/api/v1/reformer/resume/packets",
            {"resume_id": "bare-route", "packet_id": "p-all",
             "samples": self._dict_samples(self.grid)},
        )
        self.assertEqual(st, 200, msg=ing)
        self.assertEqual(ing["session"]["status"], "settled")
        self.assertIsNotNone(ing["settlement"])

        st, preview = self.dispatcher.dispatch(
            "GET", "/api/v1/reformer/resume/sessions/bare-route/preview"
        )
        self.assertEqual(st, 200)
        self.assertTrue(preview["provisional"])
        self.assertTrue(preview["settled"])
        self.assertIn("published_trip_active", preview)

    def test_invalid_resume_start_returns_400(self) -> None:
        st, body = self.dispatcher.dispatch(
            "POST", "/api/v1/reformer/resume/sessions",
            {"resume_id": "bad", "window_start_ms": 1},  # missing window_end / samples
        )
        self.assertEqual(st, 400)
        self.assertEqual(body["error"], "invalid_resume_request")

    def test_resume_routes_over_ephemeral_http_server(self) -> None:
        server, wal = create_server("127.0.0.1", 0, db_path=":memory:")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            start_body = json.dumps({
                "resume_id": "http-smoke",
                "window_start_ms": BASE_TS,
                "window_end_ms": BASE_TS + 60_000,
                "expected_rows": self.manifest,
                "batch_size": 4,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/v1/reformer/resume/sessions",
                data=start_body, headers={"Content-Type": "application/json"}, method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["resume_id"], "http-smoke")
                self.assertEqual(data["status"], "pending")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            wal.close()


if __name__ == "__main__":
    unittest.main()
