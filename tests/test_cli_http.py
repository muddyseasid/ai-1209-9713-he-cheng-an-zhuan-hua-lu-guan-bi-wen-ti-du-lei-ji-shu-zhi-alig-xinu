"""Unit tests for reformer_tube_acc CLI commands and HTTP API routes."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from reformer_tube_acc.cli import run_bench, run_demo, run_fault_replay
from reformer_tube_acc.furnace_bench_probe import generate_synthetic_samples
from reformer_tube_acc.furnace_row_in import sample_to_dict
from reformer_tube_acc.http_api import ReformerApiDispatcher, create_server
from reformer_tube_acc.reformer_snap_wal import ReformerSnapWalService


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = ReformerSnapWalService(":memory:")
        self.dispatcher = ReformerApiDispatcher(self.wal)
        self.base_ts = 1_730_000_000_000

    def tearDown(self) -> None:
        self.wal.close()

    def test_healthz_routes_and_unknown_404(self) -> None:
        st, body = self.dispatcher.dispatch("GET", "/healthz")
        self.assertEqual(st, 200)
        self.assertEqual(body["status"], "ok")

        st_r, routes_body = self.dispatcher.dispatch("GET", "/routes")
        self.assertEqual(st_r, 200)
        self.assertIn("POST /api/v1/reformer/batches", routes_body["routes"])

        st_404, err = self.dispatcher.dispatch("GET", "/api/v1/unknown")
        self.assertEqual(st_404, 404)
        self.assertEqual(err["error"], "not_found")

    def test_state_batch_commit_and_rollback_endpoints(self) -> None:
        st_s, state = self.dispatcher.dispatch("GET", "/api/v1/reformer/state")
        self.assertEqual(st_s, 200)
        pol_ver = state["policy"]["policy_version"]
        rev = state["checkpoint"]["revision"]

        samples = [sample_to_dict(s) for s in generate_synthetic_samples(8, base_ts_ms=self.base_ts)]
        payload = {
            "batch_id": "http-batch-1",
            "expected_revision": rev,
            "policy_version": pol_ver,
            "window_start_ms": self.base_ts,
            "window_end_ms": self.base_ts + 60_000,
            "samples": samples,
        }
        st_b, b_res = self.dispatcher.dispatch("POST", "/api/v1/reformer/batches", payload)
        self.assertEqual(st_b, 200)
        self.assertEqual(b_res["revision"], 2)

        # Conflict on stale revision
        st_conf, _ = self.dispatcher.dispatch("POST", "/api/v1/reformer/batches", {**payload, "batch_id": "http-batch-2"})
        self.assertEqual(st_conf, 409)

        # Rollback back to revision 1
        st_rb, rb_res = self.dispatcher.dispatch(
            "POST",
            "/api/v1/reformer/policies/rollback",
            {"expected_revision": 2, "target_revision": 1},
        )
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb_res["frozen_batch_ids"], ["http-batch-1"])

        st_aud, aud_body = self.dispatcher.dispatch("GET", "/api/v1/reformer/audit")
        self.assertEqual(st_aud, 200)
        self.assertGreaterEqual(aud_body["total_events"], 2)

    def test_bad_request_payloads_return_400(self) -> None:
        st, _ = self.dispatcher.dispatch("POST", "/api/v1/reformer/batches", {"batch_id": ""})
        self.assertEqual(st, 400)
        st_rb, _ = self.dispatcher.dispatch("POST", "/api/v1/reformer/policies/rollback", {"expected_revision": 1})
        self.assertEqual(st_rb, 400)

    def test_ephemeral_port_http_smoke(self) -> None:
        server, wal = create_server("127.0.0.1", 0, db_path=":memory:")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["service"], "reformer_tube_acc")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            wal.close()

    def test_cli_demo_and_fault_replay(self) -> None:
        demo_out = run_demo()
        self.assertTrue(demo_out["five_way_parity_ok"])
        self.assertTrue(demo_out["stale_resubmit_blocked"])
        replay_out = run_fault_replay()
        self.assertTrue(replay_out["all_passed"])

    def test_cli_bench_small_run(self) -> None:
        bench_out = run_bench(items=120, batch_size=30)
        self.assertIsInstance(bench_out["linear_ok"], bool)


if __name__ == "__main__":
    unittest.main()
