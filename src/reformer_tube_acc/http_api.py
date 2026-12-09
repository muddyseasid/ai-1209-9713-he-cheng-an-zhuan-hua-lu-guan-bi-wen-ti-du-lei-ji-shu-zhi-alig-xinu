"""Standard-library ThreadingHTTPServer API for reformer tube gradient service."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from reformer_tube_acc.furnace_bench_probe import FurnaceBenchProbeService
from reformer_tube_acc.furnace_row_in import WindowSpec
from reformer_tube_acc.reformer_snap_wal import (
    LedgerConflictError,
    LedgerNotFoundError,
    ReformerSnapWalService,
)
from reformer_tube_acc.tube_audit_sync import TubeAuditSyncService

REGISTERED_ROUTES: tuple[str, ...] = (
    "GET /healthz",
    "GET /routes",
    "GET /api/v1/reformer/state",
    "POST /api/v1/reformer/batches",
    "POST /api/v1/reformer/policies/rollback",
    "GET /api/v1/reformer/audit",
)


class ReformerApiDispatcher:
    """Stateless HTTP request router backed by SQLite WAL ledger and pipeline probe."""

    def __init__(self, wal: ReformerSnapWalService) -> None:
        self.wal = wal
        self.probe = FurnaceBenchProbeService(wal)
        self.audit = TubeAuditSyncService(wal)

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP method/path pair and return (status_code, json_payload)."""
        path = urlparse(raw_path).path
        verb = method.upper()

        if verb == "GET" and path == "/healthz":
            policy, ckpt, frozen = self.wal.get_active_state()
            return HTTPStatus.OK, {
                "status": "ok",
                "service": "reformer_tube_acc",
                "revision": ckpt.revision,
                "policy_version": policy.policy_version,
                "frozen_batches": frozen,
            }

        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}

        if verb == "GET" and path == "/api/v1/reformer/state":
            policy, ckpt, frozen = self.wal.get_active_state()
            return HTTPStatus.OK, {
                "policy": policy.to_dict(),
                "checkpoint": ckpt.to_dict(),
                "frozen_batch_count": frozen,
            }

        if verb == "GET" and path == "/api/v1/reformer/audit":
            view = self.audit.get_audit_view(limit=50)
            return HTTPStatus.OK, {
                "active_revision": view.active_revision,
                "active_policy_version": view.active_policy_version,
                "frozen_batch_count": view.frozen_batch_count,
                "total_events": view.total_events,
                "events": list(view.events),
            }

        if verb == "POST" and path == "/api/v1/reformer/batches":
            return self._handle_post_batch(body or {})

        if verb == "POST" and path == "/api/v1/reformer/policies/rollback":
            return self._handle_rollback(body or {})

        return HTTPStatus.NOT_FOUND, {
            "error": "not_found",
            "message": f"unknown route: {verb} {path}",
        }

    def _handle_post_batch(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            batch_id = str(body["batch_id"]).strip()
            expected_rev = int(body["expected_revision"])
            policy_version = str(body["policy_version"]).strip()
            win_start = int(body["window_start_ms"])
            win_end = int(body["window_end_ms"])
            samples = body["samples"]
            if not batch_id or not policy_version or not isinstance(samples, list):
                raise ValueError("batch_id, policy_version, and samples list are required")
            batch_size = int(body.get("batch_size", 8))
            late_grace = int(body.get("late_grace_ms", self.wal.get_active_state()[0].late_grace_ms))
            window = WindowSpec(win_start, win_end, late_grace_ms=late_grace)
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "message": str(exc)}

        try:
            result = self.probe.submit_and_commit_batch(
                batch_id=batch_id,
                expected_revision=expected_rev,
                policy_version=policy_version,
                window=window,
                raw_samples=samples,
                batch_size=batch_size,
            )
            return HTTPStatus.OK, result.to_dict()
        except LedgerConflictError as exc:
            return HTTPStatus.CONFLICT, {"error": "conflict", "message": str(exc)}
        except ValueError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_batch", "message": str(exc)}

    def _handle_rollback(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            expected_rev = int(body["expected_revision"])
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "message": str(exc)}

        retract_id = body.get("retract_batch_id")
        target_rev = body.get("target_revision")
        if retract_id is None and target_rev is None:
            return HTTPStatus.BAD_REQUEST, {
                "error": "invalid_request",
                "message": "provide target_revision or retract_batch_id",
            }

        try:
            if retract_id is not None:
                res = self.wal.retract_batch(str(retract_id), expected_revision=expected_rev)
            else:
                res = self.wal.rollback_to_revision(int(target_rev), expected_revision=expected_rev)
            self.audit.sync_rollback_marker(res)
            return HTTPStatus.OK, {
                "action": res.action,
                "previous_revision": res.previous_revision,
                "restored_revision": res.restored_revision,
                "new_revision": res.new_revision,
                "frozen_batch_ids": list(res.frozen_batch_ids),
                "policy_version": res.policy_version,
            }
        except LedgerNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "not_found", "message": str(exc)}
        except LedgerConflictError as exc:
            return HTTPStatus.CONFLICT, {"error": "conflict", "message": str(exc)}
        except (TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "message": str(exc)}


def make_http_handler(dispatcher: ReformerApiDispatcher) -> type[BaseHTTPRequestHandler]:
    """Create a ThreadingHTTPServer handler bound to the given dispatcher."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status, payload = dispatcher.dispatch("GET", self.path)
            self._send_json(status, payload)

        def do_POST(self) -> None:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "bad_content_length"})
                return
            raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "message": str(exc)})
                return
            status, payload = dispatcher.dispatch("POST", self.path, parsed)
            self._send_json(status, payload)

    return _Handler


def create_server(host: str, port: int, db_path: str | None = None) -> tuple[ThreadingHTTPServer, ReformerSnapWalService]:
    """Instantiate ThreadingHTTPServer with WAL backing store."""
    resolved_db = db_path or os.environ.get("REFORMER_DB_PATH", "/data/reformer_ledger.sqlite3")
    wal = ReformerSnapWalService(resolved_db)
    dispatcher = ReformerApiDispatcher(wal)
    server = ThreadingHTTPServer((host, port), make_http_handler(dispatcher))
    return server, wal
