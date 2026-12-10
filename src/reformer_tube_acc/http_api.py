"""Standard-library ThreadingHTTPServer API for reformer tube gradient service."""

from __future__ import annotations

import json
import os
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote, urlparse

from reformer_tube_acc.furnace_bench_probe import FurnaceBenchProbeService
from reformer_tube_acc.furnace_resume import (
    FurnaceResumeCoordinator,
    ResumeNotCompleteError,
    ResumePacket,
    ResumePacketConflictError,
    ResumeSessionClosedError,
    ResumeSessionNotFoundError,
)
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
    "GET /api/v1/reformer/resume",
    "POST /api/v1/reformer/resume/sessions",
    "GET /api/v1/reformer/resume/sessions/{resume_id}",
    "GET /api/v1/reformer/resume/sessions/{resume_id}/preview",
    "POST /api/v1/reformer/resume/sessions/{resume_id}/packets",
    "POST /api/v1/reformer/resume/sessions/{resume_id}/settle",
    "POST /api/v1/reformer/resume/packets",
)

_RESUME_SESSION_PATH = re.compile(
    r"^/api/v1/reformer/resume/sessions/(?P<resume_id>[^/]+)(?:/(?P<action>packets|settle|preview))?$"
)


class ReformerApiDispatcher:
    """Stateless HTTP request router backed by SQLite WAL ledger and pipeline probe."""

    def __init__(self, wal: ReformerSnapWalService) -> None:
        self.wal = wal
        self.probe = FurnaceBenchProbeService(wal)
        self.audit = TubeAuditSyncService(wal)
        # Round-wise resume coordinator reusing the same probe/WAL batch entry.
        self.resume = FurnaceResumeCoordinator(wal, probe=self.probe)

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

        if verb == "GET" and path == "/api/v1/reformer/resume":
            return self._handle_resume_list()

        if verb == "POST" and path == "/api/v1/reformer/resume/sessions":
            return self._handle_resume_start(body or {})

        if verb == "POST" and path == "/api/v1/reformer/resume/packets":
            return self._handle_resume_packet(body or {}, path_resume_id=None)

        resume_match = _RESUME_SESSION_PATH.match(path)
        if resume_match is not None:
            resume_id = unquote(resume_match.group("resume_id"))
            action = resume_match.group("action")
            if verb == "GET" and action is None:
                return self._handle_resume_get(resume_id)
            if verb == "GET" and action == "preview":
                return self._handle_resume_preview(resume_id)
            if verb == "POST" and action == "packets":
                return self._handle_resume_packet(body or {}, path_resume_id=resume_id)
            if verb == "POST" and action == "settle":
                return self._handle_resume_settle(resume_id, body or {})
            return HTTPStatus.METHOD_NOT_ALLOWED, {
                "error": "method_not_allowed",
                "message": f"{verb} is not allowed for {path}",
            }

        return HTTPStatus.NOT_FOUND, {
            "error": "not_found",
            "message": f"unknown route: {verb} {path}",
        }

    def _handle_post_batch(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        # 沿用批次入口新增续传：同一 POST /batches 入口在携带 resume_id/session_id 时
        # 转为分轮续传包，未收齐挂起，收齐后由续传协调器只结清一次。
        resume_ref = body.get("resume_id") or body.get("session_id")
        if resume_ref is not None and str(resume_ref).strip():
            return self._handle_batch_entry_resume(body, str(resume_ref).strip())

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

    # ------------------------------------------------------------- resume API
    def _resume_error_response(self, exc: Exception) -> tuple[int, dict[str, Any]]:
        if isinstance(exc, ResumeSessionNotFoundError):
            return HTTPStatus.NOT_FOUND, {"error": "resume_session_not_found", "message": str(exc)}
        if isinstance(exc, ResumeNotCompleteError):
            return HTTPStatus.CONFLICT, {
                "error": "resume_not_complete",
                "message": str(exc),
                "coverage_ratio": exc.coverage_ratio,
                "missing_rows": [dict(row) for row in exc.missing_rows],
            }
        if isinstance(exc, (ResumePacketConflictError, ResumeSessionClosedError)):
            return HTTPStatus.CONFLICT, {"error": "resume_conflict", "message": str(exc)}
        if isinstance(exc, LedgerConflictError):
            return HTTPStatus.CONFLICT, {"error": "conflict", "message": str(exc)}
        if isinstance(exc, (KeyError, TypeError, ValueError)):
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_resume_request", "message": str(exc)}
        raise exc

    def _handle_resume_list(self) -> tuple[int, dict[str, Any]]:
        snapshots = self.resume.list_sessions()
        return HTTPStatus.OK, {
            "count": len(snapshots),
            "sessions": [snap.to_dict() for snap in snapshots],
        }

    def _handle_resume_start(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            resume_id = str(
                body.get("resume_id") or body.get("session_id") or body.get("batch_id") or ""
            ).strip()
            if not resume_id:
                raise ValueError("resume_id is required")
            win_start = int(body["window_start_ms"])
            win_end = int(body["window_end_ms"])
            late_grace = int(
                body.get("late_grace_ms", self.wal.get_active_state()[0].late_grace_ms)
            )
            window = WindowSpec(win_start, win_end, late_grace_ms=late_grace)
            positions = body.get("expected_positions")
            if positions is None:
                positions = body.get("expected_keys", ())
            snapshot = self.resume.start_session(
                resume_id,
                window=window,
                expected_rows=body.get("expected_rows", ()),
                expected_positions=positions or (),
                settlement_policy=body.get("settlement_policy"),
                auto_settle=body.get("auto_settle"),
                required_coverage_ratio=body.get("required_coverage_ratio"),
                batch_size=int(body.get("batch_size", 8)),
                expected_revision=body.get("expected_revision"),
                policy_version=body.get("policy_version"),
            )
            return HTTPStatus.OK, snapshot.to_dict()
        except Exception as exc:  # noqa: BLE001 - mapped to HTTP status below
            return self._resume_error_response(exc)

    def _handle_resume_get(self, resume_id: str) -> tuple[int, dict[str, Any]]:
        try:
            return HTTPStatus.OK, self.resume.get_session_snapshot(resume_id).to_dict()
        except Exception as exc:  # noqa: BLE001
            return self._resume_error_response(exc)

    def _handle_resume_preview(self, resume_id: str) -> tuple[int, dict[str, Any]]:
        try:
            return HTTPStatus.OK, self.resume.preview_furnace_state(resume_id)
        except Exception as exc:  # noqa: BLE001
            return self._resume_error_response(exc)

    def _handle_resume_packet(
        self,
        body: dict[str, Any],
        *,
        path_resume_id: str | None,
    ) -> tuple[int, dict[str, Any]]:
        try:
            resume_id = path_resume_id or str(body.get("resume_id") or body.get("session_id") or "").strip()
            if not resume_id:
                raise ValueError("resume_id is required in path or body")
            packet_body = body.get("packet") if isinstance(body.get("packet"), dict) else body
            packet = ResumePacket.from_payload(packet_body)
            report = self.resume.submit_packet(resume_id, packet)
            return HTTPStatus.OK, report.to_dict()
        except Exception as exc:  # noqa: BLE001
            return self._resume_error_response(exc)

    def _handle_resume_settle(
        self, resume_id: str, body: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        try:
            force = bool(body.get("force", False))
            rev_raw = body.get("expected_revision")
            expected_revision = int(rev_raw) if rev_raw is not None else None
            report = self.resume.settle_session(
                resume_id, force=force, expected_revision=expected_revision
            )
            return HTTPStatus.OK, report.to_dict()
        except ResumeNotCompleteError as exc:
            payload = {
                "error": "resume_not_complete",
                "message": str(exc),
                "coverage_ratio": exc.coverage_ratio,
                "missing_rows": [dict(row) for row in exc.missing_rows],
            }
            try:
                payload["session"] = self.resume.get_session_snapshot(resume_id).to_dict()
            except ResumeSessionNotFoundError:
                pass
            return HTTPStatus.CONFLICT, payload
        except Exception as exc:  # noqa: BLE001
            return self._resume_error_response(exc)

    def _handle_batch_entry_resume(
        self, body: dict[str, Any], resume_id: str
    ) -> tuple[int, dict[str, Any]]:
        """Resume path reused by ``POST /api/v1/reformer/batches`` (batch entry extension)."""
        try:
            packet_id = str(body.get("packet_id") or body.get("batch_id") or "").strip()
            if not packet_id:
                raise ValueError("batch_id/packet_id is required for a resume packet")
            samples = body.get("samples")
            if not isinstance(samples, list):
                raise ValueError("samples list is required")
            win_start = int(body["window_start_ms"])
            win_end = int(body["window_end_ms"])
            late_grace = int(
                body.get("late_grace_ms", self.wal.get_active_state()[0].late_grace_ms)
            )
            window = WindowSpec(win_start, win_end, late_grace_ms=late_grace)
            batch_size = int(body.get("batch_size", 8))

            try:
                self.resume.get_session_snapshot(resume_id)
            except ResumeSessionNotFoundError:
                positions = body.get("expected_positions")
                if positions is None:
                    positions = body.get("expected_keys", ())
                self.resume.start_session(
                    resume_id,
                    window=window,
                    expected_rows=body.get("expected_rows", ()),
                    expected_positions=positions or (),
                    settlement_policy=body.get("settlement_policy"),
                    auto_settle=body.get("auto_settle"),
                    required_coverage_ratio=body.get("required_coverage_ratio"),
                    batch_size=batch_size,
                    expected_revision=body.get("expected_revision"),
                    policy_version=body.get("policy_version"),
                )

            packet = ResumePacket(
                packet_id=packet_id,
                samples=tuple(samples),
                round_seq=int(body.get("round_seq", body.get("round", 0)) or 0),
                chunk_index=int(body.get("chunk_index", 0) or 0),
                chunk_total=int(body.get("chunk_total", 0) or 0),
                attempt=int(body.get("attempt", 1) or 1),
            )
            report = self.resume.submit_packet(resume_id, packet)
            payload = report.to_dict()

            if body.get("settle") is True and report.settlement is None:
                settlement = self.resume.settle_session(resume_id)
                payload["settlement"] = settlement.to_dict()
            return HTTPStatus.OK, payload
        except ResumeNotCompleteError as exc:
            return HTTPStatus.CONFLICT, {
                "error": "resume_not_complete",
                "message": str(exc),
                "coverage_ratio": exc.coverage_ratio,
                "missing_rows": [dict(row) for row in exc.missing_rows],
            }
        except Exception as exc:  # noqa: BLE001
            return self._resume_error_response(exc)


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
