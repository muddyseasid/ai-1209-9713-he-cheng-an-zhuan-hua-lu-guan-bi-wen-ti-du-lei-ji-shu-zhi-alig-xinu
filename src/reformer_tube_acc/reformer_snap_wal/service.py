"""SQLite WAL state ledger with optimistic locking, idempotency, and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from reformer_tube_acc.reformer_snap_wal.contracts import (
    AuditJournalEntry,
    BatchCommitResult,
    BoundaryPolicy,
    CheckpointSnapshot,
    LedgerConflictError,
    LedgerNotFoundError,
    RollbackResult,
)

_FALLBACK_CONFIG: dict[str, Any] = {
    "policy_version": "reformer-boundary-v1",
    "lr_base": 0.04,
    "lr_decay": 0.02,
    "l1_clip_norm": 1.25,
    "huber_delta": 0.75,
    "temp_alarm_c": 985.0,
    "long_tail_z": 2.4,
    "trip_z": 5.5,
    "min_scale_floor": 1e-4,
    "max_parity_delta": 1e-9,
    "late_grace_ms": 5000,
    "sentinels": [-999.0, -9999.0, 9999.0],
    "feature_anchors": [920.0, 3.2, 985.0, 3.1, 78.0],
    "initial_weights": [0.18, -0.14, 0.11, 0.06, 0.09],
    "initial_bias": 0.02,
}


def load_defaults_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load default reformer configuration JSON from disk or built-in fallback."""
    if config_path is None:
        candidate = Path(__file__).resolve().parents[3] / "config" / "defaults.json"
        if candidate.is_file():
            config_path = candidate
    if config_path is not None and config_path.is_file():
        return json.loads(config_path.read_text(encoding="utf-8"))
    return dict(_FALLBACK_CONFIG)


def policy_from_config(cfg: dict[str, Any]) -> BoundaryPolicy:
    """Build a BoundaryPolicy instance from a config dictionary."""
    anchors = tuple(float(v) for v in cfg["feature_anchors"])
    if len(anchors) != 5:
        raise ValueError("feature_anchors must have exactly 5 elements")
    return BoundaryPolicy(
        policy_version=str(cfg["policy_version"]),
        lr_base=float(cfg["lr_base"]),
        lr_decay=float(cfg["lr_decay"]),
        l1_clip_norm=float(cfg["l1_clip_norm"]),
        huber_delta=float(cfg["huber_delta"]),
        temp_alarm_c=float(cfg["temp_alarm_c"]),
        long_tail_z=float(cfg["long_tail_z"]),
        trip_z=float(cfg["trip_z"]),
        min_scale_floor=float(cfg["min_scale_floor"]),
        max_parity_delta=float(cfg["max_parity_delta"]),
        late_grace_ms=int(cfg["late_grace_ms"]),
        sentinels=tuple(float(v) for v in cfg["sentinels"]),
        feature_anchors=(anchors[0], anchors[1], anchors[2], anchors[3], anchors[4]),
    )


class ReformerSnapWalService:
    """Transactional SQLite WAL store for boundary policies and checkpoints."""

    def __init__(self, db_path: str = ":memory:", config_path: Path | None = None) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=3000")
        self._init_schema(config_path)

    def _init_schema(self, config_path: Path | None) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS reformer_policy_versions (
                    policy_version TEXT PRIMARY KEY,
                    policy_digest TEXT NOT NULL,
                    policy_json TEXT NOT NULL,
                    created_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reformer_checkpoints (
                    revision INTEGER PRIMARY KEY,
                    policy_version TEXT NOT NULL,
                    policy_digest TEXT NOT NULL,
                    weights_json TEXT NOT NULL,
                    bias REAL NOT NULL,
                    grad_accum_json TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    overtemp_trip_active INTEGER NOT NULL,
                    created_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reformer_batch_journal (
                    batch_id TEXT PRIMARY KEY,
                    payload_sha256 TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    policy_digest TEXT NOT NULL,
                    pre_revision INTEGER NOT NULL,
                    post_revision INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    frozen INTEGER NOT NULL DEFAULT 0,
                    metrics_json TEXT NOT NULL,
                    created_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reformer_audit_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    policy_version TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_ms INTEGER NOT NULL
                );
                """
            )
            if self._conn.execute("SELECT COUNT(*) FROM reformer_checkpoints").fetchone()[0] == 0:
                cfg = load_defaults_config(config_path)
                policy = policy_from_config(cfg)
                now_ms = int(time.time() * 1000)
                init_w = tuple(float(x) for x in cfg["initial_weights"])
                init_b = float(cfg["initial_bias"])
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    self._conn.execute(
                        "INSERT INTO reformer_policy_versions VALUES (?, ?, ?, ?)",
                        (policy.policy_version, policy.policy_digest, json.dumps(policy.to_dict()), now_ms),
                    )
                    self._insert_checkpoint(
                        1, policy.policy_version, policy.policy_digest,
                        (init_w[0], init_w[1], init_w[2], init_w[3], init_w[4]),
                        init_b, (0.0, 0.0, 0.0, 0.0, 0.0), 0, False, now_ms,
                    )
                    self._conn.execute("COMMIT")
                except Exception:
                    self._conn.execute("ROLLBACK")
                    raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _insert_checkpoint(
        self,
        revision: int,
        policy_version: str,
        policy_digest: str,
        weights: tuple[float, float, float, float, float],
        bias: float,
        grad_accum: tuple[float, float, float, float, float],
        step: int,
        overtemp_trip_active: bool,
        now_ms: int,
    ) -> None:
        self._conn.execute(
            "INSERT INTO reformer_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                revision, policy_version, policy_digest, json.dumps(list(weights)),
                float(bias), json.dumps(list(grad_accum)), int(step), int(overtemp_trip_active), now_ms,
            ),
        )

    def _insert_audit(
        self, event_type: str, batch_id: str, revision: int,
        policy_version: str, summary: dict[str, Any], now_ms: int,
    ) -> int:
        cur = self._conn.execute(
            "INSERT INTO reformer_audit_events(event_type, batch_id, revision, policy_version, summary_json, created_ms) VALUES (?, ?, ?, ?, ?, ?)",
            (event_type, batch_id, int(revision), policy_version, json.dumps(summary), now_ms),
        )
        return int(cur.lastrowid)

    def _row_to_checkpoint(self, row: sqlite3.Row) -> CheckpointSnapshot:
        w = tuple(float(v) for v in json.loads(row["weights_json"]))
        g = tuple(float(v) for v in json.loads(row["grad_accum_json"]))
        return CheckpointSnapshot(
            revision=int(row["revision"]),
            policy_version=str(row["policy_version"]),
            policy_digest=str(row["policy_digest"]),
            weights=(w[0], w[1], w[2], w[3], w[4]),
            bias=float(row["bias"]),
            grad_accum=(g[0], g[1], g[2], g[3], g[4]),
            step=int(row["step"]),
            overtemp_trip_active=bool(row["overtemp_trip_active"]),
        )

    def _latest_checkpoint_unlocked(self) -> CheckpointSnapshot:
        row = self._conn.execute("SELECT * FROM reformer_checkpoints ORDER BY revision DESC LIMIT 1").fetchone()
        assert row is not None
        return self._row_to_checkpoint(row)

    def get_active_state(self) -> tuple[BoundaryPolicy, CheckpointSnapshot, int]:
        """Return active boundary policy, latest checkpoint, and frozen batch count."""
        with self._lock:
            ckpt = self._latest_checkpoint_unlocked()
            row = self._conn.execute(
                "SELECT policy_json FROM reformer_policy_versions WHERE policy_version = ?",
                (ckpt.policy_version,),
            ).fetchone()
            if row is None:
                raise LedgerNotFoundError(f"unknown policy_version: {ckpt.policy_version}")
            frozen = int(self._conn.execute("SELECT COUNT(*) FROM reformer_batch_journal WHERE frozen = 1").fetchone()[0])
            return policy_from_config(json.loads(row["policy_json"])), ckpt, frozen

    def publish_policy_version(self, policy: BoundaryPolicy, expected_revision: int) -> CheckpointSnapshot:
        """Register and activate a new boundary policy version, clearing stale accum."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._latest_checkpoint_unlocked()
                if cur.revision != expected_revision:
                    raise LedgerConflictError(f"revision conflict: expected {expected_revision}, active {cur.revision}")
                now_ms = int(time.time() * 1000)
                existing = self._conn.execute(
                    "SELECT policy_digest FROM reformer_policy_versions WHERE policy_version = ?",
                    (policy.policy_version,),
                ).fetchone()
                if existing is not None and existing["policy_digest"] != policy.policy_digest:
                    raise LedgerConflictError(f"policy_version {policy.policy_version} digest conflict")
                if existing is None:
                    self._conn.execute(
                        "INSERT INTO reformer_policy_versions VALUES (?, ?, ?, ?)",
                        (policy.policy_version, policy.policy_digest, json.dumps(policy.to_dict()), now_ms),
                    )
                new_rev = cur.revision + 1
                zeros = (0.0, 0.0, 0.0, 0.0, 0.0)
                self._insert_checkpoint(
                    new_rev, policy.policy_version, policy.policy_digest,
                    cur.weights, cur.bias, zeros, cur.step, cur.overtemp_trip_active, now_ms,
                )
                self._insert_audit(
                    "POLICY_PUBLISH", "", new_rev, policy.policy_version,
                    {"policy_digest": policy.policy_digest, "previous_revision": cur.revision}, now_ms,
                )
                self._conn.execute("COMMIT")
                return CheckpointSnapshot(
                    revision=new_rev, policy_version=policy.policy_version, policy_digest=policy.policy_digest,
                    weights=cur.weights, bias=cur.bias, grad_accum=zeros, step=cur.step,
                    overtemp_trip_active=cur.overtemp_trip_active,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def commit_batch(
        self,
        batch_id: str,
        payload_sha256: str,
        expected_revision: int,
        policy_version: str,
        policy_digest: str,
        next_weights: tuple[float, float, float, float, float],
        next_bias: float,
        next_grad_accum: tuple[float, float, float, float, float],
        next_step: int,
        overtemp_trip_active: bool,
        metrics: dict[str, Any],
    ) -> BatchCommitResult:
        """Atomically persist batch checkpoint or return deduplicated idempotent commit."""
        if not batch_id:
            raise ValueError("batch_id must be non-empty")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM reformer_batch_journal WHERE batch_id = ?", (batch_id,)).fetchone()
                if existing is not None:
                    if int(existing["frozen"]) == 1:
                        raise LedgerConflictError(f"batch {batch_id} is frozen after rollback/retraction")
                    if str(existing["payload_sha256"]) != payload_sha256:
                        raise LedgerConflictError(f"batch {batch_id} payload digest mismatch")
                    self._conn.execute("COMMIT")
                    return BatchCommitResult(
                        batch_id=batch_id, status=str(existing["status"]),
                        revision=int(existing["post_revision"]), policy_version=str(existing["policy_version"]),
                        deduplicated=True, frozen=False,
                    )
                cur = self._latest_checkpoint_unlocked()
                if cur.revision != expected_revision:
                    raise LedgerConflictError(f"revision conflict: expected {expected_revision}, active {cur.revision}")
                if cur.policy_version != policy_version or cur.policy_digest != policy_digest:
                    raise LedgerConflictError(f"stale boundary policy: batch={policy_version}, active={cur.policy_version}")

                now_ms = int(time.time() * 1000)
                new_rev = cur.revision + 1
                self._insert_checkpoint(
                    new_rev, policy_version, policy_digest,
                    next_weights, next_bias, next_grad_accum, next_step, overtemp_trip_active, now_ms,
                )
                self._conn.execute(
                    "INSERT INTO reformer_batch_journal VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (batch_id, payload_sha256, policy_version, policy_digest, cur.revision, new_rev, "COMMITTED", 0, json.dumps(metrics), now_ms),
                )
                self._insert_audit("BATCH_COMMIT", batch_id, new_rev, policy_version, metrics, now_ms)
                self._conn.execute("COMMIT")
                return BatchCommitResult(
                    batch_id=batch_id, status="COMMITTED", revision=new_rev,
                    policy_version=policy_version, deduplicated=False, frozen=False,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _restore_and_freeze_unlocked(
        self, action: str, target_revision: int, freeze_from_post_rev: int,
        expected_revision: int, status_label: str, batch_ref: str,
    ) -> RollbackResult:
        cur = self._latest_checkpoint_unlocked()
        if cur.revision != expected_revision:
            raise LedgerConflictError(f"revision conflict: expected {expected_revision}, active {cur.revision}")
        target_row = self._conn.execute("SELECT * FROM reformer_checkpoints WHERE revision = ?", (target_revision,)).fetchone()
        if target_row is None:
            raise LedgerNotFoundError(f"target revision {target_revision} not found")
        target = self._row_to_checkpoint(target_row)
        affected = self._conn.execute(
            "SELECT batch_id FROM reformer_batch_journal WHERE post_revision >= ? AND frozen = 0 ORDER BY post_revision ASC",
            (freeze_from_post_rev,),
        ).fetchall()
        frozen_ids = tuple(str(r["batch_id"]) for r in affected)
        now_ms = int(time.time() * 1000)
        if frozen_ids:
            self._conn.execute(
                "UPDATE reformer_batch_journal SET frozen = 1, status = ? WHERE post_revision >= ? AND frozen = 0",
                (status_label, freeze_from_post_rev),
            )
        new_rev = cur.revision + 1
        self._insert_checkpoint(
            new_rev, target.policy_version, target.policy_digest,
            target.weights, target.bias, (0.0, 0.0, 0.0, 0.0, 0.0),
            target.step, target.overtemp_trip_active, now_ms,
        )
        self._insert_audit(
            "BATCH_RETRACT" if action == "RETRACT" else "ROLLBACK",
            batch_ref, new_rev, target.policy_version,
            {"restored_revision": target_revision, "frozen_batches": list(frozen_ids)}, now_ms,
        )
        return RollbackResult(
            action=action, previous_revision=cur.revision, restored_revision=target_revision,
            new_revision=new_rev, frozen_batch_ids=frozen_ids, policy_version=target.policy_version,
        )

    def rollback_to_revision(self, target_revision: int, expected_revision: int) -> RollbackResult:
        """Restore checkpoint to target_revision and freeze all batches committed after it."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                res = self._restore_and_freeze_unlocked(
                    "ROLLBACK", target_revision, target_revision + 1, expected_revision, "FROZEN", "",
                )
                self._conn.execute("COMMIT")
                return res
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_batch(self, batch_id: str, expected_revision: int) -> RollbackResult:
        """Retract a committed batch, freezing it and dependent batches while restoring prior state."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT * FROM reformer_batch_journal WHERE batch_id = ?", (batch_id,)).fetchone()
                if row is None:
                    raise LedgerNotFoundError(f"batch {batch_id} not found")
                res = self._restore_and_freeze_unlocked(
                    "RETRACT", int(row["pre_revision"]), int(row["post_revision"]),
                    expected_revision, "RETRACTED_FROZEN", batch_id,
                )
                self._conn.execute("COMMIT")
                return res
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def is_batch_frozen(self, batch_id: str) -> bool:
        """Check whether a batch ID has been frozen by rollback or retraction."""
        with self._lock:
            row = self._conn.execute("SELECT frozen FROM reformer_batch_journal WHERE batch_id = ?", (batch_id,)).fetchone()
            return bool(row is not None and int(row["frozen"]) == 1)

    def append_audit_event(
        self, event_type: str, batch_id: str, revision: int, policy_version: str, summary: dict[str, Any],
    ) -> int:
        """Append a standalone reconciliation or diagnostic audit event."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                eid = self._insert_audit(event_type, batch_id, revision, policy_version, summary, int(time.time() * 1000))
                self._conn.execute("COMMIT")
                return eid
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_audit_events(self, limit: int = 50) -> list[AuditJournalEntry]:
        """Return most recent audit journal entries."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM reformer_audit_events ORDER BY event_id DESC LIMIT ?", (int(limit),)).fetchall()
            return [
                AuditJournalEntry(
                    event_id=int(r["event_id"]), event_type=str(r["event_type"]), batch_id=str(r["batch_id"]),
                    revision=int(r["revision"]), policy_version=str(r["policy_version"]),
                    summary_json=json.loads(str(r["summary_json"])), created_ms=int(r["created_ms"]),
                )
                for r in rows
            ]
