"""SQLite WAL store for autoclave curve pinning, optimistic locking, and rollback."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Sequence

from .contracts import (
    AutoclaveCurveVersion,
    CalibrationRollbackReceipt,
    CalibrationSwitchState,
    CheckpointStats,
    FlaggedRackRecord,
    GaugeCalibrationVersion,
    IdempotencyConflictError,
    KettleCommitEntry,
    OptimisticLockConflict,
    RollbackReceipt,
    StrengthSnapshot,
)

DEFAULT_CENTERS: tuple[float, ...] = (0.29, 24.0, 700.0, 1.05, 182.0, 8.0)
DEFAULT_SCALES: tuple[float, ...] = (0.03, 4.0, 80.0, 0.12, 5.0, 1.2)
DEFAULT_WEIGHTS: tuple[float, ...] = (-4.2, 2.6, 1.8, 3.1, 2.4, 2.1)
DEFAULT_BIAS_MPA: float = 72.0

# Gauge calibration genesis: the rpm encoder is assumed unbiased (offset 0) at commissioning.
GENESIS_GAUGE_DIMENSION: str = "centrifuge_rpm"
GENESIS_CALIB_CENTER: float = DEFAULT_CENTERS[2]
GENESIS_CALIB_OFFSET: float = 0.0

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS autoclave_curves ("
    "version INTEGER PRIMARY KEY, curve_tag TEXT NOT NULL, "
    "status TEXT NOT NULL CHECK(status IN ('active','superseded','quarantined')), "
    "feature_centers_json TEXT NOT NULL, feature_scales_json NOT NULL, "
    "weights_json TEXT NOT NULL, bias_mpa REAL NOT NULL, base_lr REAL NOT NULL, "
    "step_index INTEGER NOT NULL, revision_token TEXT NOT NULL, "
    "parent_version INTEGER, created_ts INTEGER NOT NULL, "
    "calib_version INTEGER NOT NULL DEFAULT 1);"
    "CREATE TABLE IF NOT EXISTS gauge_calibration_versions ("
    "calib_version INTEGER PRIMARY KEY, status TEXT NOT NULL "
    "CHECK(status IN ('active','superseded','quarantined')), "
    "gauge_dimension TEXT NOT NULL, reference_center REAL NOT NULL, "
    "active_offset REAL NOT NULL, revision_token TEXT NOT NULL, "
    "parent_version INTEGER, evidence_json TEXT NOT NULL, created_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS calib_switch_state ("
    "state_id INTEGER PRIMARY KEY CHECK(state_id = 1), "
    "pending_consecutive_kettles INTEGER NOT NULL, "
    "pending_mean_shift_rpm REAL NOT NULL, "
    "last_evidence_kettle TEXT NOT NULL, updated_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS strength_snapshots ("
    "snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT, commit_key TEXT NOT NULL UNIQUE, "
    "curve_version INTEGER NOT NULL, kettle_id TEXT NOT NULL, "
    "valid_pile_count INTEGER NOT NULL, empty_rack_count INTEGER NOT NULL, "
    "quarantined_count INTEGER NOT NULL, mean_pred_mpa REAL NOT NULL, "
    "mean_obs_mpa REAL NOT NULL, rmse_mpa REAL NOT NULL, "
    "max_abs_residual_mpa REAL NOT NULL, parity_max_diff REAL NOT NULL, "
    "batch_digest TEXT NOT NULL, created_ts INTEGER NOT NULL, "
    "calib_version INTEGER NOT NULL DEFAULT 1);"
    "CREATE TABLE IF NOT EXISTS kettle_commit_log ("
    "commit_key TEXT PRIMARY KEY, curve_version INTEGER NOT NULL, "
    "revision_token TEXT NOT NULL, kettle_id TEXT NOT NULL, "
    "batch_digest TEXT NOT NULL, status TEXT NOT NULL, "
    "payload_json TEXT NOT NULL, committed_ts INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS flagged_racks ("
    "flag_id INTEGER PRIMARY KEY AUTOINCREMENT, commit_key TEXT NOT NULL, "
    "autoclave_id TEXT NOT NULL, rack_slot TEXT NOT NULL, cure_ts INTEGER NOT NULL, "
    "reason_code TEXT NOT NULL, severity REAL NOT NULL, residual_mpa REAL NOT NULL, "
    "applied_weight REAL NOT NULL, quarantined INTEGER NOT NULL, recorded_ts INTEGER NOT NULL);"
)


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()}


class YardCheckpointStore:
    """Thread-safe SQLite WAL repository for prestressed pile curing model checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=3000;")
        self._conn.executescript(_SCHEMA_SQL)
        self._migrate_legacy_columns()
        self._ensure_genesis_curve()
        self._ensure_genesis_calibration()

    def _migrate_legacy_columns(self) -> None:
        """Add calibration columns to databases created before gauge versioning existed."""
        with self._lock:
            curve_cols = _table_columns(self._conn, "autoclave_curves")
            if "calib_version" not in curve_cols:
                self._conn.execute("ALTER TABLE autoclave_curves ADD COLUMN calib_version INTEGER NOT NULL DEFAULT 1")
            snap_cols = _table_columns(self._conn, "strength_snapshots")
            if "calib_version" not in snap_cols:
                self._conn.execute("ALTER TABLE strength_snapshots ADD COLUMN calib_version INTEGER NOT NULL DEFAULT 1")

    def _ensure_genesis_curve(self) -> None:
        with self._lock:
            if self._conn.execute("SELECT COUNT(*) FROM autoclave_curves").fetchone()[0] > 0:
                return
            token = self._derive_token(1, 0, DEFAULT_WEIGHTS, DEFAULT_BIAS_MPA, "genesis")
            self._conn.execute(
                "INSERT INTO autoclave_curves VALUES (?,?,?,?,?,?,?,?,?,?,NULL,?,1)",
                (1, "phc-v1-baseline", "active", json.dumps(list(DEFAULT_CENTERS)),
                 json.dumps(list(DEFAULT_SCALES)), json.dumps(list(DEFAULT_WEIGHTS)),
                 DEFAULT_BIAS_MPA, 0.08, 0, token, int(time.time())),
            )

    def _ensure_genesis_calibration(self) -> None:
        with self._lock:
            if self._conn.execute("SELECT COUNT(*) FROM gauge_calibration_versions").fetchone()[0] > 0:
                return
            now_ts = int(time.time())
            token = self._derive_calib_token(1, GENESIS_CALIB_OFFSET, "genesis")
            evidence = {"origin": "genesis", "gauge_dimension": GENESIS_GAUGE_DIMENSION}
            self._conn.execute(
                "INSERT INTO gauge_calibration_versions "
                "(calib_version, status, gauge_dimension, reference_center, active_offset, "
                "revision_token, parent_version, evidence_json, created_ts) "
                "VALUES (1,'active',?,?,?,?,NULL,?,?)",
                (GENESIS_GAUGE_DIMENSION, GENESIS_CALIB_CENTER, GENESIS_CALIB_OFFSET,
                 token, json.dumps(evidence), now_ts),
            )
            self._conn.execute(
                "INSERT INTO calib_switch_state (state_id, pending_consecutive_kettles, "
                "pending_mean_shift_rpm, last_evidence_kettle, updated_ts) VALUES (1,0,0.0,'',?)",
                (now_ts,),
            )

    def _derive_calib_token(self, calib_version: int, active_offset: float, salt: str) -> str:
        raw = f"c{calib_version}|off{active_offset:.10f}|{salt}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _derive_token(
        self, version: int, step_index: int, weights: Sequence[float], bias_mpa: float, salt: str
    ) -> str:
        raw = f"v{version}|s{step_index}|{','.join(f'{w:.10f}' for w in weights)}|{bias_mpa:.10f}|{salt}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _row_to_curve(self, row: sqlite3.Row) -> AutoclaveCurveVersion:
        return AutoclaveCurveVersion(
            version=int(row["version"]),
            curve_tag=str(row["curve_tag"]),
            status=str(row["status"]),
            feature_centers=tuple(float(v) for v in json.loads(row["feature_centers_json"])),
            feature_scales=tuple(float(v) for v in json.loads(row["feature_scales_json"])),
            weights=tuple(float(v) for v in json.loads(row["weights_json"])),
            bias_mpa=float(row["bias_mpa"]),
            base_lr=float(row["base_lr"]),
            step_index=int(row["step_index"]),
            revision_token=str(row["revision_token"]),
            parent_version=None if row["parent_version"] is None else int(row["parent_version"]),
            created_ts=int(row["created_ts"]),
            calib_version=int(row["calib_version"]),
        )

    def _row_to_calibration(self, row: sqlite3.Row) -> GaugeCalibrationVersion:
        return GaugeCalibrationVersion(
            calib_version=int(row["calib_version"]),
            status=str(row["status"]),
            gauge_dimension=str(row["gauge_dimension"]),
            reference_center=float(row["reference_center"]),
            active_offset=float(row["active_offset"]),
            revision_token=str(row["revision_token"]),
            parent_version=None if row["parent_version"] is None else int(row["parent_version"]),
            evidence=json.loads(row["evidence_json"]),
            created_ts=int(row["created_ts"]),
        )

    def _row_to_commit(self, row: sqlite3.Row, was_replay: bool) -> KettleCommitEntry:
        return KettleCommitEntry(
            commit_key=str(row["commit_key"]),
            curve_version=int(row["curve_version"]),
            revision_token=str(row["revision_token"]),
            kettle_id=str(row["kettle_id"]),
            batch_digest=str(row["batch_digest"]),
            status=str(row["status"]),
            payload=json.loads(row["payload_json"]),
            committed_ts=int(row["committed_ts"]),
            was_replay=was_replay,
        )

    def get_active_curve(self) -> AutoclaveCurveVersion:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM autoclave_curves WHERE status = 'active' ORDER BY version DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise RuntimeError("No active autoclave curing curve available")
            return self._row_to_curve(row)

    def get_curve_version(self, version: int) -> AutoclaveCurveVersion | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM autoclave_curves WHERE version = ?", (version,)).fetchone()
            return None if row is None else self._row_to_curve(row)

    def list_curves(self, include_quarantined: bool = True) -> list[AutoclaveCurveVersion]:
        with self._lock:
            sql = (
                "SELECT * FROM autoclave_curves ORDER BY version ASC"
                if include_quarantined
                else "SELECT * FROM autoclave_curves WHERE status != 'quarantined' ORDER BY version ASC"
            )
            return [self._row_to_curve(r) for r in self._conn.execute(sql).fetchall()]

    # ------------------------------------------------------------------
    # Gauge calibration versioning and hysteresis switch state
    # ------------------------------------------------------------------
    def get_active_calibration(self) -> GaugeCalibrationVersion:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM gauge_calibration_versions WHERE status = 'active' "
                "ORDER BY calib_version DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise RuntimeError("No active gauge calibration available")
            return self._row_to_calibration(row)

    def get_calibration_version(self, calib_version: int) -> GaugeCalibrationVersion | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM gauge_calibration_versions WHERE calib_version = ?", (calib_version,)
            ).fetchone()
            return None if row is None else self._row_to_calibration(row)

    def get_calibration_for_curve(self, curve_version: int) -> GaugeCalibrationVersion:
        """Return the exact gauge calibration that a historical curve version was bound to."""
        with self._lock:
            row = self._conn.execute(
                "SELECT calib_version FROM autoclave_curves WHERE version = ?", (curve_version,)
            ).fetchone()
            if row is None:
                raise ValueError(f"Curve version {curve_version} does not exist")
            calib = self.get_calibration_version(int(row["calib_version"]))
            if calib is None:  # pragma: no cover - invariant enforced by commits
                raise RuntimeError(f"Bound calibration {row['calib_version']} is missing")
            return calib

    def list_calibration_versions(self, include_quarantined: bool = True) -> list[GaugeCalibrationVersion]:
        with self._lock:
            sql = (
                "SELECT * FROM gauge_calibration_versions ORDER BY calib_version ASC"
                if include_quarantined
                else "SELECT * FROM gauge_calibration_versions WHERE status != 'quarantined' "
                "ORDER BY calib_version ASC"
            )
            return [self._row_to_calibration(r) for r in self._conn.execute(sql).fetchall()]

    def get_calib_switch_state(self) -> CalibrationSwitchState:
        with self._lock:
            row = self._conn.execute("SELECT * FROM calib_switch_state WHERE state_id = 1").fetchone()
            if row is None:  # pragma: no cover - seeded at construction
                return CalibrationSwitchState(0, 0.0, "", int(time.time()))
            return CalibrationSwitchState(
                pending_consecutive_kettles=int(row["pending_consecutive_kettles"]),
                pending_mean_shift_rpm=float(row["pending_mean_shift_rpm"]),
                last_evidence_kettle=str(row["last_evidence_kettle"]),
                updated_ts=int(row["updated_ts"]),
            )

    def save_calib_switch_state(self, state: CalibrationSwitchState) -> None:
        """Persist the bounded O(1) hysteresis counters (single-row table)."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO calib_switch_state VALUES (1,?,?,?,?) "
                "ON CONFLICT(state_id) DO UPDATE SET "
                "pending_consecutive_kettles=excluded.pending_consecutive_kettles, "
                "pending_mean_shift_rpm=excluded.pending_mean_shift_rpm, "
                "last_evidence_kettle=excluded.last_evidence_kettle, "
                "updated_ts=excluded.updated_ts",
                (state.pending_consecutive_kettles, state.pending_mean_shift_rpm,
                 state.last_evidence_kettle, state.updated_ts),
            )

    def commit_calibration_switch(
        self, *, active_offset: float, reference_center: float,
        evidence: dict[str, object], reason_salt: str,
    ) -> GaugeCalibrationVersion:
        """Atomically supersede the active gauge calibration with a re-based offset version."""
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active_row = self._conn.execute(
                    "SELECT * FROM gauge_calibration_versions WHERE status = 'active' "
                    "ORDER BY calib_version DESC LIMIT 1"
                ).fetchone()
                if active_row is None:
                    raise RuntimeError("No active gauge calibration found for switch")
                active = self._row_to_calibration(active_row)
                next_ver = int(
                    self._conn.execute(
                        "SELECT MAX(calib_version) FROM gauge_calibration_versions"
                    ).fetchone()[0]
                ) + 1
                token = self._derive_calib_token(next_ver, active_offset, reason_salt)
                self._conn.execute(
                    "UPDATE gauge_calibration_versions SET status='superseded' WHERE calib_version=?",
                    (active.calib_version,),
                )
                self._conn.execute(
                    "INSERT INTO gauge_calibration_versions "
                    "(calib_version, status, gauge_dimension, reference_center, active_offset, "
                    "revision_token, parent_version, evidence_json, created_ts) "
                    "VALUES (?, 'active', ?, ?, ?, ?, ?, ?, ?)",
                    (next_ver, active.gauge_dimension, float(reference_center),
                     float(active_offset), token, active.calib_version,
                     json.dumps(evidence, ensure_ascii=False), now_ts),
                )
                self._conn.execute(
                    "UPDATE calib_switch_state SET pending_consecutive_kettles=0, "
                    "pending_mean_shift_rpm=0.0, updated_ts=? WHERE state_id=1",
                    (now_ts,),
                )
                self._conn.execute("COMMIT")
                return self.get_calibration_version(next_ver)  # type: ignore[return-value]
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_calibration_to(self, target_calib_version: int, reason: str) -> CalibrationRollbackReceipt:
        """Restore a historical gauge calibration and quarantine every newer calibration."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                receipt = self._rollback_calibration_locked(target_calib_version, reason)
                self._conn.execute("COMMIT")
                return receipt
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _rollback_calibration_locked(
        self, target_calib_version: int, reason: str
    ) -> CalibrationRollbackReceipt:
        """Inner calibration rollback; assumes the caller already holds an open transaction."""
        target_row = self._conn.execute(
            "SELECT * FROM gauge_calibration_versions WHERE calib_version = ?",
            (target_calib_version,),
        ).fetchone()
        if target_row is None:
            raise ValueError(f"Calibration version {target_calib_version} does not exist")
        if str(target_row["status"]) == "quarantined":
            raise ValueError(f"Cannot roll back to quarantined calibration {target_calib_version}")
        newer = self._conn.execute(
            "SELECT calib_version FROM gauge_calibration_versions "
            "WHERE calib_version > ? AND status != 'quarantined' ORDER BY calib_version",
            (target_calib_version,),
        ).fetchall()
        q_vers = tuple(int(r["calib_version"]) for r in newer)
        self._conn.execute(
            "UPDATE gauge_calibration_versions SET status='quarantined' WHERE calib_version > ?",
            (target_calib_version,),
        )
        self._conn.execute(
            "UPDATE gauge_calibration_versions SET status='superseded' "
            "WHERE calib_version < ? AND status='active'",
            (target_calib_version,),
        )
        target = self._row_to_calibration(target_row)
        token = self._derive_calib_token(
            target.calib_version, target.active_offset, f"crb:{reason}:{len(q_vers)}"
        )
        now_ts = int(time.time())
        self._conn.execute(
            "UPDATE gauge_calibration_versions SET status='active', revision_token=? "
            "WHERE calib_version=?",
            (token, target_calib_version),
        )
        self._conn.execute(
            "UPDATE calib_switch_state SET pending_consecutive_kettles=0, "
            "pending_mean_shift_rpm=0.0, updated_ts=? WHERE state_id=1",
            (now_ts,),
        )
        return CalibrationRollbackReceipt(target_calib_version, q_vers, token, reason)

    def commit_kettle_update(
        self, *, commit_key: str, kettle_id: str, batch_digest: str,
        expected_version: int, expected_revision_token: str,
        new_weights: Sequence[float], new_bias_mpa: float, new_step_index: int,
        snapshot: StrengthSnapshot, flagged_racks: Sequence[FlaggedRackRecord],
        payload: dict[str, object], curve_tag: str | None = None,
        feature_centers: Sequence[float] | None = None, feature_scales: Sequence[float] | None = None,
        calib_version: int | None = None,
    ) -> KettleCommitEntry:
        """Atomically persist curve update, snapshot, commit log, and rack flags."""
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM kettle_commit_log WHERE commit_key = ?", (commit_key,)
                ).fetchone()
                if existing is not None:
                    if str(existing["batch_digest"]) != batch_digest:
                        raise IdempotencyConflictError(
                            f"commit_key={commit_key} bound to digest {existing['batch_digest']}"
                        )
                    self._conn.execute("COMMIT")
                    return self._row_to_commit(existing, was_replay=True)

                active_row = self._conn.execute(
                    "SELECT * FROM autoclave_curves WHERE status = 'active' ORDER BY version DESC LIMIT 1"
                ).fetchone()
                if active_row is None:
                    raise OptimisticLockConflict("No active curve found for commit")
                active = self._row_to_curve(active_row)
                if active.version != expected_version or active.revision_token != expected_revision_token:
                    raise OptimisticLockConflict(
                        f"Expected v{expected_version}/{expected_revision_token}, "
                        f"found v{active.version}/{active.revision_token}"
                    )
                bound_calib = int(calib_version) if calib_version is not None else active.calib_version
                calib_row = self._conn.execute(
                    "SELECT calib_version FROM gauge_calibration_versions WHERE calib_version=? "
                    "AND status='active'",
                    (bound_calib,),
                ).fetchone()
                if calib_row is None:
                    raise OptimisticLockConflict(
                        f"Calibration v{bound_calib} is not active; same-kettle caliber mixing is rejected"
                    )

                next_ver = int(self._conn.execute("SELECT MAX(version) FROM autoclave_curves").fetchone()[0]) + 1
                centers = tuple(float(v) for v in (feature_centers or active.feature_centers))
                scales = tuple(float(v) for v in (feature_scales or active.feature_scales))
                weights = tuple(float(v) for v in new_weights)
                new_token = self._derive_token(next_ver, new_step_index, weights, new_bias_mpa, commit_key)
                tag = curve_tag or f"phc-v{next_ver}-{kettle_id}"

                self._conn.execute("UPDATE autoclave_curves SET status='superseded' WHERE version=?", (active.version,))
                self._conn.execute(
                    "INSERT INTO autoclave_curves VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (next_ver, tag, "active", json.dumps(list(centers)), json.dumps(list(scales)),
                     json.dumps(list(weights)), float(new_bias_mpa), active.base_lr,
                     int(new_step_index), new_token, active.version, now_ts, bound_calib),
                )
                self._conn.execute(
                    "INSERT INTO strength_snapshots (commit_key,curve_version,kettle_id,valid_pile_count,"
                    "empty_rack_count,quarantined_count,mean_pred_mpa,mean_obs_mpa,rmse_mpa,"
                    "max_abs_residual_mpa,parity_max_diff,batch_digest,created_ts,calib_version) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (commit_key, next_ver, kettle_id, snapshot.valid_pile_count, snapshot.empty_rack_count,
                     snapshot.quarantined_count, snapshot.mean_pred_mpa, snapshot.mean_obs_mpa,
                     snapshot.rmse_mpa, snapshot.max_abs_residual_mpa, snapshot.parity_max_diff,
                     batch_digest, now_ts, bound_calib),
                )
                self._insert_flagged_racks(commit_key, flagged_racks, now_ts)
                enriched = dict(payload)
                enriched["curve_version"] = next_ver
                enriched["revision_token"] = new_token
                enriched["calib_version"] = bound_calib
                self._conn.execute(
                    "INSERT INTO kettle_commit_log VALUES (?,?,?,?,?,'committed',?,?)",
                    (commit_key, next_ver, new_token, kettle_id, batch_digest, json.dumps(enriched), now_ts),
                )
                self._conn.execute("COMMIT")
                return KettleCommitEntry(
                    commit_key, next_ver, new_token, kettle_id, batch_digest,
                    "committed", enriched, now_ts, False,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_held_kettle(
        self, *, commit_key: str, kettle_id: str, batch_digest: str, curve_version: int,
        revision_token: str, flagged_racks: Sequence[FlaggedRackRecord], payload: dict[str, object],
    ) -> KettleCommitEntry:
        """Persist a gated/held kettle audit entry without mutating active curve weights."""
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM kettle_commit_log WHERE commit_key = ?", (commit_key,)
                ).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT")
                    return self._row_to_commit(existing, was_replay=True)
                self._insert_flagged_racks(commit_key, flagged_racks, now_ts)
                held_payload = dict(payload)
                held_payload.setdefault("calib_version", curve_version)
                self._conn.execute(
                    "INSERT INTO kettle_commit_log VALUES (?,?,?,?,?,'held',?,?)",
                    (commit_key, curve_version, revision_token, kettle_id, batch_digest,
                     json.dumps(held_payload), now_ts),
                )
                self._conn.execute("COMMIT")
                return KettleCommitEntry(
                    commit_key, curve_version, revision_token, kettle_id, batch_digest,
                    "held", dict(held_payload), now_ts, False,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_version(self, target_version: int, reason: str = "operator_rollback") -> RollbackReceipt:
        """Atomically restore target curve version, its bound calibration, and quarantine newer rows."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target_row = self._conn.execute(
                    "SELECT * FROM autoclave_curves WHERE version = ?", (target_version,)
                ).fetchone()
                if target_row is None:
                    raise ValueError(f"Target curve version {target_version} does not exist")
                if str(target_row["status"]) == "quarantined":
                    raise ValueError(f"Cannot roll back to quarantined version {target_version}")

                newer = self._conn.execute(
                    "SELECT version FROM autoclave_curves WHERE version > ? AND status != 'quarantined' ORDER BY version",
                    (target_version,),
                ).fetchall()
                q_vers = tuple(int(r["version"]) for r in newer)
                self._conn.execute("UPDATE autoclave_curves SET status='quarantined' WHERE version > ?", (target_version,))
                self._conn.execute(
                    "UPDATE autoclave_curves SET status='superseded' WHERE version < ? AND status='active'",
                    (target_version,),
                )
                target = self._row_to_curve(target_row)
                token = self._derive_token(target.version, target.step_index, target.weights, target.bias_mpa, f"rb:{reason}:{len(q_vers)}")
                self._conn.execute(
                    "UPDATE autoclave_curves SET status='active', revision_token=? WHERE version=?",
                    (token, target_version),
                )
                if q_vers:
                    marks = ",".join("?" for _ in q_vers)
                    self._conn.execute(f"DELETE FROM strength_snapshots WHERE curve_version IN ({marks})", q_vers)

                # Reconciliation must restore the exact gauge calibration bound to that curve version.
                calib_receipt = self._rollback_calibration_locked(target.calib_version, f"curve_rb:{reason}")
                self._conn.execute("COMMIT")
                return RollbackReceipt(target_version, q_vers, token, reason, calib_receipt)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _insert_flagged_racks(self, commit_key: str, racks: Sequence[FlaggedRackRecord], now_ts: int) -> None:
        self._conn.executemany(
            "INSERT INTO flagged_racks (commit_key,autoclave_id,rack_slot,cure_ts,reason_code,"
            "severity,residual_mpa,applied_weight,quarantined,recorded_ts) VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(commit_key, r.autoclave_id, r.rack_slot, r.cure_ts, r.reason_code,
              r.severity, r.residual_mpa, r.applied_weight, 1 if r.quarantined else 0, now_ts)
             for r in racks],
        )

    def list_recent_snapshots(self, limit: int = 20) -> list[StrengthSnapshot]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM strength_snapshots ORDER BY snapshot_id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [
                StrengthSnapshot(
                    str(r["commit_key"]), int(r["curve_version"]), str(r["kettle_id"]),
                    int(r["valid_pile_count"]), int(r["empty_rack_count"]), int(r["quarantined_count"]),
                    float(r["mean_pred_mpa"]), float(r["mean_obs_mpa"]), float(r["rmse_mpa"]),
                    float(r["max_abs_residual_mpa"]), float(r["parity_max_diff"]),
                    str(r["batch_digest"]), int(r["created_ts"]), int(r["calib_version"]),
                )
                for r in rows
            ]

    def list_flagged_racks(self, commit_key: str | None = None, limit: int = 50) -> list[FlaggedRackRecord]:
        with self._lock:
            if commit_key:
                rows = self._conn.execute(
                    "SELECT * FROM flagged_racks WHERE commit_key=? ORDER BY flag_id ASC LIMIT ?",
                    (commit_key, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM flagged_racks ORDER BY flag_id DESC LIMIT ?", (limit,)
                ).fetchall()
            return [
                FlaggedRackRecord(
                    str(r["commit_key"]), str(r["autoclave_id"]), str(r["rack_slot"]),
                    int(r["cure_ts"]), str(r["reason_code"]), float(r["severity"]),
                    float(r["residual_mpa"]), float(r["applied_weight"]),
                    bool(r["quarantined"]), int(r["recorded_ts"]),
                )
                for r in rows
            ]

    def get_stats(self) -> CheckpointStats:
        with self._lock:
            active = self.get_active_curve()
            active_calib = self.get_active_calibration()
            cnt = lambda q: int(self._conn.execute(q).fetchone()[0])
            return CheckpointStats(
                active_version=active.version,
                total_curves=cnt("SELECT COUNT(*) FROM autoclave_curves"),
                quarantined_curves=cnt("SELECT COUNT(*) FROM autoclave_curves WHERE status='quarantined'"),
                snapshot_count=cnt("SELECT COUNT(*) FROM strength_snapshots"),
                commit_log_count=cnt("SELECT COUNT(*) FROM kettle_commit_log"),
                flagged_rack_count=cnt("SELECT COUNT(*) FROM flagged_racks"),
                active_calib_version=active_calib.calib_version,
                total_calibrations=cnt("SELECT COUNT(*) FROM gauge_calibration_versions"),
                quarantined_calibrations=cnt(
                    "SELECT COUNT(*) FROM gauge_calibration_versions WHERE status='quarantined'"
                ),
            )
