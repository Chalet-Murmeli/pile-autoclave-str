"""Persistence contracts for autoclave curing curves, snapshots, and rollback logs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class OptimisticLockConflict(RuntimeError):
    """Raised when a curve revision fails expected version or revision token check."""


class IdempotencyConflictError(RuntimeError):
    """Raised when a commit_key is reused with a different canonical batch digest."""


@dataclass(frozen=True)
class GaugeCalibrationVersion:
    """Versioned encoder gauge calibration (common-mode rpm offset) pinned in SQLite WAL."""

    calib_version: int
    status: str
    gauge_dimension: str
    reference_center: float
    active_offset: float
    revision_token: str
    parent_version: int | None
    evidence: dict[str, Any]
    created_ts: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationSwitchState:
    """Bounded O(1) rolling hysteresis state for the system-driven calibration switch."""

    pending_consecutive_kettles: int
    pending_mean_shift_rpm: float
    last_evidence_kettle: str
    updated_ts: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationRollbackReceipt:
    """Result of restoring the gauge calibration bound to a rolled-back curve version."""

    restored_calib_version: int
    quarantined_calib_versions: tuple[int, ...]
    active_revision_token: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["quarantined_calib_versions"] = list(self.quarantined_calib_versions)
        return data


@dataclass(frozen=True)
class AutoclaveCurveVersion:
    """Versioned autoclave curing strength regression curve pinned in SQLite WAL."""

    version: int
    curve_tag: str
    status: str
    feature_centers: tuple[float, ...]
    feature_scales: tuple[float, ...]
    weights: tuple[float, ...]
    bias_mpa: float
    base_lr: float
    step_index: int
    revision_token: str
    parent_version: int | None
    created_ts: int
    calib_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["feature_centers"] = list(self.feature_centers)
        data["feature_scales"] = list(self.feature_scales)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class StrengthSnapshot:
    """Persisted post-commit early compressive strength summary for a kettle batch."""

    commit_key: str
    curve_version: int
    kettle_id: str
    valid_pile_count: int
    empty_rack_count: int
    quarantined_count: int
    mean_pred_mpa: float
    mean_obs_mpa: float
    rmse_mpa: float
    max_abs_residual_mpa: float
    parity_max_diff: float
    batch_digest: str
    created_ts: int
    calib_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FlaggedRackRecord:
    """Persisted condensation-pocket, sentinel, or under-cured rack audit record."""

    commit_key: str
    autoclave_id: str
    rack_slot: str
    cure_ts: int
    reason_code: str
    severity: float
    residual_mpa: float
    applied_weight: float
    quarantined: bool
    recorded_ts: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KettleCommitEntry:
    """Idempotent commit log entry returned for committed or replayed kettle updates."""

    commit_key: str
    curve_version: int
    revision_token: str
    kettle_id: str
    batch_digest: str
    status: str
    payload: dict[str, Any]
    committed_ts: int
    was_replay: bool = False


@dataclass(frozen=True)
class RollbackReceipt:
    """Result of rolling back to an earlier autoclave curve version."""

    rolled_back_to: int
    quarantined_versions: tuple[int, ...]
    active_revision_token: str
    reason: str
    calib_rollback: CalibrationRollbackReceipt | None = None


@dataclass(frozen=True)
class CheckpointStats:
    """High-level storage inventory across SQLite WAL tables."""

    active_version: int
    total_curves: int
    quarantined_curves: int
    snapshot_count: int
    commit_log_count: int
    flagged_rack_count: int
    active_calib_version: int = 1
    total_calibrations: int = 1
    quarantined_calibrations: int = 0
