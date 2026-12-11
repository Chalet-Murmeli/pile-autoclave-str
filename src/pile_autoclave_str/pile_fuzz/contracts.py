"""Contracts for five-mode numerical parity, fault replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class FiveModeParityResult:
    """Parity outcome across single-pile, micro-batch, full-kettle, shuffled, and sharded runs."""

    all_exact: bool
    modes_checked: tuple[str, ...]
    valid_pile_count: int
    empty_rack_count: int
    max_grad_diff: float
    max_weight_diff: float
    max_bias_diff: float
    max_rmse_diff: float
    canonical_digest: str
    reference_rmse_mpa: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["modes_checked"] = list(self.modes_checked)
        return data


@dataclass(frozen=True)
class FaultReplayResult:
    """Outcome of optimistic-lock race, idempotent retry, rollback, and quarantine replay."""

    all_passed: bool
    optimistic_lock_rejected_stale: bool
    idempotent_replay_verified: bool
    anomalous_kettle_held: bool
    rollback_quarantined_versions: tuple[int, ...]
    post_rollback_clean_commit_version: int
    active_version_after_replay: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["rollback_quarantined_versions"] = list(self.rollback_quarantined_versions)
        return data


@dataclass(frozen=True)
class MemoryBenchResult:
    """Streaming throughput and bounded-memory tracemalloc benchmark report."""

    items: int
    batches: int
    valid_processed: int
    empty_skipped: int
    elapsed_ms: float
    throughput_piles_per_sec: float
    peak_memory_kb: float
    current_memory_kb: float
    bounded_ok: bool
    rmse_mpa: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FuzzSuiteReport:
    """Combined verification bundle spanning parity, fault-replay, and memory bench."""

    parity: FiveModeParityResult
    fault_replay: FaultReplayResult
    memory_bench: MemoryBenchResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "parity": self.parity.to_dict(),
            "fault_replay": self.fault_replay.to_dict(),
            "memory_bench": self.memory_bench.to_dict(),
        }


@dataclass(frozen=True)
class CalibrationLifecycleResult:
    """End-to-end hysteresis calibration switch lifecycle across biased kettles."""

    all_passed: bool
    single_spike_did_not_switch: bool
    persistent_drift_triggered_switch: bool
    switched_calib_version: int
    final_active_offset_rpm: float
    rollback_restored_calib_version: int
    rollback_restored_offset_rpm: float
    post_rollback_snapshot_calib_version: int
    same_kettle_calib_uniform: bool
    decisions: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["decisions"] = list(self.decisions)
        return data


@dataclass(frozen=True)
class MultiKettleCalibBenchResult:
    """Bounded-memory / linear-time benchmark for consecutive kettle calibration runs."""

    kettle_count: int
    total_valid_piles: int
    peak_memory_kb: float
    elapsed_ms: float
    per_kettle_ms: float
    kettles_per_sec: float
    bounded_ok: bool
    final_calib_version: int
    final_pending_kettles: int
    planner_peak_kb: float = 0.0
    planner_state_size_bytes: int = 0
    planner_state_size_ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
