"""Contracts for encoder common-mode bias detection and hysteresis calibration switching."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class EncoderBiasRule:
    """Thresholds governing common-mode rpm bias detection per kettle.

    A reading below ``min_valid_piles`` is considered insufficient evidence and
    never participates in a switch decision. ``bias_floor_rpm`` is the dead zone
    below which a measured common-mode shift is treated as noise.
    """

    gauge_dimension: str = "centrifuge_rpm"
    min_valid_piles: int = 4
    bias_floor_rpm: float = 25.0
    process_variation_floor_rpm: float = 60.0


@dataclass(frozen=True)
class CalibrationSwitchPolicy:
    """Hysteresis policy deciding when the system rebases the encoder calibration.

    A single outlier kettle only records evidence. The calibration is switched
    only after ``confirm_kettles`` consecutive kettles, each reporting a
    same-direction common-mode shift beyond ``bias_floor_rpm``, whose mean shift
    also exceeds the floor. A constant-process kettle (rpm spread below
    ``process_variation_floor_rpm``) still counts as valid common-mode evidence.
    """

    confirm_kettles: int = 3
    bias_floor_rpm: float = 25.0
    min_valid_piles: int = 4
    gauge_dimension: str = "centrifuge_rpm"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CommonModeBiasEvidence:
    """Order-invariant common-mode encoder bias telemetry for one kettle."""

    kettle_id: str
    gauge_dimension: str
    valid_pile_count: int
    reference_center_rpm: float
    active_offset_rpm: float
    median_rpm: float
    measured_bias_rpm: float
    mean_shift_rpm: float
    rpm_spread_rpm: float
    is_constant_process: bool
    sufficient_evidence: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationSwitchDecision:
    """System-driven calibration switch verdict with an audit-ready explanation."""

    should_switch: bool
    target_offset_rpm: float
    pending_consecutive_kettles: int
    pending_mean_shift_rpm: float
    reason_code: str
    explanation: str
    evidence: CommonModeBiasEvidence

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["evidence"] = self.evidence.to_dict()
        return data
