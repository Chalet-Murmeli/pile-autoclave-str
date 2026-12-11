"""Encoder common-mode bias detection and hysteresis gauge calibration switching."""

from .contracts import (
    CalibrationSwitchDecision,
    CalibrationSwitchPolicy,
    CommonModeBiasEvidence,
    EncoderBiasRule,
)
from .service import CalibrationSwitchPlanner, EncoderBiasDetector

__all__ = [
    "CalibrationSwitchDecision",
    "CalibrationSwitchPlanner",
    "CalibrationSwitchPolicy",
    "CommonModeBiasEvidence",
    "EncoderBiasDetector",
    "EncoderBiasRule",
]
