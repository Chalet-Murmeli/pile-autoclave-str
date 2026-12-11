"""Common-mode encoder bias detection and hysteresis-driven calibration switch policy."""

from __future__ import annotations

from typing import Sequence

from ..rack_intake.contracts import FEATURE_NAMES, PileRackSample
from ..yard_ckpt.contracts import CalibrationSwitchState, GaugeCalibrationVersion
from .contracts import (
    CalibrationSwitchDecision,
    CalibrationSwitchPolicy,
    CommonModeBiasEvidence,
    EncoderBiasRule,
)


def _exact_median(sorted_values: Sequence[float]) -> float:
    n = len(sorted_values)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return float(sorted_values[mid])
    return 0.5 * (float(sorted_values[mid - 1]) + float(sorted_values[mid]))


class EncoderBiasDetector:
    """Detects a common-mode (additive) centrifuge rpm encoder offset per kettle.

    Every active pile reads high by roughly the same additive amount while
    relative rpm differences between piles stay unchanged. A robust median over
    the full kettle is therefore independent of batching boundaries and arrival
    order, which preserves the five-mode numerical parity guarantees.
    """

    def __init__(
        self,
        rule: EncoderBiasRule | None = None,
        sentinel_predicate=None,
    ) -> None:
        self._rule = rule or EncoderBiasRule()
        self._sentinel_predicate = sentinel_predicate
        self._dim_index = FEATURE_NAMES.index(self._rule.gauge_dimension)

    @property
    def rule(self) -> EncoderBiasRule:
        return self._rule

    def collect_rpm_readings(self, samples: Sequence[PileRackSample]) -> list[float]:
        """Gather finite, non-sentinel, non-empty rpm readings in canonical order."""
        readings: list[float] = []
        for sample in sorted(
            (rec for rec in samples if not rec.effective_empty),
            key=lambda r: r.canonical_key,
        ):
            value = float(sample.raw_feature_tuple()[self._dim_index])
            if value != value or value in (float("inf"), float("-inf")):
                continue
            if self._sentinel_predicate is not None and self._sentinel_predicate(
                self._rule.gauge_dimension, value
            ):
                continue
            readings.append(value)
        return readings

    def measure_common_mode_bias(
        self,
        samples: Sequence[PileRackSample],
        calibration: GaugeCalibrationVersion,
        kettle_id: str,
    ) -> CommonModeBiasEvidence:
        """Estimate the residual common-mode encoder bias against a pinned calibration."""
        readings = self.collect_rpm_readings(samples)
        count = len(readings)
        sufficient = count >= self._rule.min_valid_piles
        if not readings:
            return CommonModeBiasEvidence(
                kettle_id=kettle_id,
                gauge_dimension=self._rule.gauge_dimension,
                valid_pile_count=0,
                reference_center_rpm=calibration.reference_center,
                active_offset_rpm=calibration.active_offset,
                median_rpm=0.0,
                measured_bias_rpm=0.0,
                mean_shift_rpm=0.0,
                rpm_spread_rpm=0.0,
                is_constant_process=True,
                sufficient_evidence=False,
            )

        ordered = sorted(readings)
        median_rpm = _exact_median(ordered)
        measured_bias = median_rpm - (calibration.reference_center + calibration.active_offset)
        # Mean shift against the current reference center mirrors the median bias
        # but uses the arithmetic mean for the rolling hysteresis accumulator.
        mean_rpm = sum(ordered) / count
        mean_shift = mean_rpm - (calibration.reference_center + calibration.active_offset)
        spread = ordered[-1] - ordered[0]
        constant_process = spread < self._rule.process_variation_floor_rpm
        return CommonModeBiasEvidence(
            kettle_id=kettle_id,
            gauge_dimension=self._rule.gauge_dimension,
            valid_pile_count=count,
            reference_center_rpm=calibration.reference_center,
            active_offset_rpm=calibration.active_offset,
            median_rpm=round(median_rpm, 6),
            measured_bias_rpm=round(measured_bias, 6),
            mean_shift_rpm=round(mean_shift, 6),
            rpm_spread_rpm=round(spread, 6),
            is_constant_process=constant_process,
            sufficient_evidence=sufficient,
        )


class CalibrationSwitchPlanner:
    """Stateful hysteresis planner: switches only on persistent, same-direction drift."""

    def __init__(self, policy: CalibrationSwitchPolicy | None = None) -> None:
        self._policy = policy or CalibrationSwitchPolicy()

    @property
    def policy(self) -> CalibrationSwitchPolicy:
        return self._policy

    def decide(
        self,
        evidence: CommonModeBiasEvidence,
        state: CalibrationSwitchState,
    ) -> CalibrationSwitchDecision:
        """Advance the bounded rolling state and decide whether to rebase the offset."""
        floor = self._policy.bias_floor_rpm
        confirm = self._policy.confirm_kettles
        shift = evidence.mean_shift_rpm

        if not evidence.sufficient_evidence:
            return CalibrationSwitchDecision(
                should_switch=False,
                target_offset_rpm=evidence.active_offset_rpm,
                pending_consecutive_kettles=state.pending_consecutive_kettles,
                pending_mean_shift_rpm=state.pending_mean_shift_rpm,
                reason_code="INSUFFICIENT_EVIDENCE",
                explanation=(
                    f"kettle={evidence.kettle_id} only has {evidence.valid_pile_count} valid rpm "
                    f"readings (< {self._policy.min_valid_piles}); calibration retained"
                ),
                evidence=evidence,
            )

        if abs(shift) < floor:
            return CalibrationSwitchDecision(
                should_switch=False,
                target_offset_rpm=evidence.active_offset_rpm,
                pending_consecutive_kettles=0,
                pending_mean_shift_rpm=0.0,
                reason_code="WITHIN_DEAD_ZONE",
                explanation=(
                    f"kettle={evidence.kettle_id} common-mode shift {shift:+.3f} rpm within "
                    f"+/-{floor:.1f} rpm dead zone; pending drift cleared"
                ),
                evidence=evidence,
            )

        same_direction = (
            state.pending_consecutive_kettles > 0 and (shift * state.pending_mean_shift_rpm > 0.0)
        )
        streak = state.pending_consecutive_kettles + 1 if same_direction else 1
        if same_direction:
            accumulated = (
                state.pending_mean_shift_rpm * state.pending_consecutive_kettles + shift
            ) / streak
        else:
            accumulated = shift

        constant_note = "constant-process" if evidence.is_constant_process else "variable-process"
        if streak < confirm:
            return CalibrationSwitchDecision(
                should_switch=False,
                target_offset_rpm=evidence.active_offset_rpm,
                pending_consecutive_kettles=streak,
                pending_mean_shift_rpm=round(accumulated, 6),
                reason_code="PENDING_PERSISTENT_DRIFT",
                explanation=(
                    f"kettle={evidence.kettle_id} {constant_note} shift {shift:+.3f} rpm; "
                    f"{streak}/{confirm} consecutive same-direction kettles observed, "
                    "single-kettle jumps do not trigger a switch"
                ),
                evidence=evidence,
            )

        target_offset = round(evidence.active_offset_rpm + accumulated, 6)
        return CalibrationSwitchDecision(
            should_switch=True,
            target_offset_rpm=target_offset,
            pending_consecutive_kettles=0,
            pending_mean_shift_rpm=0.0,
            reason_code="PERSISTENT_BIAS_REBASE",
            explanation=(
                f"kettle={evidence.kettle_id} {constant_note} drift confirmed over {confirm} "
                f"consecutive kettles (mean shift {accumulated:+.3f} rpm); calibration offset "
                f"rebased {evidence.active_offset_rpm:+.3f} -> {target_offset:+.3f} rpm"
            ),
            evidence=evidence,
        )
