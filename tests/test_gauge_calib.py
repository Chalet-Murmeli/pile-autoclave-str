"""Unit tests for encoder common-mode bias detection and hysteresis calibration policy."""

from __future__ import annotations

import unittest
from dataclasses import replace

from pile_autoclave_str.gauge_calib import (
    CalibrationSwitchPlanner,
    CalibrationSwitchPolicy,
    EncoderBiasDetector,
    EncoderBiasRule,
)
from pile_autoclave_str.pile_fuzz import PileVerificationHarness
from pile_autoclave_str.yard_ckpt import GaugeCalibrationVersion


def _calib(offset: float = 0.0, version: int = 1) -> GaugeCalibrationVersion:
    return GaugeCalibrationVersion(
        calib_version=version,
        status="active",
        gauge_dimension="centrifuge_rpm",
        reference_center=700.0,
        active_offset=offset,
        revision_token=f"tok-{version}",
        parent_version=None,
        evidence={},
        created_ts=0,
    )


class TestEncoderBiasDetector(unittest.TestCase):
    def setUp(self) -> None:
        self.harness = PileVerificationHarness(seed=7701)
        self.detector = EncoderBiasDetector(EncoderBiasRule())

    def test_common_mode_bias_recovered_independent_of_rpm_spread(self) -> None:
        clean = self.harness.generate_synthetic_kettle(
            pile_count=24, empty_count=2, future_count=0,
            condensation_count=0, sentinel_count=0, seed=11,
        )
        shifted = self.harness.generate_synthetic_kettle(
            pile_count=24, empty_count=2, future_count=0,
            condensation_count=0, sentinel_count=0, rpm_offset=150.0, seed=11,
        )
        ev_clean = self.detector.measure_common_mode_bias(clean, _calib(), "AC-01")
        ev_shift = self.detector.measure_common_mode_bias(shifted, _calib(), "AC-01")
        # The injected common-mode offset is the difference between shifted and clean medians.
        self.assertAlmostEqual(
            ev_shift.median_rpm - ev_clean.median_rpm, 150.0, places=6
        )
        self.assertAlmostEqual(
            ev_shift.measured_bias_rpm - ev_clean.measured_bias_rpm, 150.0, places=6
        )
        # Relative rpm spread must be preserved: only the common mode moves.
        self.assertAlmostEqual(ev_clean.rpm_spread_rpm, ev_shift.rpm_spread_rpm, places=6)
        self.assertTrue(ev_shift.sufficient_evidence)

    def test_order_invariance_of_median_bias(self) -> None:
        samples = self.harness.generate_synthetic_kettle(
            pile_count=20, empty_count=0, future_count=0,
            condensation_count=0, sentinel_count=0, rpm_offset=80.0, seed=12,
        )
        ev_a = self.detector.measure_common_mode_bias(samples, _calib(), "AC-01")
        ev_b = self.detector.measure_common_mode_bias(list(reversed(samples)), _calib(), "AC-01")
        self.assertEqual(ev_a.median_rpm, ev_b.median_rpm)
        self.assertEqual(ev_a.measured_bias_rpm, ev_b.measured_bias_rpm)

    def test_constant_process_is_flagged_and_still_measured(self) -> None:
        samples = self.harness.generate_synthetic_kettle(
            pile_count=16, empty_count=0, future_count=0,
            condensation_count=0, sentinel_count=0, seed=13,
        )
        samples = [
            replace(rec, centrifuge_rpm=760.0) if not rec.effective_empty else rec
            for rec in samples
        ]
        ev = self.detector.measure_common_mode_bias(samples, _calib(), "AC-01")
        self.assertTrue(ev.is_constant_process)
        self.assertAlmostEqual(ev.measured_bias_rpm, 60.0, places=6)

    def test_insufficient_evidence_below_min_piles(self) -> None:
        samples = self.harness.generate_synthetic_kettle(
            pile_count=2, empty_count=0, future_count=0,
            condensation_count=0, sentinel_count=0, rpm_offset=200.0, seed=14,
        )
        ev = self.detector.measure_common_mode_bias(samples, _calib(), "AC-01")
        self.assertFalse(ev.sufficient_evidence)

    def test_partially_rebased_calibration_measures_residual_bias(self) -> None:
        shifted = self.harness.generate_synthetic_kettle(
            pile_count=20, empty_count=0, future_count=0,
            condensation_count=0, sentinel_count=0, rpm_offset=180.0, seed=15,
        )
        baseline = self.harness.generate_synthetic_kettle(
            pile_count=20, empty_count=0, future_count=0,
            condensation_count=0, sentinel_count=0, seed=15,
        )
        ev_zero = self.detector.measure_common_mode_bias(baseline, _calib(offset=0.0), "AC-01")
        ev_rebased = self.detector.measure_common_mode_bias(shifted, _calib(offset=100.0, version=2), "AC-01")
        # Residual bias after rebasing by 100 must be (full shift bias) minus 100.
        self.assertAlmostEqual(
            ev_rebased.measured_bias_rpm - (ev_zero.measured_bias_rpm + 80.0), 0.0, delta=2.0
        )


class TestCalibrationSwitchPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = CalibrationSwitchPolicy(confirm_kettles=3, bias_floor_rpm=25.0)
        self.planner = CalibrationSwitchPlanner(self.policy)
        self.calib = _calib()

    def _evidence(self, shift: float, kettle: str, constant: bool = False, count: int = 20):
        from pile_autoclave_str.gauge_calib import CommonModeBiasEvidence

        return CommonModeBiasEvidence(
            kettle_id=kettle,
            gauge_dimension="centrifuge_rpm",
            valid_pile_count=count,
            reference_center_rpm=700.0,
            active_offset_rpm=self.calib.active_offset,
            median_rpm=700.0 + shift,
            measured_bias_rpm=shift,
            mean_shift_rpm=shift,
            rpm_spread_rpm=5.0 if constant else 120.0,
            is_constant_process=constant,
            sufficient_evidence=count >= self.policy.min_valid_piles,
        )

    def test_single_spike_records_but_never_switches(self) -> None:
        from pile_autoclave_str.yard_ckpt import CalibrationSwitchState

        state = CalibrationSwitchState(0, 0.0, "", 0)
        decision = self.planner.decide(self._evidence(180.0, "K1"), state)
        self.assertFalse(decision.should_switch)
        self.assertEqual(decision.reason_code, "PENDING_PERSISTENT_DRIFT")
        self.assertEqual(decision.pending_consecutive_kettles, 1)

    def test_dead_zone_clears_pending_drift(self) -> None:
        from pile_autoclave_str.yard_ckpt import CalibrationSwitchState

        state = CalibrationSwitchState(2, 90.0, "K2", 0)
        decision = self.planner.decide(self._evidence(5.0, "K3"), state)
        self.assertFalse(decision.should_switch)
        self.assertEqual(decision.reason_code, "WITHIN_DEAD_ZONE")
        self.assertEqual(decision.pending_consecutive_kettles, 0)

    def test_opposite_direction_resets_streak(self) -> None:
        from pile_autoclave_str.yard_ckpt import CalibrationSwitchState

        state = CalibrationSwitchState(2, 90.0, "K2", 0)
        decision = self.planner.decide(self._evidence(-90.0, "K3"), state)
        self.assertFalse(decision.should_switch)
        self.assertEqual(decision.pending_consecutive_kettles, 1)
        self.assertAlmostEqual(decision.pending_mean_shift_rpm, -90.0)

    def test_persistent_same_direction_drift_switches_after_confirm_kettles(self) -> None:
        from pile_autoclave_str.yard_ckpt import CalibrationSwitchState

        state = CalibrationSwitchState(0, 0.0, "", 0)
        for idx, kettle in enumerate(("K1", "K2", "K3")):
            decision = self.planner.decide(self._evidence(90.0, kettle), state)
            state = CalibrationSwitchState(
                decision.pending_consecutive_kettles,
                decision.pending_mean_shift_rpm,
                kettle, 0,
            )
            if idx < 2:
                self.assertFalse(decision.should_switch)
        self.assertTrue(decision.should_switch)
        self.assertEqual(decision.reason_code, "PERSISTENT_BIAS_REBASE")
        self.assertAlmostEqual(decision.target_offset_rpm, 90.0, places=4)

    def test_constant_process_drift_also_confirms_switch(self) -> None:
        from pile_autoclave_str.yard_ckpt import CalibrationSwitchState

        state = CalibrationSwitchState(0, 0.0, "", 0)
        decision = None
        for kettle in ("K1", "K2", "K3"):
            decision = self.planner.decide(
                self._evidence(40.0, kettle, constant=True), state
            )
            state = CalibrationSwitchState(
                decision.pending_consecutive_kettles,
                decision.pending_mean_shift_rpm,
                kettle, 0,
            )
        self.assertTrue(decision.should_switch)
        self.assertIn("constant-process", decision.explanation)


if __name__ == "__main__":
    unittest.main()
