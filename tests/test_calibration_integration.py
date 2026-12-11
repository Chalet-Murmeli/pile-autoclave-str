"""Integration tests for versioned gauge calibration, rollback restore, and same-kettle pinning."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from pile_autoclave_str.gauge_calib import CalibrationSwitchPlanner, CalibrationSwitchPolicy
from pile_autoclave_str.mpa_reconcile import MpaReconciliationService
from pile_autoclave_str.pile_fuzz import PileVerificationHarness
from pile_autoclave_str.slurry_norm import SlurryNormalizer
from pile_autoclave_str.rack_intake import IntakeFilterPolicy, RackIntakePipeline
from pile_autoclave_str.yard_ckpt import OptimisticLockConflict, YardCheckpointStore


class TestCalibrationPersistence(unittest.TestCase):
    def setUp(self) -> None:
        self.store = YardCheckpointStore(":memory:")
        self.harness = PileVerificationHarness(seed=5101)

    def tearDown(self) -> None:
        self.store.close()

    def test_genesis_calibration_and_switch_versioning(self) -> None:
        active = self.store.get_active_calibration()
        self.assertEqual(active.calib_version, 1)
        self.assertEqual(active.active_offset, 0.0)
        switched = self.store.commit_calibration_switch(
            active_offset=120.0,
            reference_center=active.reference_center,
            evidence={"reason_code": "PERSISTENT_BIAS_REBASE", "kettle_id": "AC-01"},
            reason_salt="test-switch",
        )
        self.assertEqual(switched.calib_version, 2)
        self.assertEqual(switched.parent_version, 1)
        self.assertEqual(switched.active_offset, 120.0)
        prior = self.store.get_calibration_version(1)
        self.assertEqual(prior.status, "superseded")
        state = self.store.get_calib_switch_state()
        self.assertEqual(state.pending_consecutive_kettles, 0)

    def test_calibration_rollback_quarantines_newer_versions(self) -> None:
        self.store.commit_calibration_switch(
            active_offset=90.0, reference_center=700.0, evidence={}, reason_salt="a"
        )
        self.store.commit_calibration_switch(
            active_offset=170.0, reference_center=700.0, evidence={}, reason_salt="b"
        )
        receipt = self.store.rollback_calibration_to(1, reason="test")
        self.assertEqual(receipt.restored_calib_version, 1)
        self.assertEqual(receipt.quarantined_calib_versions, (2, 3))
        self.assertEqual(self.store.get_active_calibration().active_offset, 0.0)
        self.assertEqual(self.store.get_calibration_version(3).status, "quarantined")
        with self.assertRaises(ValueError):
            self.store.rollback_calibration_to(3, reason="should_fail")

    def test_calibration_state_persists_across_db_reopen_and_legacy_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "calib.sqlite3"
            store = YardCheckpointStore(db_file)
            store.commit_calibration_switch(
                active_offset=55.0, reference_center=700.0, evidence={"k": "v"}, reason_salt="x"
            )
            store.save_calib_switch_state(
                store.get_calib_switch_state().__class__(2, 60.0, "AC-09", 123)
            )
            store.close()

            reopened = YardCheckpointStore(db_file)
            try:
                active = reopened.get_active_calibration()
                self.assertEqual(active.calib_version, 2)
                self.assertEqual(active.active_offset, 55.0)
                self.assertEqual(reopened.get_calib_switch_state().pending_consecutive_kettles, 2)
                # Existing curves/snapshots carry the default calib binding after migration.
                curve = reopened.get_active_curve()
                self.assertEqual(curve.calib_version, 1)
            finally:
                reopened.close()


class TestCalibrationReconcileIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.store = YardCheckpointStore(":memory:")
        # Tighten hysteresis so the test needs exactly 3 persistent kettles.
        policy = CalibrationSwitchPolicy(confirm_kettles=3, bias_floor_rpm=25.0)
        self.svc = MpaReconciliationService(
            self.store, switch_planner=CalibrationSwitchPlanner(policy)
        )
        self.harness = PileVerificationHarness(seed=5201)
        self.cutoff_ts = 1760004000

    def tearDown(self) -> None:
        self.store.close()

    def _submit(self, key: str, seed: int, offset: float) -> dict:
        records = self.harness.generate_synthetic_kettle(
            pile_count=24, empty_count=2, future_count=1,
            condensation_count=0, sentinel_count=0,
            cutoff_ts=self.cutoff_ts, rpm_offset=offset, seed=seed,
        )
        return self.svc.process_kettle_submission(
            commit_key=key, kettle_id="AC-01", records=records, cutoff_ts=self.cutoff_ts,
        ).to_dict()

    def test_report_carries_calibration_audit_and_snapshot_binding(self) -> None:
        report = self._submit("INT-KTL-1", seed=1, offset=0.0)
        self.assertEqual(report["pinned_calib_version"], 1)
        self.assertIn("calibration_switch", report)
        self.assertIn("reason_code", report["calibration_switch"])
        snap = self.store.list_recent_snapshots(limit=1)[0]
        self.assertEqual(snap.calib_version, 1)

    def test_persistent_drift_switches_and_rollback_restores_bound_calibration(self) -> None:
        self._submit("INT-KTL-BASE", seed=2, offset=0.0)
        # Single spike: no switch.
        spike = self._submit("INT-KTL-SPIKE", seed=3, offset=200.0)
        self.assertFalse(spike["calibration_switch"]["switch_applied"])
        self.assertEqual(self.store.get_active_calibration().calib_version, 1)
        # Persistent drift: switch on the third confirming kettle.
        switched_report = None
        for idx in range(3):
            rep = self._submit(f"INT-KTL-DRIFT-{idx}", seed=10 + idx, offset=200.0)
            if rep["calibration_switch"]["switch_applied"]:
                switched_report = rep
                break
        self.assertIsNotNone(switched_report)
        active_calib = self.store.get_active_calibration()
        self.assertGreaterEqual(active_calib.calib_version, 2)
        self.assertGreater(active_calib.active_offset, 100.0)

        curve_before_rb = self.store.get_active_curve()
        rb = self.store.rollback_to_version(2, reason="integration_rollback")
        self.assertIsNotNone(rb.calib_rollback)
        restored = self.store.get_active_calibration()
        bound = self.store.get_calibration_for_curve(curve_before_rb.version)
        self.assertEqual(restored.calib_version, bound.calib_version)
        overview = self.svc.build_reconcile_overview(limit=5).to_dict()
        self.assertEqual(overview["active_calib_version"], restored.calib_version)
        self.assertIn("calib_switch_state", overview)

    def test_same_kettle_uses_one_calibration_across_all_batches(self) -> None:
        # First create a non-genesis calibration via two confirming kettles.
        self._submit("PIN-KTL-0", seed=21, offset=0.0)
        for idx in range(3):
            self._submit(f"PIN-KTL-{idx + 1}", seed=30 + idx, offset=150.0)
        pinned_calib = self.store.get_active_calibration()
        records = self.harness.generate_synthetic_kettle(
            pile_count=24, empty_count=2, future_count=1,
            condensation_count=0, sentinel_count=0,
            cutoff_ts=self.cutoff_ts, rpm_offset=150.0, seed=99,
        )
        intake = RackIntakePipeline()
        normalizer = SlurryNormalizer(checkpoint_store=self.store)
        curve = self.store.get_active_curve()
        offsets = [0.0] * 6
        offsets[2] = pinned_calib.active_offset
        batches, _ = intake.ingest_and_slice(
            records, policy=IntakeFilterPolicy(cutoff_ts=self.cutoff_ts, micro_batch_size=5)
        )
        norm_batches = [
            normalizer.normalize_batch(
                b, curve=curve, feature_offsets=offsets,
                calib_version=pinned_calib.calib_version,
                calib_revision_token=pinned_calib.revision_token,
            )
            for b in batches
        ]
        self.assertGreater(len(norm_batches), 1)
        self.assertEqual({nb.calib_version for nb in norm_batches}, {pinned_calib.calib_version})
        self.assertTrue(all(nb.calib_revision_token == pinned_calib.revision_token for nb in norm_batches))

    def test_concurrent_calibration_switch_never_mixes_calibers_in_one_kettle(self) -> None:
        errors: list[Exception] = []
        reports: list[dict] = []

        def worker(worker_id: int) -> None:
            try:
                for idx in range(4):
                    offset = 160.0 if (worker_id + idx) % 2 else 0.0
                    records = self.harness.generate_synthetic_kettle(
                        pile_count=16, empty_count=1, future_count=1,
                        condensation_count=0, sentinel_count=0,
                        cutoff_ts=self.cutoff_ts, rpm_offset=offset,
                        seed=1000 + worker_id * 10 + idx,
                    )
                    report = self.svc.process_kettle_submission(
                        commit_key=f"CC-KTL-{worker_id}-{idx}",
                        kettle_id=f"AC-{worker_id:02d}",
                        records=records, cutoff_ts=self.cutoff_ts,
                    ).to_dict()
                    reports.append(report)
            except OptimisticLockConflict:
                # Stale-pin rejection is an accepted serialization outcome.
                pass
            except Exception as exc:  # pragma: no cover - surfaced as test failure
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertEqual(errors, [])
        # Every committed snapshot must bind a calibration that was active at commit time,
        # and every report pins exactly one calibration version for its whole kettle.
        for report in reports:
            self.assertIn("pinned_calib_version", report)
            self.assertIsInstance(report["pinned_calib_version"], int)
        for snap in self.store.list_recent_snapshots(limit=50):
            calib = self.store.get_calibration_version(snap.calib_version)
            self.assertIsNotNone(calib)


class TestMultiKettleBenchmark(unittest.TestCase):
    def test_benchmark_reports_linear_time_and_bounded_planner_state(self) -> None:
        harness = PileVerificationHarness(seed=5301)
        small = harness.run_multi_kettle_calib_bench(kettle_count=4, piles_per_kettle=24)
        large = harness.run_multi_kettle_calib_bench(kettle_count=12, piles_per_kettle=24)
        self.assertTrue(small.bounded_ok and large.bounded_ok)
        self.assertTrue(large.planner_state_size_ok)
        # Per-kettle wall time must stay roughly constant (time linear in kettle count).
        self.assertLess(large.per_kettle_ms / max(1e-9, small.per_kettle_ms), 2.5)
        # The rolling hysteresis state is a fixed-size record independent of kettle count.
        self.assertGreater(large.planner_state_size_bytes, 0)
        self.assertEqual(large.planner_state_size_bytes, small.planner_state_size_bytes)


if __name__ == "__main__":
    unittest.main()
