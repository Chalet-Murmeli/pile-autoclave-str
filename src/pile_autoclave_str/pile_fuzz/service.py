"""Five-mode parity fuzzer, concurrent rollback dirty-state replay, and memory bench."""

from __future__ import annotations

import dataclasses
import math
import random
import tempfile
import time
import tracemalloc
from pathlib import Path

from ..cure_weights.contracts import DecayScheduleConfig
from ..cure_weights.service import CureWeightOptimizer
from ..kettle_merge.contracts import ShardAccumulator
from ..kettle_merge.service import DeterministicKettleReducer
from ..mpa_reconcile.service import MpaReconciliationService
from ..rack_intake.contracts import IntakeFilterPolicy, PileRackSample
from ..rack_intake.service import RackIntakePipeline
from ..slurry_norm.service import SlurryNormalizer
from ..steam_judge.service import SteamQualityJudge
from ..yard_ckpt.contracts import OptimisticLockConflict
from ..yard_ckpt.service import YardCheckpointStore
from .contracts import (
    CalibrationLifecycleResult,
    FaultReplayResult,
    FiveModeParityResult,
    FuzzSuiteReport,
    MemoryBenchResult,
    MultiKettleCalibBenchResult,
)


class PileVerificationHarness:
    """Synthetic PHC curing generator and deterministic verification harness."""

    def __init__(self, seed: int = 1109) -> None:
        self._seed = int(seed)

    def generate_synthetic_kettle(
        self, pile_count: int = 48, empty_count: int = 6, future_count: int = 3,
        condensation_count: int = 2, sentinel_count: int = 1,
        base_ts: int = 1760000000, cutoff_ts: int = 1760004000,
        rpm_offset: float = 0.0, seed: int | None = None,
    ) -> list[PileRackSample]:
        """Generate realistic prestressed spun concrete pile autoclave curing samples."""
        rng = random.Random(self._seed if seed is None else seed)
        autoclaves = ("AC-01", "AC-02", "AC-03", "AC-04")
        records: list[PileRackSample] = []

        for idx in range(pile_count):
            ac_id = autoclaves[idx % len(autoclaves)]
            slot = f"R{(idx // 8) + 1:02d}-C{(idx % 8) + 1:02d}"
            wb = round(rng.uniform(0.25, 0.34), 4)
            silica = round(rng.uniform(19.0, 31.0), 3)
            rpm = round(rng.uniform(580.0, 820.0) + rpm_offset, 3)
            pressure = round(rng.uniform(0.92, 1.22), 4)
            sat_temp = 179.88 + 41.2 * math.log(pressure + 0.101325)
            soak_temp = round(sat_temp - rng.uniform(0.5, 4.0), 3)
            soak_hours = round(rng.uniform(6.5, 9.8), 3)
            mass_kg = round(rng.uniform(2100.0, 3800.0), 2)
            strength = (
                73.5 - 135.0 * (wb - 0.29) + 0.62 * (silica - 24.0)
                + 0.022 * ((rpm - rpm_offset) - 700.0) + 24.0 * (pressure - 1.05)
                + 0.42 * (soak_temp - 182.0) + 1.65 * (soak_hours - 8.0) + rng.uniform(-1.4, 1.4)
            )
            if idx < condensation_count:
                soak_temp = round(sat_temp - 26.5, 3)
                strength -= 21.0
            elif idx < condensation_count + sentinel_count:
                pressure = -999.0
            records.append(PileRackSample(
                ac_id, slot, wb, silica, rpm, pressure, soak_temp, soak_hours,
                round(max(25.0, strength), 4), mass_kg, False, base_ts + idx * 45,
            ))

        for e_idx in range(empty_count):
            records.append(PileRackSample(
                autoclaves[e_idx % len(autoclaves)], f"EMPTY-{e_idx + 1:02d}",
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, base_ts + e_idx * 30,
            ))
        for f_idx in range(future_count):
            records.append(PileRackSample(
                autoclaves[f_idx % len(autoclaves)], f"FUT-{f_idx + 1:02d}",
                0.28, 25.0, 720.0 + rpm_offset, 1.10, 184.0, 8.5, 96.0, 3100.0,
                False, cutoff_ts + 600 + f_idx * 120,
            ))
        return records

    def run_common_mode_bias_parity(
        self, pile_count: int = 36, rpm_offset: float = 120.0, seed: int | None = 7701
    ) -> dict[str, object]:
        """Verify shuffled/out-of-order batches under a common rpm bias match an unbiased full kettle.

        The unbiased full kettle is the reference. Two biased executions
        (contiguous micro-batches and shuffled arrival) are corrected with a
        calibration offset equal to the injected common-mode bias and must
        reproduce bit-identical gradients, updates and digest as the reference.
        A constant-process variant (all piles share one rpm) is checked too.
        """
        cutoff_ts = 1760004000
        store = YardCheckpointStore(":memory:")
        try:
            curve = store.get_active_curve()
            intake = RackIntakePipeline()
            normalizer = SlurryNormalizer(checkpoint_store=store)
            reducer = DeterministicKettleReducer()
            judge = SteamQualityJudge()
            optimizer = CureWeightOptimizer(DecayScheduleConfig())
            rpm_dim = 2
            offsets_clean = [0.0] * 6
            offsets_biased = [0.0] * 6
            offsets_biased[rpm_dim] = rpm_offset

            def _run(data, batch_size, shuffled_data, offsets):
                policy = IntakeFilterPolicy(
                    cutoff_ts=cutoff_ts, micro_batch_size=batch_size, pad_tail_with_empty=True
                )
                batches, _ = intake.ingest_and_slice(
                    shuffled_data, policy=policy, shard_by_autoclave=False
                )
                norm_batches = [
                    normalizer.normalize_batch(
                        b, curve=curve, feature_offsets=offsets,
                        calib_version=curve.calib_version,
                    )
                    for b in batches
                ]
                screen = judge.screen_racks(
                    [v for nb in norm_batches for v in nb.vectors], curve
                )
                merged = reducer.reduce_batches(
                    norm_batches, curve.weights, curve.bias_mpa,
                    sample_weights=screen.sample_weights,
                )
                return merged, optimizer.propose_update(curve, merged)

            clean = self.generate_synthetic_kettle(
                pile_count=pile_count, empty_count=4, future_count=2,
                condensation_count=1, sentinel_count=1, cutoff_ts=cutoff_ts, seed=seed,
            )
            biased = self.generate_synthetic_kettle(
                pile_count=pile_count, empty_count=4, future_count=2,
                condensation_count=1, sentinel_count=1, cutoff_ts=cutoff_ts,
                rpm_offset=rpm_offset, seed=seed,
            )
            rng = random.Random((self._seed if seed is None else seed) + 313)
            biased_shuffled = list(biased)
            rng.shuffle(biased_shuffled)

            ref_merged, ref_prop = _run(clean, max(1, len(clean)), clean, offsets_clean)
            micro_merged, micro_prop = _run(biased, 7, biased, offsets_biased)
            shuf_merged, shuf_prop = _run(biased, 5, biased_shuffled, offsets_biased)

            checks: dict[str, object] = {
                "reference_digest": ref_merged.canonical_digest,
                "micro_digest_match": micro_merged.canonical_digest == ref_merged.canonical_digest,
                "shuffled_digest_match": shuf_merged.canonical_digest == ref_merged.canonical_digest,
                "micro_max_grad_diff": reducer.compare_parity(ref_merged, micro_merged, tol=0.0).max_grad_diff,
                "shuffled_max_grad_diff": reducer.compare_parity(ref_merged, shuf_merged, tol=0.0).max_grad_diff,
                "micro_weight_bit_exact": all(
                    a == b for a, b in zip(ref_prop.new_weights, micro_prop.new_weights)
                ),
                "shuffled_weight_bit_exact": all(
                    a == b for a, b in zip(ref_prop.new_weights, shuf_prop.new_weights)
                ),
                "bias_bit_exact": ref_prop.new_bias_mpa == micro_prop.new_bias_mpa
                and ref_prop.new_bias_mpa == shuf_prop.new_bias_mpa,
                "rmse_bit_exact": ref_merged.rmse_mpa == micro_merged.rmse_mpa
                and ref_merged.rmse_mpa == shuf_merged.rmse_mpa,
            }
            checks["all_exact"] = all(
                bool(v) for k, v in checks.items()
                if k not in {"reference_digest", "micro_max_grad_diff", "shuffled_max_grad_diff"}
            ) and checks["micro_max_grad_diff"] == 0.0 and checks["shuffled_max_grad_diff"] == 0.0

            # Constant-process kettle: every pile reports the same rpm; after
            # offset correction the zero-variance guard must still match.
            constant = self.generate_synthetic_kettle(
                pile_count=pile_count, empty_count=4, future_count=0,
                condensation_count=0, sentinel_count=0, cutoff_ts=cutoff_ts, seed=seed,
            )
            constant = [
                dataclasses.replace(rec, centrifuge_rpm=700.0 + rpm_offset)
                if not rec.effective_empty else rec
                for rec in constant
            ]
            const_merged, const_prop = _run(constant, 6, constant, offsets_biased)
            checks["constant_process_valid_count"] = const_merged.valid_count
            checks["constant_process_finite"] = all(
                math.isfinite(x) for x in const_merged.mean_grad_w
            )
            return checks
        finally:
            store.close()

    def run_calibration_lifecycle(self) -> CalibrationLifecycleResult:
        """Exercise single-spike immunity, persistent-drift switching, and rollback restore."""
        from ..mpa_reconcile.service import MpaReconciliationService

        cutoff_ts = 1760004000
        store = YardCheckpointStore(":memory:")
        try:
            svc = MpaReconciliationService(store)
            decisions: list[dict[str, object]] = []

            def _submit(key: str, seed: int, offset: float, hold_ok: bool = False) -> dict[str, object]:
                records = self.generate_synthetic_kettle(
                    pile_count=24, empty_count=2, future_count=1,
                    condensation_count=0, sentinel_count=0,
                    cutoff_ts=cutoff_ts, rpm_offset=offset, seed=seed,
                )
                report = svc.process_kettle_submission(
                    commit_key=key, kettle_id="AC-01", records=records, cutoff_ts=cutoff_ts,
                )
                block = report.calibration_switch or {}
                decisions.append({"commit_key": key, **block})
                if not hold_ok:
                    assert report.status in {"committed", "idempotent_replay"}
                return block

            # 1) Clean baseline kettle: no drift.
            base_block = _submit("CALIB-KTL-0", seed=31001, offset=0.0)
            # 2) Single high-jump kettle: must record evidence but NOT switch.
            spike_block = _submit("CALIB-KTL-SPIKE", seed=31002, offset=180.0)
            calib_after_spike = store.get_active_calibration()
            spike_no_switch = (
                not bool(spike_block.get("switch_applied"))
                and calib_after_spike.calib_version == 1
                and str(spike_block.get("reason_code")) == "PENDING_PERSISTENT_DRIFT"
            )

            # 3) Persistent same-direction drift over confirm_kettles consecutive kettles.
            switched_version = 1
            switched_offset = 0.0
            persistent_triggered = False
            for idx in range(1, 6):
                block = _submit(f"CALIB-KTL-DRIFT-{idx}", seed=31100 + idx, offset=180.0)
                if bool(block.get("switch_applied")):
                    persistent_triggered = True
                    switched_version = int(block["active_calib_version_after"])
                    switched_offset = float(block["active_offset_rpm_after"])
                    break
            active_calib = store.get_active_calibration()

            # 4) Same-kettle caliber uniformity: every normalized batch of the
            #    last submission carries the same pinned calibration version.
            records = self.generate_synthetic_kettle(
                pile_count=24, empty_count=2, future_count=1,
                condensation_count=0, sentinel_count=0,
                cutoff_ts=cutoff_ts, rpm_offset=180.0, seed=31999,
            )
            intake = RackIntakePipeline()
            normalizer = SlurryNormalizer(checkpoint_store=store)
            pinned = store.get_active_curve()
            pinned_calib = store.get_active_calibration()
            offsets = [0.0] * 6
            offsets[2] = pinned_calib.active_offset
            batches, _ = intake.ingest_and_slice(
                records,
                policy=IntakeFilterPolicy(cutoff_ts=cutoff_ts, micro_batch_size=5),
            )
            norm_batches = [
                normalizer.normalize_batch(
                    b, curve=pinned, feature_offsets=offsets,
                    calib_version=pinned_calib.calib_version,
                    calib_revision_token=pinned_calib.revision_token,
                )
                for b in batches
            ]
            uniform = len({nb.calib_version for nb in norm_batches}) == 1 and all(
                nb.calib_revision_token == pinned_calib.revision_token for nb in norm_batches
            )

            # 5) Rollback to the baseline curve must restore its bound calibration.
            baseline_curve = store.get_curve_version(2)
            target_curve_version = baseline_curve.version if baseline_curve else 1
            rb = store.rollback_to_version(target_curve_version, reason="calib_lifecycle")
            restored = store.get_active_calibration()
            post_records = self.generate_synthetic_kettle(
                pile_count=20, empty_count=2, future_count=0,
                condensation_count=0, sentinel_count=0,
                cutoff_ts=cutoff_ts, rpm_offset=0.0, seed=32001,
            )
            post_report = svc.process_kettle_submission(
                commit_key="CALIB-KTL-POST-RB", kettle_id="AC-02",
                records=post_records, cutoff_ts=cutoff_ts,
            )
            post_snap = store.list_recent_snapshots(limit=1)[0]
            all_passed = (
                bool(base_block.get("reason_code"))
                and spike_no_switch
                and persistent_triggered
                and switched_version >= 2
                and abs(switched_offset - 180.0) < 30.0
                and uniform
                and restored.calib_version == 1
                and restored.active_offset == 0.0
                and post_snap.calib_version == restored.calib_version
                and post_report.pinned_calib_version == restored.calib_version
                and rb.calib_rollback is not None
            )
            return CalibrationLifecycleResult(
                all_passed=all_passed,
                single_spike_did_not_switch=spike_no_switch,
                persistent_drift_triggered_switch=persistent_triggered,
                switched_calib_version=switched_version,
                final_active_offset_rpm=round(active_calib.active_offset, 6),
                rollback_restored_calib_version=restored.calib_version,
                rollback_restored_offset_rpm=restored.active_offset,
                post_rollback_snapshot_calib_version=post_snap.calib_version,
                same_kettle_calib_uniform=uniform,
                decisions=tuple(decisions),
            )
        finally:
            store.close()

    def run_multi_kettle_calib_bench(self, kettle_count: int = 12, piles_per_kettle: int = 32) -> MultiKettleCalibBenchResult:
        """Stream many consecutive kettles; calibration state stays O(1) and time stays linear."""
        from ..gauge_calib.service import CalibrationSwitchPlanner
        from ..mpa_reconcile.service import MpaReconciliationService
        from ..yard_ckpt.contracts import CalibrationSwitchState, GaugeCalibrationVersion

        cutoff_ts = 1760004000
        store = YardCheckpointStore(":memory:")
        try:
            svc = MpaReconciliationService(store)
            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            tracemalloc.reset_peak()
            t0 = time.perf_counter()
            total_valid = 0
            for idx in range(max(1, int(kettle_count))):
                # Alternate clean and mildly biased kettles to exercise the hysteresis path.
                offset = 90.0 if idx % 2 == 1 else 0.0
                records = self.generate_synthetic_kettle(
                    pile_count=piles_per_kettle, empty_count=2, future_count=1,
                    condensation_count=0, sentinel_count=0,
                    cutoff_ts=cutoff_ts, rpm_offset=offset, seed=41000 + idx,
                )
                report = svc.process_kettle_submission(
                    commit_key=f"BENCH-KTL-{idx:04d}", kettle_id=f"AC-{(idx % 4) + 1:02d}",
                    records=records, cutoff_ts=cutoff_ts, micro_batch_size=8,
                )
                total_valid += report.valid_pile_count
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_b = tracemalloc.get_traced_memory()

            # Pure hysteresis planner rolling state: must stay O(1) regardless of kettle count.
            import sys

            planner = CalibrationSwitchPlanner()
            synthetic_calib = GaugeCalibrationVersion(
                calib_version=1, status="active", gauge_dimension="centrifuge_rpm",
                reference_center=700.0, active_offset=0.0, revision_token="bench",
                parent_version=None, evidence={}, created_ts=0,
            )
            from ..gauge_calib.contracts import CommonModeBiasEvidence

            tracemalloc.reset_peak()
            rolling_state = CalibrationSwitchState(0, 0.0, "", 0)
            state_size_first = sys.getsizeof(rolling_state)
            state_size_last = state_size_first
            for idx in range(max(1, int(kettle_count))):
                shift = 90.0 if idx % 2 == 1 else 0.0
                evidence = CommonModeBiasEvidence(
                    kettle_id=f"AC-{idx}", gauge_dimension="centrifuge_rpm",
                    valid_pile_count=piles_per_kettle, reference_center_rpm=700.0,
                    active_offset_rpm=0.0, median_rpm=700.0 + shift,
                    measured_bias_rpm=shift, mean_shift_rpm=shift,
                    rpm_spread_rpm=10.0, is_constant_process=False, sufficient_evidence=True,
                )
                decision = planner.decide(evidence, rolling_state)
                rolling_state = CalibrationSwitchState(
                    decision.pending_consecutive_kettles,
                    decision.pending_mean_shift_rpm,
                    evidence.kettle_id, 0,
                )
                state_size_last = sys.getsizeof(rolling_state)
            _, planner_peak_b = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            state = store.get_calib_switch_state()
            active = store.get_active_calibration()
            peak_kb = peak_b / 1024.0
            planner_peak_kb = planner_peak_b / 1024.0
            per_kettle_ms = elapsed_ms / max(1, int(kettle_count))
            kettles_per_sec = (max(1, int(kettle_count)) / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
            return MultiKettleCalibBenchResult(
                kettle_count=max(1, int(kettle_count)),
                total_valid_piles=total_valid,
                peak_memory_kb=round(peak_kb, 2),
                elapsed_ms=round(elapsed_ms, 3),
                per_kettle_ms=round(per_kettle_ms, 3),
                kettles_per_sec=round(kettles_per_sec, 2),
                bounded_ok=peak_kb < max(4096.0, piles_per_kettle * 96.0),
                final_calib_version=active.calib_version,
                final_pending_kettles=state.pending_consecutive_kettles,
                planner_peak_kb=round(planner_peak_kb, 2),
                planner_state_size_bytes=state_size_last,
                planner_state_size_ok=state_size_last == state_size_first,
            )
        finally:
            store.close()

    def run_five_mode_parity(self, pile_count: int = 44, seed: int | None = None) -> FiveModeParityResult:
        """Verify bit-exact equivalence across 5 batching, shuffling, and sharding modes."""
        cutoff_ts = 1760004000
        samples = self.generate_synthetic_kettle(
            pile_count=pile_count, empty_count=5, future_count=3,
            condensation_count=2, sentinel_count=1, cutoff_ts=cutoff_ts, seed=seed,
        )
        store = YardCheckpointStore(":memory:")
        try:
            curve = store.get_active_curve()
            intake = RackIntakePipeline()
            normalizer = SlurryNormalizer(checkpoint_store=store)
            reducer = DeterministicKettleReducer()
            optimizer = CureWeightOptimizer(DecayScheduleConfig())
            judge = SteamQualityJudge()

            rng = random.Random((self._seed if seed is None else seed) + 77)
            shuffled = list(samples)
            rng.shuffle(shuffled)
            shuffled.append(intake.build_empty_pad("AC-04", 999, cutoff_ts - 10))

            mode_specs = (
                ("single_pile", samples, 1, False, False),
                ("micro_batch", samples, 7, True, False),
                ("full_kettle", samples, max(1, len(samples)), False, False),
                ("shuffled_arrival", shuffled, 5, True, False),
                ("rack_sharded", shuffled, 4, False, True),
            )
            results = {}
            for name, data, bsize, pad_tail, sharded in mode_specs:
                policy = IntakeFilterPolicy(cutoff_ts=cutoff_ts, micro_batch_size=bsize, pad_tail_with_empty=pad_tail)
                batches, _ = intake.ingest_and_slice(data, policy=policy, shard_by_autoclave=sharded)
                norm_batches = [normalizer.normalize_batch(b, curve=curve) for b in batches]
                screen = judge.screen_racks([v for nb in norm_batches for v in nb.vectors], curve)
                reduce_fn = reducer.reduce_sharded_by_autoclave if sharded else reducer.reduce_batches
                merged = reduce_fn(norm_batches, curve.weights, curve.bias_mpa, sample_weights=screen.sample_weights)
                results[name] = (merged, optimizer.propose_update(curve, merged))

            ref_merged, ref_prop = results["full_kettle"]
            max_grad = max_weight = max_bias = max_rmse = 0.0
            all_exact = True
            for merged, prop in results.values():
                parity = reducer.compare_parity(ref_merged, merged, tol=0.0)
                max_grad = max(max_grad, parity.max_grad_diff, parity.bias_grad_diff)
                max_rmse = max(max_rmse, parity.rmse_diff)
                w_diff = max(abs(a - b) for a, b in zip(ref_prop.new_weights, prop.new_weights))
                b_diff = abs(ref_prop.new_bias_mpa - prop.new_bias_mpa)
                max_weight = max(max_weight, w_diff)
                max_bias = max(max_bias, b_diff)
                if not parity.is_exact or w_diff > 0.0 or b_diff > 0.0:
                    all_exact = False

            return FiveModeParityResult(
                all_exact, tuple(s[0] for s in mode_specs), ref_merged.valid_count,
                ref_merged.empty_count, max_grad, max_weight, max_bias, max_rmse,
                ref_merged.canonical_digest, round(ref_merged.rmse_mpa, 6),
            )
        finally:
            store.close()

    def run_fault_replay(self, db_path: str | Path | None = None) -> FaultReplayResult:
        """Replay optimistic lock race, idempotent commit, kettle hold, and rollback quarantine."""
        tmp_ctx = tempfile.TemporaryDirectory() if db_path is None else None
        resolved_db = Path(tmp_ctx.name) / "fault_replay.sqlite3" if tmp_ctx else Path(db_path)  # type: ignore[arg-type]
        store = YardCheckpointStore(resolved_db)
        try:
            svc = MpaReconciliationService(store)
            cutoff_ts = 1760004000
            clean_a = self.generate_synthetic_kettle(24, 3, 2, 0, 0, cutoff_ts=cutoff_ts, seed=11091)
            clean_b = self.generate_synthetic_kettle(24, 2, 1, 0, 0, cutoff_ts=cutoff_ts, seed=11092)
            pinned_v1 = store.get_active_curve()
            rep_a = svc.process_kettle_submission(
                commit_key="REPLAY-KTL-01", kettle_id="AC-01", records=clean_a, cutoff_ts=cutoff_ts,
                expected_version=pinned_v1.version, expected_revision_token=pinned_v1.revision_token,
            )

            optimistic_rejected = False
            try:
                svc.process_kettle_submission(
                    commit_key="REPLAY-KTL-RACE", kettle_id="AC-02", records=clean_b, cutoff_ts=cutoff_ts,
                    expected_version=pinned_v1.version, expected_revision_token=pinned_v1.revision_token,
                )
            except OptimisticLockConflict:
                optimistic_rejected = True

            replay_a = svc.process_kettle_submission(
                commit_key="REPLAY-KTL-01", kettle_id="AC-01", records=clean_a, cutoff_ts=cutoff_ts,
            )
            idempotent_ok = replay_a.was_replay and replay_a.curve_version == rep_a.curve_version

            anomalous = self.generate_synthetic_kettle(20, 2, 0, 12, 2, cutoff_ts=cutoff_ts, seed=11093)
            held_rep = svc.process_kettle_submission(
                commit_key="REPLAY-KTL-HOLD", kettle_id="AC-03", records=anomalous, cutoff_ts=cutoff_ts,
            )
            anomalous_held = held_rep.status == "held" and held_rep.gate_action == "HOLD"

            svc.process_kettle_submission(
                commit_key="REPLAY-KTL-TO-ROLLBACK", kettle_id="AC-02", records=clean_b, cutoff_ts=cutoff_ts,
            )
            rb = store.rollback_to_version(target_version=rep_a.curve_version, reason="steam_fault_replay")

            clean_c = self.generate_synthetic_kettle(24, 2, 0, 0, 0, cutoff_ts=cutoff_ts, seed=11094)
            post_rb = svc.process_kettle_submission(
                commit_key="REPLAY-KTL-POST-RB", kettle_id="AC-04", records=clean_c, cutoff_ts=cutoff_ts,
            )
            active_final = store.get_active_curve()
            q_ok = all(
                (cv := store.get_curve_version(v)) is not None and cv.status == "quarantined"
                for v in rb.quarantined_versions
            )
            all_passed = (
                optimistic_rejected and idempotent_ok and anomalous_held and bool(rb.quarantined_versions)
                and q_ok and post_rb.status == "committed" and active_final.parent_version == rep_a.curve_version
            )
            return FaultReplayResult(
                all_passed, optimistic_rejected, idempotent_ok, anomalous_held,
                rb.quarantined_versions, post_rb.curve_version, active_final.version,
            )
        finally:
            store.close()
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    def run_memory_bench(self, items: int = 600, batches: int = 30) -> MemoryBenchResult:
        """Stream items across batches in bounded O(1) accumulator memory under tracemalloc."""
        total_items = max(1, int(items))
        per_batch = max(1, (total_items + max(1, int(batches)) - 1) // max(1, int(batches)))
        store = YardCheckpointStore(":memory:")
        try:
            curve = store.get_active_curve()
            intake, normalizer, reducer = RackIntakePipeline(), SlurryNormalizer(store), DeterministicKettleReducer()
            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            tracemalloc.reset_peak()
            t0 = time.perf_counter()

            acc = ShardAccumulator.zero(len(curve.weights))
            emitted = b_idx = 0
            while emitted < total_items:
                chunk_size = min(per_batch, total_items - emitted)
                chunk = self.generate_synthetic_kettle(
                    chunk_size, 2, 0, 0, 0, base_ts=1760000000 + b_idx * 5000,
                    cutoff_ts=1769999999, seed=self._seed + b_idx,
                )
                mbs, _ = intake.ingest_and_slice(chunk, policy=IntakeFilterPolicy(micro_batch_size=chunk_size + 2))
                for mb in mbs:
                    nb = normalizer.normalize_batch(mb, curve=curve)
                    acc = reducer.merge_two(acc, reducer.accumulate_batch(nb, curve.weights, curve.bias_mpa))
                emitted += chunk_size
                b_idx += 1

            merged = reducer.finalize(acc)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            cur_b, peak_b = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            peak_kb = peak_b / 1024.0
            throughput = (merged.valid_count / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
            return MemoryBenchResult(
                total_items, b_idx, merged.valid_count, merged.empty_count,
                round(elapsed_ms, 3), round(throughput, 2), round(peak_kb, 2),
                round(cur_b / 1024.0, 2), peak_kb < max(2048.0, per_batch * 64.0), round(merged.rmse_mpa, 6),
            )
        finally:
            store.close()

    def run_full_verification(self, items: int = 300, batches: int = 15) -> FuzzSuiteReport:
        """Execute parity, fault-replay, and streaming memory benchmarks together."""
        return FuzzSuiteReport(
            self.run_five_mode_parity(),
            self.run_fault_replay(),
            self.run_memory_bench(items=items, batches=batches),
        )
