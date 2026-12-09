import math
import unittest

from adc011.vector_training import (
    VectorSample,
    VectorState,
    VectorStats,
    advance,
    clip_global_norm,
    evaluate,
)
from adc011.clip_training import (
    OPPOSING_MAX_NORM,
    ClipStepCoordinator,
    StepFenceError,
    clip_step_digest,
    compare_clip_policies,
    evaluate_vector_partition,
    global_clip_step,
    opposing_gradient_samples,
    verify_commit_alignment,
)


def rich_samples(count=24, dims=4):
    """Deterministic multi-parameter data with gradients large enough to clip."""
    return tuple(
        VectorSample(
            f"rich-{i}",
            tuple(tuple(((i + token + dim) % 11) / 5.0 - 1.0 for dim in range(dims))
                  for token in range(4)),
            tuple(float((i + token) % 9) * 4.0 - 16.0 for token in range(4)),
            tuple(token % 4 != 0 for token in range(4)),
        )
        for i in range(count)
    )


class ClipMathTests(unittest.TestCase):
    def test_global_norm_scale_and_zero(self):
        clipped, info = clip_global_norm((3.0, 4.0), 5.0)
        self.assertEqual(info.norm, 5.0)
        self.assertEqual(info.scale, 1.0)
        self.assertEqual(clipped, (3.0, 4.0))

        clipped, info = clip_global_norm((3.0, 4.0), 2.5)
        self.assertAlmostEqual(info.norm, 5.0)
        self.assertAlmostEqual(info.scale, 0.5)
        self.assertAlmostEqual(clipped[0], 1.5)
        self.assertAlmostEqual(clipped[1], 2.0)

        clipped, info = clip_global_norm((0.0, 0.0), 1.0)
        self.assertEqual(info.norm, 0.0)
        self.assertEqual(info.scale, 1.0)
        self.assertEqual(clipped, (0.0, 0.0))

    def test_invalid_threshold_rejected(self):
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                clip_global_norm((1.0, 2.0), bad)


class GlobalClipAlignmentTests(unittest.TestCase):
    def test_split_partitions_match_full_batch_with_clipping_and_momentum(self):
        samples = rich_samples()
        initial = VectorState(0, (0.3, -0.2, 0.1, 0.0), (0.05, -0.05, 0.1, 0.0))
        max_norm = 3.0
        # Full-batch reference: one part, all samples in order.
        full_parts = (evaluate(samples, 0, initial.weights),)
        reference = global_clip_step("full", initial, full_parts,
                                     0.01, 0.9, max_norm)
        self.assertTrue(reference.engaged, "fixture should trigger clipping")

        splits = (
            (len(samples),),
            (12, 12),
            (1, len(samples) - 1),
            (1, 0, len(samples) - 1),
            (0, 0, len(samples)),
            (6, 0, 6, 0, 12),
            (3, 5, 8, 8),
        )
        for sizes in splits:
            with self.subTest(sizes=sizes):
                parts = evaluate_vector_partition(samples, sizes, devices=3,
                                                  weights=initial.weights)
                split = global_clip_step(f"split-{sizes}", initial, parts,
                                         0.01, 0.9, max_norm)
                self.assertAlmostEqual(split.norm, reference.norm, places=12)
                self.assertAlmostEqual(split.scale, reference.scale, places=12)
                self.assertAlmostEqual(split.tokens, reference.tokens)
                for a, b in zip(split.raw_gradient, reference.raw_gradient):
                    self.assertAlmostEqual(a, b, places=12)
                for a, b in zip(split.clipped_gradient,
                                reference.clipped_gradient):
                    self.assertAlmostEqual(a, b, places=12)
                coords = split.state_after.weights + split.state_after.velocity
                expected = (reference.state_after.weights
                            + reference.state_after.velocity)
                self.assertLessEqual(max(abs(a - b) for a, b in zip(coords, expected)),
                                     1e-12)
                self.assertEqual(split.state_after.step, 1)

    def test_optional_advance_clipping_matches_clip_step(self):
        samples = rich_samples(8)
        state = VectorState(1, (0.2, -0.3, 0.4, 0.1), (0.1, 0.2, -0.1, 0.0))
        parts = evaluate_vector_partition(samples, (3, 0, 5), devices=2,
                                          weights=state.weights)
        via_advance = advance(state, parts, 0.02, 0.85, max_norm=2.0)
        via_step = global_clip_step("x", state, parts, 0.02, 0.85, 2.0)
        self.assertEqual(via_advance, via_step.state_after)
        # Without the threshold the legacy path is unchanged.
        legacy = advance(state, parts, 0.02, 0.85)
        self.assertNotEqual(legacy.weights, via_advance.weights)

    def test_multi_step_split_chain_matches_full_batch_chain(self):
        samples = rich_samples(16)
        initial = VectorState(0, (0.1, -0.1, 0.2, -0.2), (0.0, 0.0, 0.0, 0.0))
        sizes = (5, 0, 7, 4)
        devices = 2
        split_state = initial
        full_state = initial
        for step_index in range(3):
            split_parts = evaluate_vector_partition(samples, sizes, devices,
                                                    split_state.weights)
            full_parts = (evaluate(samples, 0, full_state.weights),)
            split_step = global_clip_step(
                f"step-{step_index}", split_state, split_parts, 0.01, 0.9, 2.5)
            full_step = global_clip_step(
                f"step-{step_index}", full_state, full_parts, 0.01, 0.9, 2.5)
            coords = split_step.state_after.weights + split_step.state_after.velocity
            expected = full_step.state_after.weights + full_step.state_after.velocity
            self.assertLessEqual(max(abs(a - b) for a, b in zip(coords, expected)),
                                 1e-10)
            split_state = split_step.state_after
            full_state = full_step.state_after
        self.assertEqual(split_state.step, 3)
        self.assertEqual(full_state.step, 3)


class EmptyAndMissingScaleTests(unittest.TestCase):
    def test_empty_parts_leave_clip_scale_bitwise_unchanged(self):
        samples = opposing_gradient_samples()
        state = VectorState(0, (0.0, 0.0), (0.0, 0.0))
        p0 = evaluate((samples[0],), 0, state.weights)
        p1 = evaluate((samples[1],), 1, state.weights)
        empty_device = evaluate((), 7, state.weights)
        reference = global_clip_step("ref", state, (p0, p1), 1.0, 0.9,
                                    OPPOSING_MAX_NORM)
        for padded in ((empty_device, p0, p1), (p0, empty_device, p1),
                       (p0, p1, empty_device),
                       (empty_device, empty_device, p0, empty_device, p1)):
            step = global_clip_step("padded", state, padded, 1.0, 0.9,
                                    OPPOSING_MAX_NORM)
            self.assertEqual(step.norm, reference.norm)
            self.assertEqual(step.scale, reference.scale)
            self.assertEqual(step.clipped_gradient, reference.clipped_gradient)
            self.assertEqual(step.state_after, reference.state_after)
            self.assertEqual(step.tokens, 2)

    def test_all_empty_step_uses_zero_gradient_and_decays_momentum(self):
        state = VectorState(2, (1.0, 2.0), (0.5, -0.25))
        empty = evaluate((), 0, state.weights)
        step = global_clip_step("empty-step", state, (empty,), 0.1, 0.9, 1.0)
        self.assertEqual(step.tokens, 0)
        self.assertEqual(step.raw_gradient, (0.0, 0.0))
        self.assertEqual(step.norm, 0.0)
        self.assertEqual(step.scale, 1.0)
        self.assertEqual(step.clipped_gradient, (0.0, 0.0))
        self.assertEqual(step.state_after.velocity, (0.45, -0.225))
        self.assertEqual(step.state_after.weights, (0.955, 2.0225))
        self.assertEqual(step.state_after.step, 3)

    def test_missing_report_never_commits_and_scale_comes_from_full_set(self):
        samples = opposing_gradient_samples()
        state = VectorState(0, (0.0, 0.0), (0.0, 0.0))
        p0 = evaluate((samples[0],), 0, state.weights)  # huge device gradient
        p1 = evaluate((samples[1],), 1, state.weights)
        coordinator = ClipStepCoordinator("step-7", (0, 1), state, 1.0, 0.9,
                                          OPPOSING_MAX_NORM)
        self.assertIsNone(coordinator.submit("step-7", 0, p0))
        self.assertIsNone(coordinator.result())
        self.assertEqual(coordinator.received_ids(), (0,))
        self.assertEqual(coordinator.missing_ids(), (1,))
        # The received-only local scale would be ~0.00995; it must not be used.
        partial_local = clip_global_norm(p0.gradient_sum, OPPOSING_MAX_NORM)[1]
        self.assertLess(partial_local.scale, 0.011)

        commit = coordinator.submit("step-7", 1, p1)
        self.assertIsNotNone(commit)
        reference = global_clip_step("step-7", state, (p0, p1), 1.0, 0.9,
                                     OPPOSING_MAX_NORM)
        self.assertAlmostEqual(commit.clip.scale, reference.scale, places=15)
        self.assertAlmostEqual(commit.clip.scale, 0.03980148760839956, places=12)
        self.assertGreater(commit.clip.scale, partial_local.scale)
        self.assertEqual(coordinator.missing_ids(), ())


class PolicyComparisonTests(unittest.TestCase):
    def test_opposing_devices_global_differs_from_per_device(self):
        samples = opposing_gradient_samples()
        state = VectorState(0, (0.0, 0.0), (0.0, 0.0))
        parts = (evaluate((samples[0],), 0, state.weights),
                 evaluate((samples[1],), 1, state.weights))
        comparison = compare_clip_policies(
            "contrast", state, parts, 1.0, 0.9, OPPOSING_MAX_NORM)

        # Global path: combined mean (250, 25) clipped to norm 10.
        self.assertAlmostEqual(comparison.global_norm,
                               251.24689052802225, places=10)
        self.assertAlmostEqual(comparison.global_scale,
                               0.03980148760839956, places=12)
        self.assertAlmostEqual(comparison.global_clipped_gradient[0],
                               9.95037190209989, places=10)
        self.assertAlmostEqual(comparison.global_weights[0],
                               -9.95037190209989, places=10)
        self.assertAlmostEqual(comparison.global_weights[1],
                               -0.995037190209989, places=10)

        # Per-device path: each local vector pinned to norm 10 opposite ways,
        # equal token weighting recombines to exactly zero -> no update.
        self.assertEqual(len(comparison.device_clips), 2)
        norm0 = math.sqrt(1000.0 ** 2 + 100.0 ** 2)
        norm1 = math.sqrt(500.0 ** 2 + 50.0 ** 2)
        self.assertAlmostEqual(comparison.device_clips[0].norm, norm0, places=12)
        self.assertAlmostEqual(comparison.device_clips[0].scale,
                               min(1.0, OPPOSING_MAX_NORM / norm0), places=15)
        self.assertAlmostEqual(comparison.device_clips[1].norm, norm1, places=12)
        self.assertAlmostEqual(comparison.device_clips[1].scale,
                               min(1.0, OPPOSING_MAX_NORM / norm1), places=15)
        self.assertAlmostEqual(
            math.sqrt(sum(x * x for x in comparison.device_clips[0].clipped_gradient)),
            OPPOSING_MAX_NORM, places=12)
        self.assertEqual(comparison.device_recombined_gradient, (0.0, 0.0))
        self.assertEqual(comparison.device_velocity, (0.0, 0.0))
        self.assertEqual(comparison.device_weights, (0.0, 0.0))

        self.assertAlmostEqual(comparison.gradient_l2_gap, 10.0, places=12)
        self.assertAlmostEqual(comparison.weight_l2_gap, 10.0, places=12)
        self.assertAlmostEqual(comparison.weight_max_abs_gap,
                               9.95037190209989, places=10)

        # The global policy in the comparison is the full-batch reference.
        reference = global_clip_step("contrast", state,
                                    (evaluate(samples, 0, state.weights),),
                                    1.0, 0.9, OPPOSING_MAX_NORM)
        self.assertEqual(comparison.global_weights,
                         reference.state_after.weights)
        self.assertEqual(comparison.global_velocity,
                         reference.state_after.velocity)

    def test_unclipped_policies_agree_on_unit_token_fixture(self):
        samples = opposing_gradient_samples()
        state = VectorState(0, (0.0, 0.0), (0.0, 0.0))
        parts = (evaluate((samples[0],), 0, state.weights),
                 evaluate((samples[1],), 1, state.weights))
        comparison = compare_clip_policies("no-clip", state, parts, 0.0, 0.0,
                                           1e12)
        self.assertEqual(comparison.global_scale, 1.0)
        self.assertEqual(comparison.device_recombined_gradient,
                         comparison.global_raw_gradient)
        self.assertEqual(comparison.global_weights,
                         comparison.device_weights)


class RetryAndFencingTests(unittest.TestCase):
    def test_flaky_device_retry_commits_once_and_all_params_match_step(self):
        samples = rich_samples(12)
        state = VectorState(4, (0.25, -0.15, 0.1, -0.35),
                           (0.08, -0.04, 0.02, 0.01))
        sizes = (4, 0, 8)
        parts = evaluate_vector_partition(samples, sizes, devices=2,
                                          weights=state.weights)
        step_id = "confirmed-step-12"
        coordinator = ClipStepCoordinator(step_id, (0, 1, 2), state,
                                        0.01, 0.9, 2.0)

        # Device 0's first attempt is lost before admission; its retry reports.
        self.assertIsNone(coordinator.submit(step_id, 0, parts[0]))
        # Duplicate retry of an already admitted (but incomplete) report is
        # idempotent and returns the same pending ack (None).
        self.assertIsNone(coordinator.submit(step_id, 0, parts[0]))
        self.assertIsNone(coordinator.submit(step_id, 1, parts[1]))
        commit = coordinator.submit(step_id, 2, parts[2])
        self.assertIsNotNone(commit)

        # Device 0 retries again after the commit: same digest -> same commit.
        retried = coordinator.submit(step_id, 0, parts[0])
        self.assertEqual(retried, commit)
        self.assertEqual(coordinator.result(), commit)
        self.assertEqual(commit.received, (0, 1, 2))
        self.assertEqual(commit.step_id, step_id)

        # Every parameter coordinate belongs to this one confirmed step and
        # matches the direct full-part computation (same ordered reduction).
        reference = global_clip_step(step_id, state, parts, 0.01, 0.9, 2.0)
        record = verify_commit_alignment(commit, reference)
        self.assertTrue(record["aligned"], record)
        self.assertEqual(record["parameter_coordinates"], 8)
        self.assertEqual(record["committed_step"], state.step + 1)
        self.assertEqual(record["max_coordinate_error"], 0.0)
        self.assertEqual(len(commit.result_digest), 64)
        self.assertEqual(commit.result_digest, clip_step_digest(commit.clip))

        # A full-batch single-part reference agrees within float reduction noise.
        full_reference = global_clip_step(
            step_id, state, (evaluate(samples, 0, state.weights),),
            0.01, 0.9, 2.0)
        full_record = verify_commit_alignment(commit, full_reference,
                                               tolerance=1e-12)
        self.assertTrue(full_record["aligned"], full_record)

    def test_conflicting_retry_and_stale_step_are_rejected(self):
        samples = opposing_gradient_samples()
        state = VectorState(0, (0.0, 0.0), (0.0, 0.0))
        p0 = evaluate((samples[0],), 0, state.weights)
        p1 = evaluate((samples[1],), 1, state.weights)
        coordinator = ClipStepCoordinator("step-a", (0, 1), state, 1.0, 0.9,
                                          OPPOSING_MAX_NORM)
        coordinator.submit("step-a", 0, p0)

        tampered = VectorStats(p0.device, p0.sample_keys, p0.tokens,
                               p0.loss_sum, tuple(v * 3 for v in p0.gradient_sum))
        with self.assertRaises(ValueError):
            coordinator.submit("step-a", 0, tampered)
        with self.assertRaises(StepFenceError):
            coordinator.submit("step-b", 0, p0)
        with self.assertRaises(ValueError):
            coordinator.submit("step-a", 9, p1)

        # The valid second report still completes the original step.
        commit = coordinator.submit("step-a", 1, p1)
        self.assertIsNotNone(commit)
        with self.assertRaises(StepFenceError):
            coordinator.submit("step-b", 1, p1)

    def test_retry_chain_over_multiple_steps_stays_aligned(self):
        samples = rich_samples(20)
        initial = VectorState(0, (0.1, -0.2, 0.3, -0.4),
                              (0.01, 0.02, -0.01, 0.0))
        sizes = (6, 4, 10)
        state = initial
        full_state = initial
        for step_index in range(4):
            parts = evaluate_vector_partition(samples, sizes, devices=2,
                                              weights=state.weights)
            coordinator = ClipStepCoordinator(
                f"chain-{step_index}", (0, 1, 2), state, 0.01, 0.9, 2.0)
            for part_id, part in enumerate(parts):
                coordinator.submit(f"chain-{step_index}", part_id, part)
                # Retry every device once before moving on.
                coordinator.submit(f"chain-{step_index}", part_id, part)
            commit = coordinator.result()
            self.assertIsNotNone(commit)
            full_step = global_clip_step(
                f"chain-{step_index}", full_state,
                (evaluate(samples, 0, full_state.weights),),
                0.01, 0.9, 2.0)
            record = verify_commit_alignment(commit, full_step, tolerance=1e-10)
            self.assertTrue(record["aligned"], (step_index, record))
            state = commit.state_after
            full_state = full_step.state_after
        self.assertEqual(state.step, 4)
        self.assertEqual(full_state.step, 4)


if __name__ == "__main__":
    unittest.main()
