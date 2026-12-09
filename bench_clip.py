"""Reproducible comparison for whole-step global gradient clipping.

The report has four parts:

* ``policy_comparison`` -- the canonical opposing-device case where global
  full-batch clipping and independent per-device clipping give different
  updates (one sample drives several parameters, device directions oppose);
* ``split_equivalence`` -- global clipping / token weighting / momentum /
  parameters under several microbatch splits versus the full-batch reference;
* ``workload_regimes`` -- timing and tracemalloc peak for normal gradients
  versus abnormally large (magnitude-scaled) gradients at identical shape;
* ``retry_confirmation`` -- a flaky device retry through
  :class:`ClipStepCoordinator`, proving all parameters stay in one confirmed
  step and a stale step identity is fenced off.

Run: ``python3 bench_clip.py`` (Python 3 standard library only).
"""
import json
import statistics
import time
import tracemalloc

from adc011.clip_training import (
    OPPOSING_MAX_NORM,
    ClipStepCoordinator,
    StepFenceError,
    compare_clip_policies,
    evaluate_vector_partition,
    global_clip_step,
    opposing_gradient_samples,
    verify_commit_alignment,
)
from adc011.vector_training import VectorSample, VectorState, evaluate

RUNS = 7


def timed_runs(fn, runs=RUNS):
    timings = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        timings.append((time.perf_counter() - start) * 1000.0)
    return timings


def median_after_warmup(timings):
    return statistics.median(timings[1:])


def equivalence_samples(count=24, dims=4):
    return tuple(
        VectorSample(
            f"equiv-{i}",
            tuple(tuple(((i + token + dim) % 11) / 5.0 - 1.0 for dim in range(dims))
                  for token in range(4)),
            tuple(float((i + token) % 9) * 4.0 - 16.0 for token in range(4)),
            tuple(token % 4 != 0 for token in range(4)),
        )
        for i in range(count)
    )


def workload_samples(kind):
    """1000 samples / 8 tokens / 16 parameters, same shape as bench_vector.

    ``abnormal`` scales every feature and target by 1000, so each token
    gradient grows ~1e6x (gradient is quadratic in the feature/target scale)
    without changing any allocation shape or operation count.
    """
    scale = 1.0 if kind == "normal" else 1000.0
    return tuple(
        VectorSample(
            f"wl-{i}",
            tuple(tuple((((i + token + dim) % 13) / 13.0) * scale
                        for dim in range(16)) for token in range(8)),
            tuple(float((i + token) % 7) * scale for token in range(8)),
            tuple(token % 5 != 0 for token in range(8)),
        )
        for i in range(1000)
    )


def policy_comparison_report():
    samples = opposing_gradient_samples()
    state = VectorState(0, (0.0, 0.0), (0.0, 0.0))
    parts = (evaluate((samples[0],), 0, state.weights),
             evaluate((samples[1],), 1, state.weights))
    comparison = compare_clip_policies(
        "opposing-case", state, parts, learning_rate=1.0, momentum=0.9,
        max_norm=OPPOSING_MAX_NORM)
    full_reference = global_clip_step(
        "opposing-case-full", state, (evaluate(samples, 0, state.weights),),
        1.0, 0.9, OPPOSING_MAX_NORM)
    return {
        "case": "two devices, one token each, both samples affect both parameters",
        "max_norm": OPPOSING_MAX_NORM,
        "device_local_gradients": [
            {"part_id": item.part_id, "device": item.device, "tokens": item.tokens,
             "local_gradient": item.local_gradient, "norm": item.norm,
             "scale": item.scale, "clipped_gradient": item.clipped_gradient}
            for item in comparison.device_clips],
        "global": {
            "raw_mean_gradient": comparison.global_raw_gradient,
            "norm": comparison.global_norm,
            "scale": comparison.global_scale,
            "clipped_gradient": comparison.global_clipped_gradient,
            "velocity": comparison.global_velocity,
            "weights": comparison.global_weights,
            "matches_full_batch_reference":
                comparison.global_weights == full_reference.state_after.weights
                and comparison.global_velocity == full_reference.state_after.velocity,
        },
        "per_device": {
            "recombined_gradient": comparison.device_recombined_gradient,
            "velocity": comparison.device_velocity,
            "weights": comparison.device_weights,
        },
        "divergence": {
            "gradient_l2_gap": comparison.gradient_l2_gap,
            "weight_l2_gap": comparison.weight_l2_gap,
            "weight_max_abs_gap": comparison.weight_max_abs_gap,
            "note": "per-device clipping pins opposite local vectors to norm 10; "
                    "equal-token recombination cancels to zero while global "
                    "clipping keeps the combined direction at norm 10",
        },
    }


def split_equivalence_report():
    samples = equivalence_samples()
    state = VectorState(0, (0.3, -0.2, 0.1, 0.0), (0.05, -0.05, 0.1, 0.0))
    max_norm = 3.0
    reference = global_clip_step(
        "full", state, (evaluate(samples, 0, state.weights),),
        0.01, 0.9, max_norm)
    splits = (
        (len(samples),),
        (12, 12),
        (1, len(samples) - 1),
        (1, 0, len(samples) - 1),
        (0, 0, len(samples)),
        (6, 0, 6, 0, 12),
        (3, 5, 8, 8),
    )
    rows = []
    worst = 0.0
    for sizes in splits:
        parts = evaluate_vector_partition(samples, sizes, devices=3,
                                          weights=state.weights)
        step = global_clip_step(f"split-{sizes}", state, parts,
                                0.01, 0.9, max_norm)
        coord_error = max(
            abs(a - b) for a, b in zip(
                step.state_after.weights + step.state_after.velocity,
                reference.state_after.weights + reference.state_after.velocity))
        norm_error = abs(step.norm - reference.norm)
        scale_error = abs(step.scale - reference.scale)
        worst = max(worst, coord_error, norm_error, scale_error)
        rows.append({"sizes": sizes, "parts": len(parts),
                     "empty_parts": sum(1 for part in parts if part.tokens == 0),
                     "tokens": step.tokens, "norm_error": norm_error,
                     "scale_error": scale_error,
                     "parameter_max_abs_error": coord_error})
    # The canonical opposing fixture is bit-exact across (2,) and (1, 1, empty).
    opp = opposing_gradient_samples()
    opp_state = VectorState(0, (0.0, 0.0), (0.0, 0.0))
    opp_ref = global_clip_step("opp-full", opp_state,
                               (evaluate(opp, 0, opp_state.weights),),
                               1.0, 0.9, OPPOSING_MAX_NORM)
    opp_split = global_clip_step(
        "opp-split", opp_state,
        evaluate_vector_partition(opp, (1, 0, 1), devices=2,
                                  weights=opp_state.weights),
        1.0, 0.9, OPPOSING_MAX_NORM)
    opp_error = max(abs(a - b) for a, b in zip(
        opp_split.state_after.weights + opp_split.state_after.velocity,
        opp_ref.state_after.weights + opp_ref.state_after.velocity))
    return {"max_norm": max_norm, "reference_norm": reference.norm,
            "reference_scale": reference.scale,
            "worst_coordinate_error": worst, "splits": rows,
            "opposing_fixture_split_error": opp_error}


def workload_regime_report(kind):
    samples = workload_samples(kind)
    state = VectorState(0, (0.1,) * 16, (0.0,) * 16)
    max_norm = 1.0
    sizes = (125,) * 8
    parts = evaluate_vector_partition(samples, sizes, devices=8,
                                      weights=state.weights)
    meta = global_clip_step(f"wl-{kind}", state, parts, 0.001, 0.9, max_norm)

    def pipeline():
        local_parts = evaluate_vector_partition(samples, sizes, devices=8,
                                                  weights=state.weights)
        return global_clip_step(f"wl-{kind}", state, local_parts,
                                 0.001, 0.9, max_norm)

    pipeline_timings = timed_runs(pipeline)
    clip_timings = timed_runs(
        lambda: global_clip_step(f"wl-{kind}", state, parts,
                                 0.001, 0.9, max_norm))

    tracemalloc.start()
    for _ in range(RUNS):
        pipeline()
    peak_bytes = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    return {
        "kind": kind,
        "samples": len(samples), "parameters": 16, "microbatches": len(sizes),
        "valid_tokens": sum(part.tokens for part in parts),
        "gradient_norm": meta.norm, "max_norm": max_norm,
        "clip_scale": meta.scale, "clipped_norm":
            sum(x * x for x in meta.clipped_gradient) ** 0.5,
        "clip_engaged": meta.engaged,
        "pipeline_median_ms": median_after_warmup(pipeline_timings),
        "pipeline_runs_ms": pipeline_timings,
        "clip_only_median_ms": median_after_warmup(clip_timings),
        "clip_only_runs_ms": clip_timings,
        "peak_traced_bytes": peak_bytes,
    }


def retry_confirmation_report():
    samples = opposing_gradient_samples()
    state = VectorState(0, (0.0, 0.0), (0.0, 0.0))
    parts = (evaluate((samples[0],), 0, state.weights),
             evaluate((samples[1],), 1, state.weights))
    step_id = "bench-confirmed-step"
    coordinator = ClipStepCoordinator(step_id, (0, 1), state,
                                      learning_rate=1.0, momentum=0.9,
                                      max_norm=OPPOSING_MAX_NORM)

    attempts = {"device-0": 0}

    def flaky_device_zero_report():
        attempts["device-0"] += 1
        if attempts["device-0"] == 1:
            raise ConnectionError("simulated device report lost before admission")
        return parts[0]

    report = None
    for _ in range(3):
        try:
            report = flaky_device_zero_report()
            break
        except ConnectionError:
            continue
    assert report is not None
    coordinator.submit(step_id, 0, report)
    commit = coordinator.submit(step_id, 1, parts[1])
    assert commit is not None
    retried_after_commit = coordinator.submit(step_id, 0, parts[0])

    reference = global_clip_step(step_id, state, parts, 1.0, 0.9,
                                 OPPOSING_MAX_NORM)
    alignment = verify_commit_alignment(commit, reference)

    next_coordinator = ClipStepCoordinator(
        "bench-next-step", (0, 1), commit.state_after, 1.0, 0.9,
        OPPOSING_MAX_NORM)
    stale_rejected = False
    stale_error = None
    try:
        next_coordinator.submit(step_id, 0, parts[0])
    except StepFenceError as error:
        stale_rejected = True
        stale_error = str(error)

    return {
        "step_id": step_id,
        "device_zero_attempts": attempts["device-0"],
        "commit_count": 1,
        "retry_after_commit_returns_same_commit": retried_after_commit is commit,
        "received": commit.received,
        "parameter_coordinates_checked": alignment["parameter_coordinates"],
        "aligned": alignment["aligned"],
        "committed_step_counter": alignment["committed_step"],
        "max_coordinate_error": alignment["max_coordinate_error"],
        "result_digest": alignment["result_digest"],
        "stale_step_report_rejected": stale_rejected,
        "stale_error": stale_error,
    }


def main():
    report = {
        "module": "adc011.clip_training",
        "runs_per_measurement": RUNS,
        "policy_comparison": policy_comparison_report(),
        "split_equivalence": split_equivalence_report(),
        "workload_regimes": {
            "normal": workload_regime_report("normal"),
            "abnormal_large": workload_regime_report("abnormal"),
        },
        "retry_confirmation": retry_confirmation_report(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
