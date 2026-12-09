"""Whole-step global gradient clipping, per-device contrast and retry fencing.

The multi-parameter reference in :mod:`adc011.vector_training` aggregates
device-local ``VectorStats`` into one effective-token weighted step gradient
and updates momentum. This module adds the next step of the pipeline:

1. the complete expected contribution set is validated (unique sample
   identities, stable parameter dimension);
2. device token sums are reduced to the token-weighted mean gradient;
3. one global L2 norm is measured over **all parameters together** and a
   single scale ``min(1, max_norm / norm)`` is applied to every coordinate;
4. momentum and the parameter update run exactly as in the reference.

Because clipping happens after the full-batch reduction, repartitioning the
same samples into different microbatches (including empty batches or empty
devices) reproduces the full-batch norm, scale, momentum and parameters up to
floating-point reduction order only.

:func:`compare_clip_policies` implements the contrasting *per-device*
policy: every device clips its own token-weighted local mean with the same
threshold and the clipped local vectors are recombined by effective token
count. When device gradients oppose each other across several parameters,
independent clipping changes the relative magnitudes and can even cancel the
update entirely -- the canonical fixture in :func:`opposing_gradient_samples`
makes the difference exact and reproducible.

:class:`ClipStepCoordinator` admits vector contributions for exactly one
training step. The commit point waits for every expected part id, so missing
reports can never shrink the norm; empty reports are ordinary zero
contributions that leave the scale untouched. Identical re-submissions are
idempotent retries, conflicting digests are rejected, and a report carrying
another step identity is fenced off. The committed :class:`ConfirmedClipStep`
binds the step id, the ordered part set and a digest of the complete before/
after state, so device retries can be checked to land in the same confirmed
step for every parameter coordinate.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from threading import Lock

from .vector_training import (
    VectorSample,
    VectorState,
    VectorStats,
    clip_global_norm,
    evaluate,
    momentum_update,
)


class ClipStepError(ValueError):
    """Base class for clipped-step coordination failures."""


class StepFenceError(ClipStepError):
    """A contribution targets a step identity other than the open step."""


@dataclass(frozen=True)
class ClipStep:
    """One finalized global-clipped training step with full clip metadata."""

    step_id: str
    state_before: VectorState
    state_after: VectorState
    parts: tuple[VectorStats, ...]
    tokens: int
    raw_gradient: tuple[float, ...]
    max_norm: float
    norm: float
    scale: float
    clipped_gradient: tuple[float, ...]

    @property
    def engaged(self) -> bool:
        """True when the threshold actually shrank the gradient."""
        return self.scale < 1.0


@dataclass(frozen=True)
class DeviceClip:
    """Per-device clipping outcome under the contrasting policy."""

    part_id: int
    device: int
    tokens: int
    local_gradient: tuple[float, ...]
    norm: float
    scale: float
    clipped_gradient: tuple[float, ...]


@dataclass(frozen=True)
class PolicyComparison:
    """Apples-to-apples global vs per-device clipping from one shared state."""

    step_id: str
    max_norm: float
    tokens: int
    global_raw_gradient: tuple[float, ...]
    global_norm: float
    global_scale: float
    global_clipped_gradient: tuple[float, ...]
    global_velocity: tuple[float, ...]
    global_weights: tuple[float, ...]
    device_clips: tuple[DeviceClip, ...]
    device_recombined_gradient: tuple[float, ...]
    device_velocity: tuple[float, ...]
    device_weights: tuple[float, ...]

    @property
    def gradient_l2_gap(self) -> float:
        return _l2_distance(self.global_clipped_gradient,
                            self.device_recombined_gradient)

    @property
    def weight_l2_gap(self) -> float:
        return _l2_distance(self.global_weights, self.device_weights)

    @property
    def weight_max_abs_gap(self) -> float:
        return max(abs(a - b) for a, b in zip(self.global_weights,
                                              self.device_weights))


@dataclass(frozen=True)
class ConfirmedClipStep:
    """The single atomic commit of a :class:`ClipStepCoordinator`."""

    step_id: str
    expected: tuple[int, ...]
    received: tuple[int, ...]
    clip: ClipStep
    result_digest: str

    @property
    def state_after(self) -> VectorState:
        return self.clip.state_after


def _l2_distance(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    return sum((a - b) ** 2 for a, b in zip(left, right)) ** 0.5


def stats_digest(stats: VectorStats) -> str:
    """Stable content digest of a device contribution (retry identity)."""
    body = json.dumps(asdict(stats), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def clip_step_digest(step: ClipStep) -> str:
    """Stable digest binding the whole confirmed step, states and clip data."""
    body = json.dumps(asdict(step), sort_keys=True, separators=(",", ":"),
                      default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def validate_step_parts(dimension: int, parts: tuple[VectorStats, ...]) -> None:
    if any(len(part.gradient_sum) != dimension for part in parts):
        raise ValueError("parameter dimension mismatch")
    identities = tuple(key for part in parts for key in part.sample_keys)
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate sample identity in step")


def aggregate_mean_gradient(
        parts: tuple[VectorStats, ...], dimension: int
) -> tuple[int, tuple[float, ...]]:
    """Reduce device token sums to the effective-token weighted mean.

    The summation order is coordinate outer / part inner, identical to
    :func:`adc011.vector_training.advance`, so reordered or repartitioned
    reports reduce to the same floats whenever the ordered part sequence is
    the same. A zero-token step yields the zero gradient (clipping then has
    scale one and momentum only decays the existing velocity).
    """
    tokens = sum(part.tokens for part in parts)
    if tokens == 0:
        return tokens, tuple(0.0 for _ in range(dimension))
    gradient = tuple(sum(part.gradient_sum[index] for part in parts) / tokens
                     for index in range(dimension))
    if not all(value == value and abs(value) != float("inf") for value in gradient):
        raise OverflowError("non-finite aggregated gradient")
    return tokens, gradient


def global_clip_step(step_id: str, state: VectorState,
                     parts: tuple[VectorStats, ...],
                     learning_rate: float, momentum: float,
                     max_norm: float) -> ClipStep:
    """Compute the full-batch global-clipped step from a complete part set."""
    if not step_id:
        raise ValueError("step_id must be nonempty")
    if learning_rate < 0 or not 0 <= momentum < 1:
        raise ValueError("invalid optimizer settings")
    if len(state.weights) != len(state.velocity):
        raise ValueError("parameter dimension mismatch")
    validate_step_parts(len(state.weights), parts)
    tokens, raw_gradient = aggregate_mean_gradient(parts, len(state.weights))
    clipped_gradient, clip = clip_global_norm(raw_gradient, max_norm)
    state_after = momentum_update(state, clipped_gradient,
                                  learning_rate, momentum)
    return ClipStep(step_id=step_id, state_before=state, state_after=state_after,
                    parts=tuple(parts), tokens=tokens,
                    raw_gradient=raw_gradient, max_norm=float(max_norm),
                    norm=clip.norm, scale=clip.scale,
                    clipped_gradient=clipped_gradient)


def _device_local_clip(part: VectorStats, max_norm: float,
                       part_id: int) -> DeviceClip:
    if part.tokens > 0:
        local = tuple(value / part.tokens for value in part.gradient_sum)
    else:
        local = tuple(0.0 for _ in part.gradient_sum)
    clipped, clip = clip_global_norm(local, max_norm)
    return DeviceClip(part_id=part_id, device=part.device, tokens=part.tokens,
                      local_gradient=local, norm=clip.norm, scale=clip.scale,
                      clipped_gradient=clipped)


def compare_clip_policies(step_id: str, state: VectorState,
                          parts: tuple[VectorStats, ...],
                          learning_rate: float, momentum: float,
                          max_norm: float,
                          part_ids: tuple[int, ...] | None = None
                          ) -> PolicyComparison:
    """Compare global whole-step clipping against independent device clipping.

    Both policies start from the identical ``state`` and optimizer settings.
    The global policy reduces all parts first and clips the combined token
    mean once. The device policy clips each part's local token mean with the
    same threshold and rebuilds the step gradient as
    ``sum(tokens_d * clipped_local_d) / total_tokens``.
    """
    if part_ids is None:
        part_ids = tuple(range(len(parts)))
    if len(part_ids) != len(parts) or len(set(part_ids)) != len(part_ids):
        raise ValueError("part_ids must be unique and align with parts")
    global_step = global_clip_step(step_id, state, parts,
                                   learning_rate, momentum, max_norm)
    device_clips = tuple(_device_local_clip(part, max_norm, part_id)
                         for part_id, part in zip(part_ids, parts))
    total_tokens = sum(item.tokens for item in device_clips)
    dimension = len(state.weights)
    if total_tokens == 0:
        recombined = tuple(0.0 for _ in range(dimension))
    else:
        recombined = tuple(
            sum(item.tokens * item.clipped_gradient[index]
                for item in device_clips) / total_tokens
            for index in range(dimension))
    if not all(value == value and abs(value) != float("inf")
               for value in recombined):
        raise OverflowError("non-finite device-recombined gradient")
    device_after = momentum_update(state, recombined, learning_rate, momentum)
    return PolicyComparison(
        step_id=step_id, max_norm=float(max_norm), tokens=global_step.tokens,
        global_raw_gradient=global_step.raw_gradient,
        global_norm=global_step.norm, global_scale=global_step.scale,
        global_clipped_gradient=global_step.clipped_gradient,
        global_velocity=global_step.state_after.velocity,
        global_weights=global_step.state_after.weights,
        device_clips=device_clips,
        device_recombined_gradient=recombined,
        device_velocity=device_after.velocity,
        device_weights=device_after.weights)


def opposing_gradient_samples() -> tuple[VectorSample, VectorSample]:
    """Canonical opposing-device case where the two clipping policies diverge.

    The two single-token samples drive both parameters with identical feature
    direction ``(10, 1)`` but opposite errors at zero weights::

        device 0: target -50 -> gradient ( 1000,  100), norm ~1004.99
        device 1: target  25 -> gradient ( -500,  -50), norm ~ 502.49

    The combined token mean is ``(250, 25)`` with norm ~251.25. With
    ``OPPOSING_MAX_NORM = 10`` global clipping scales it to norm exactly 10
    and keeps the ``(10, 1)`` direction; per-device clipping pins each local
    vector to norm 10 on the same opposite line, so equal-token
    recombination cancels to zero. The global update is therefore nonzero
    while the per-device update is the identity -- an exact, reproducible
    contrast for the lab.
    """
    return (
        VectorSample("opposing-a", ((10.0, 1.0),), (-50.0,), (True,)),
        VectorSample("opposing-b", ((10.0, 1.0),), (25.0,), (True,)),
    )


OPPOSING_MAX_NORM = 10.0


def evaluate_vector_partition(samples: tuple[VectorSample, ...],
                               sizes: tuple[int, ...], devices: int,
                               weights: tuple[float, ...]) -> tuple[VectorStats, ...]:
    """Partition vector samples into microbatches and evaluate each locally.

    Mirrors :func:`adc011.batching.distribute` semantics for
    :class:`VectorSample`: ``sizes`` must partition every sample, microbatch
    ``index`` is assigned to device ``index % devices``, and a zero size is a
    valid empty microbatch (its stats carry zero tokens and zero gradient).
    """
    if devices < 1 or not sizes or any(size < 0 for size in sizes) \
            or sum(sizes) != len(samples):
        raise ValueError("sizes must partition all samples, with at least one device")
    parts = []
    offset = 0
    for index, size in enumerate(sizes):
        chunk = samples[offset:offset + size]
        offset += size
        parts.append(evaluate(chunk, index % devices, weights))
    return tuple(parts)


class ClipStepCoordinator:
    """Admit vector contributions and commit exactly one clipped step.

    The coordinator is bound to one ``step_id`` and an ordered tuple of
    expected part ids (one per report slot, typically one per microbatch).
    Commit happens only when every expected id has a digest-checked report;
    the clipping scale is therefore always derived from the complete batch.
    """

    def __init__(self, step_id: str, expected: tuple[int, ...],
                 state: VectorState, learning_rate: float, momentum: float,
                 max_norm: float):
        if not step_id:
            raise ValueError("step_id must be nonempty")
        if not expected or len(expected) != len(set(expected)):
            raise ValueError("expected part identities must be unique and nonempty")
        if learning_rate < 0 or not 0 <= momentum < 1:
            raise ValueError("invalid optimizer settings")
        if len(state.weights) != len(state.velocity):
            raise ValueError("parameter dimension mismatch")
        clip_global_norm(tuple(0.0 for _ in state.weights), max_norm)
        self.step_id = step_id
        self.expected = tuple(expected)
        self._state = state
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.max_norm = float(max_norm)
        self._received: dict[int, VectorStats] = {}
        self._digests: dict[int, str] = {}
        self._commit: ConfirmedClipStep | None = None
        self._lock = Lock()

    def submit(self, step_id: str, part_id: int,
                stats: VectorStats) -> ConfirmedClipStep | None:
        with self._lock:
            if step_id != self.step_id:
                raise StepFenceError(
                    f"report for step {step_id!r} rejected: coordinator is "
                    f"bound to {self.step_id!r}")
            if part_id not in self.expected:
                raise ValueError("contribution identity not expected")
            if len(stats.gradient_sum) != len(self._state.weights):
                raise ValueError("parameter dimension mismatch")
            digest = stats_digest(stats)
            previous_digest = self._digests.get(part_id)
            if previous_digest is not None:
                if previous_digest != digest:
                    raise ValueError("conflicting duplicate contribution")
                # Identical retry: acknowledge the same admission/commit.
                return self._commit
            if self._commit is not None:
                raise ValueError("step already committed")
            self._received[part_id] = stats
            self._digests[part_id] = digest
            if len(self._received) == len(self.expected):
                ordered = tuple(self._received[part_id]
                                for part_id in self.expected)
                clip = global_clip_step(
                    self.step_id, self._state, ordered,
                    self.learning_rate, self.momentum, self.max_norm)
                commit = ConfirmedClipStep(
                    step_id=self.step_id, expected=self.expected,
                    received=tuple(self.expected), clip=clip,
                    result_digest=clip_step_digest(clip))
                self._commit = commit
            return self._commit

    def received_ids(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(sorted(self._received))

    def missing_ids(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(part_id for part_id in self.expected
                         if part_id not in self._received)

    def result(self) -> ConfirmedClipStep | None:
        with self._lock:
            return self._commit


def verify_commit_alignment(commit: ConfirmedClipStep,
                            reference: ClipStep,
                            tolerance: float = 1e-12) -> dict[str, object]:
    """Check every parameter coordinate of a commit against a reference step.

    Returns a small verification record; ``aligned`` is True only when the
    step identity, step counter and every weight/velocity coordinate agree
    within ``tolerance``. Used by the retry confirmation path and benches.
    """
    committed_state = commit.state_after
    reference_state = reference.state_after
    coordinates = committed_state.weights + committed_state.velocity
    expected = reference_state.weights + reference_state.velocity
    max_error = max(abs(a - b) for a, b in zip(coordinates, expected))
    identity_ok = (commit.step_id == reference.step_id
                   and committed_state.step == reference_state.step)
    return {
        "aligned": identity_ok and max_error <= tolerance,
        "step_id": commit.step_id,
        "committed_step": committed_state.step,
        "reference_step": reference_state.step,
        "parameter_coordinates": len(coordinates),
        "max_coordinate_error": max_error,
        "result_digest": commit.result_digest,
    }


def run_clip_steps(initial: VectorState,
                   steps: tuple[tuple[str, tuple[VectorStats, ...]], ...],
                   learning_rate: float, momentum: float,
                   max_norm: float) -> tuple[ConfirmedClipStep, ...]:
    """Run a chain of clipped steps, each committed through a coordinator.

    Each ``(step_id, parts)`` pair is one confirmed training step with part
    ids ``0..len(parts)-1``; the committed after-state feeds the next step,
    so momentum state evolves exactly as in the full-batch reference chain.
    """
    state = initial
    commits: list[ConfirmedClipStep] = []
    for step_id, parts in steps:
        coordinator = ClipStepCoordinator(
            step_id, tuple(range(len(parts))), state,
            learning_rate, momentum, max_norm)
        for part_id, stats in enumerate(parts):
            coordinator.submit(step_id, part_id, stats)
        commit = coordinator.result()
        if commit is None:
            raise ClipStepError(f"step {step_id!r} did not commit")
        commits.append(commit)
        state = commit.state_after
    return tuple(commits)
