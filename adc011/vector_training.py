"""Multi-parameter token-weighted optimizer reference with device-local stats."""
from dataclasses import dataclass
from math import isfinite, sqrt


@dataclass(frozen=True)
class VectorSample:
    key: str
    features: tuple[tuple[float, ...], ...]
    targets: tuple[float, ...]
    valid: tuple[bool, ...]

    def __post_init__(self):
        if len(self.features) != len(self.targets) or len(self.valid) != len(self.targets):
            raise ValueError("token fields must align")
        if self.features and any(len(row) != len(self.features[0]) for row in self.features):
            raise ValueError("feature dimension must be stable")


@dataclass(frozen=True)
class VectorStats:
    device: int
    sample_keys: tuple[str, ...]
    tokens: int
    loss_sum: float
    gradient_sum: tuple[float, ...]


@dataclass(frozen=True)
class VectorState:
    step: int
    weights: tuple[float, ...]
    velocity: tuple[float, ...]


@dataclass(frozen=True)
class GradientClip:
    """Outcome of one global L2-norm clipping decision."""

    max_norm: float
    norm: float
    scale: float


def clip_global_norm(gradient: tuple[float, ...],
                     max_norm: float) -> tuple[tuple[float, ...], GradientClip]:
    """Clip ``gradient`` to a single global L2 norm threshold.

    The same scale ``min(1, max_norm / norm)`` is applied to every parameter,
    so the direction of the step gradient is preserved. A zero gradient has
    norm zero and passes through with scale one. Non-finite norms are rejected
    instead of being silently clamped.
    """
    if not isfinite(max_norm) or max_norm <= 0.0:
        raise ValueError("max_norm must be a positive finite number")
    norm = sqrt(sum(value * value for value in gradient))
    if not isfinite(norm):
        raise OverflowError("non-finite gradient norm")
    scale = 1.0 if norm == 0.0 else min(1.0, max_norm / norm)
    clipped = tuple(value * scale for value in gradient)
    return clipped, GradientClip(float(max_norm), norm, scale)


def momentum_update(state: VectorState, gradient: tuple[float, ...],
                    learning_rate: float, momentum: float) -> VectorState:
    """Apply the shared momentum rule to an already finalized step gradient."""
    velocity = tuple(momentum * old + new for old, new in zip(state.velocity, gradient))
    weights = tuple(weight - learning_rate * update
                    for weight, update in zip(state.weights, velocity))
    return VectorState(state.step + 1, weights, velocity)


def evaluate(samples: tuple[VectorSample, ...], device: int,
             weights: tuple[float, ...]) -> VectorStats:
    gradient = [0.0] * len(weights)
    loss = 0.0
    tokens = 0
    for sample in samples:
        for features, target, valid in zip(sample.features, sample.targets, sample.valid):
            if len(features) != len(weights):
                raise ValueError("feature dimension differs from model")
            if not valid:
                continue
            error = sum(w * value for w, value in zip(weights, features)) - target
            loss += error * error
            for index, value in enumerate(features):
                gradient[index] += 2.0 * error * value
            tokens += 1
    if not isfinite(loss) or not all(isfinite(value) for value in gradient):
        raise OverflowError("non-finite local contribution")
    return VectorStats(device, tuple(item.key for item in samples),
                       tokens, loss, tuple(gradient))


def advance(state: VectorState, parts: tuple[VectorStats, ...],
            learning_rate: float, momentum: float,
            max_norm: float | None = None) -> VectorState:
    if learning_rate < 0 or not 0 <= momentum < 1:
        raise ValueError("invalid optimizer settings")
    if len(state.weights) != len(state.velocity) or any(
            len(part.gradient_sum) != len(state.weights) for part in parts):
        raise ValueError("parameter dimension mismatch")
    identities = tuple(key for part in parts for key in part.sample_keys)
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate sample identity in step")
    tokens = sum(part.tokens for part in parts)
    gradient = tuple(sum(part.gradient_sum[index] for part in parts) / tokens
                     if tokens else 0.0 for index in range(len(state.weights)))
    if max_norm is not None:
        gradient, _clip = clip_global_norm(gradient, max_norm)
    return momentum_update(state, gradient, learning_rate, momentum)
