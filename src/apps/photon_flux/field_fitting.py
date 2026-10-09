"""The fitting lifecycle of fields fitted from the first photon (feature grid, Gaussian mixture).

A field here is any representation with a learned log-scale ``b`` whose
flux is evaluated at points of the unit square: ``values(points)`` and
``log_values(points)`` return host float64 tensors, differentiable in the
field's parameters; ``parameter_groups()`` gives Adam groups with base
rates; ``state()`` and ``load(state)`` record and restore its parameters as
a list of tensors. There is no initial mesh and no burn-in.

Batches: ``batch_photons`` consecutive photons from the first, cut at the
checkpoints. Weights: each photon of a batch of ``k`` is weighted ``W / k``,
``W`` the flux estimate (count over elapsed time) of the photons before the
batch; the first batch, which has none before it, uses its own count over
its own duration, and the field's log-scale starts at its log. The
objectives see the field through point evaluations at the photons and at
uniform reference samples; maximum likelihood and the prequential score
also need its integral, by the midpoint rule on a fixed grid. Gradients are
divided by ``W`` before each Adam step, so Adam's epsilon does not depend on
the image's brightness; the rates decay as ``(1 + t / t0) ** -kappa`` over
the batch index. Checkpoints record the live parameters, or their
exponential moving average when ``ema_decay`` is positive.

Random domain: ``references`` (reference samples).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import torch

from src.apps.photon_flux.config import FieldTrainingConfig, ObjectiveConfig
from src.apps.photon_flux.mesh import sample_grid
from src.apps.photon_flux.objectives import ObjectiveTerms, UniformReference, build_objective, reference_sample_count
from src.apps.photon_flux.photons import Batch, PhotonStream
from src.core.utils.randomness import RandomDomains

# Points per evaluation when rasterizing (bounds GPU memory).
RASTER_CHUNK = 1 << 18
LOG_TWO = math.log(2.0)


def log_flux(output: torch.Tensor, log_scale: torch.Tensor, activation: str) -> torch.Tensor:
    """Log-flux from a decoder output: ``b + o`` (exp) or ``b + log(softplus(o) / log 2)`` (softplus).

    Both equal ``b`` at ``o = 0``; under softplus the flux grows linearly in
    ``o`` instead of exponentially. Host float64.
    """
    if activation == "softplus":
        output = torch.log(torch.nn.functional.softplus(output) / LOG_TWO)
    return (output + log_scale).to("cpu", torch.float64)


class Field(Protocol):
    log_scale: torch.Tensor

    def parameters(self) -> list[torch.Tensor]: ...

    def parameter_groups(self) -> list[dict]: ...

    def log_values(self, points: np.ndarray) -> torch.Tensor: ...

    def values(self, points: np.ndarray) -> torch.Tensor: ...

    def state(self) -> list[torch.Tensor]: ...

    def load(self, state: list[torch.Tensor]) -> None: ...


@dataclass
class FieldOutcome:
    """What one stream's fit produced: recorded parameters by checkpoint and per-batch readings."""

    snapshots: dict[int, list[torch.Tensor]]
    prequential: float
    readings: dict[str, list[float]] = field(default_factory=dict)
    prequential_by_count: dict[int, float] = field(default_factory=dict)


class FieldFitter:
    """One stream's fit of a field from its first photon."""

    def __init__(self, objective: ObjectiveConfig, training: FieldTrainingConfig, field_: Field,
                 stream: PhotonStream, checkpoints: tuple[int, ...], domains: RandomDomains,
                 score: bool = False) -> None:
        if objective.reference != "uniform":
            raise ValueError("a field fitted from the first photon has no initial photons for a pilot reference")
        self.objective_config, self.training, self.field = objective, training, field_
        self.stream, self.checkpoints, self.score = stream, checkpoints, score
        self.objective = build_objective(objective)
        self.reference = UniformReference()
        self.reference_rng = domains.stream("references")
        self.quadrature = sample_grid(training.quadrature_grid, 1)
        groups = field_.parameter_groups()
        self.parameter_optimizer = torch.optim.Adam(groups, betas=training.adam_betas, eps=training.adam_epsilon)
        self.base_rates = [group["lr"] for group in self.parameter_optimizer.param_groups]
        self.average = field_.state()
        self.received = 0
        self.photons = np.zeros((0, 2))
        self.batches_seen = 0
        self.skipped_steps = 0

    def batches(self) -> list[Batch]:
        """Consecutive batches from the first photon, cut at the checkpoints and the stream's end."""
        cuts = sorted({count for count in self.checkpoints if count > 0} | {len(self.stream.times)})
        batches, first = [], 0
        for cut in cuts:
            while first < cut:
                stop = min(first + self.training.batch_photons, cut)
                batches.append(Batch(first, stop))
                first = stop
        return batches

    def integral(self) -> torch.Tensor:
        """The field's integral over the unit square by the midpoint rule."""
        return self.field.values(self.quadrature).mean()

    def loss(self, photons: np.ndarray, weights: np.ndarray, mass: float, exposure: float = 1.0) -> torch.Tensor:
        terms = ObjectiveTerms(photon_field=self.field.values(photons), photon_weights=torch.as_tensor(weights),
                               photon_mass=mass, exposure=exposure)
        if self.objective.needs_quadrature:
            terms.integral = self.integral()
        if self.objective.needs_reference:
            count = reference_sample_count(self.objective_config, len(photons))
            points = self.reference.sample(count, self.reference_rng)
            terms.photon_reference = torch.as_tensor(self.reference.density(photons))
            terms.reference_field = self.field.values(points)
            terms.reference_density = torch.as_tensor(self.reference.density(points))
        return self.objective.loss(terms)

    def step(self, photons: np.ndarray, weights: np.ndarray, mass: float, rate_scale: float,
             exposure: float = 1.0) -> None:
        self.parameter_optimizer.zero_grad(set_to_none=True)
        value = self.loss(photons, weights, mass, exposure)
        value.backward()
        gradients = [parameter.grad for parameter in self.field.parameters() if parameter.grad is not None]
        if not (math.isfinite(float(value.detach())) and all(bool(torch.isfinite(g).all()) for g in gradients)):
            self.skipped_steps += 1
            return
        for gradient in gradients:
            gradient.mul_(1.0 / mass)
        for group, rate in zip(self.parameter_optimizer.param_groups, self.base_rates):
            group["lr"] = rate * rate_scale
        self.parameter_optimizer.step()

    def prequential_score(self, batch: Batch) -> float:
        """Poisson log-likelihood of a batch on its time interval, under the current field."""
        photons = self.stream.positions[batch.first:batch.stop]
        interval = self.stream.elapsed(batch.stop) - self.stream.elapsed(batch.first)
        with torch.no_grad():
            return float(self.field.log_values(photons).sum() - interval * self.integral())

    def receive(self, batch: Batch) -> float:
        if self.training.weighting == "exposure":
            return self.receive_with_exposure(batch)
        score = self.prequential_score(batch) if self.score and self.batches_seen else 0.0
        photons = self.stream.positions[batch.first:batch.stop]
        mass = self.stream.flux_estimate(batch.first if batch.first > 0 else batch.stop)
        if self.batches_seen == 0:
            with torch.no_grad():
                self.field.log_scale.fill_(math.log(mass))
        self.photons = np.vstack([self.photons, photons])
        self.received = batch.stop
        self.batches_seen += 1
        rate = (1.0 + (self.batches_seen - 1) / self.training.lr_decay_batches) ** -self.training.lr_decay_exponent
        if self.training.steps == "multiple":
            pooled = self.stream.flux_estimate(self.received)
            weights = np.full(len(self.photons), pooled / len(self.photons))
            for _ in range(self.training.multiple_steps):
                self.step(self.photons, weights, pooled, rate)
        else:
            weights = np.full(len(photons), mass / len(photons))
            for _ in range(1 if self.training.steps == "single" else self.training.multiple_steps):
                self.step(photons, weights, mass, rate)
        self.update_average()
        return score

    def receive_with_exposure(self, batch: Batch) -> float:
        """Unit photon weights, the reference term times the batch's duration (unbiased Bregman steps).

        Photon 1 only starts the clock; the scale starts at ``1 / t_2``, the
        unbiased count-over-time estimate of the first two photons, when the
        second photon arrives, and steps begin with it. NCE's reference scale
        is the field's current scale, fixed for the step.
        """
        start = max(batch.first, 1)
        if start >= batch.stop:
            return 0.0
        score = self.prequential_score(Batch(start, batch.stop)) if self.score and self.batches_seen else 0.0
        if self.batches_seen == 0:
            with torch.no_grad():
                self.field.log_scale.fill_(math.log(1.0 / self.stream.elapsed(2)))
        photons = self.stream.positions[start:batch.stop]
        exposure = self.stream.elapsed(batch.stop) - self.stream.elapsed(start)
        self.photons = np.vstack([self.photons, photons])
        self.received = batch.stop
        self.batches_seen += 1
        rate = (1.0 + (self.batches_seen - 1) / self.training.lr_decay_batches) ** -self.training.lr_decay_exponent
        scale = float(torch.exp(self.field.log_scale.detach()))
        if self.training.steps == "multiple":
            exposure_so_far = self.stream.elapsed(self.received) - self.stream.elapsed(1)
            for _ in range(self.training.multiple_steps):
                self.step(self.photons, np.ones(len(self.photons)), scale, rate, exposure_so_far)
        else:
            for _ in range(1 if self.training.steps == "single" else self.training.multiple_steps):
                self.step(photons, np.ones(len(photons)), scale, rate, exposure)
        self.update_average()
        return score

    def update_average(self) -> None:
        """Move the recorded average toward the live parameters.

        The average starts from the live parameters after the first step,
        once the scale has been set from the photons, and its decay ramps
        up as ``min(ema_decay, (1 + t) / (10 + t))`` over the step count.
        """
        # The decay ramps up with the step count, min(d, (1 + t) / (10 + t)), so
        # a long average does not carry the first steps' states.
        decay = min(self.training.ema_decay, (1.0 + self.batches_seen) / (10.0 + self.batches_seen))
        live = self.field.state()
        if self.training.ema_decay == 0.0 or self.batches_seen <= 1:
            self.average = live
            return
        for averaged, value in zip(self.average, live):
            averaged.lerp_(value, 1.0 - decay)

    def run(self) -> FieldOutcome:
        """Fit every batch; record the parameters and the cumulative prequential score at each checkpoint."""
        snapshots, cumulative, total = {}, {}, 0.0
        readings: dict[str, list[float]] = {"prequential": []}
        for batch in self.batches():
            score = self.receive(batch)
            total += score
            readings["prequential"].append(score)
            if batch.stop in self.checkpoints:
                snapshots[batch.stop] = [tensor.clone() for tensor in self.average]
                cumulative[batch.stop] = total
        readings["skipped_steps"] = [float(self.skipped_steps)]
        return FieldOutcome(snapshots, total, readings, cumulative)


def rasterize_field(field_: Field, state: list[torch.Tensor], resolution: int, supersample: int) -> np.ndarray:
    """Pixel averages of a recorded field (loads ``state`` into ``field_``)."""
    field_.load(state)
    points = sample_grid(resolution, supersample)
    with torch.no_grad():
        values = np.concatenate([field_.values(points[start:start + RASTER_CHUNK]).numpy()
                                 for start in range(0, len(points), RASTER_CHUNK)])
    return values.reshape(resolution, supersample, resolution, supersample).mean(axis=(1, 3))
