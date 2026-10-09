"""Gradient fitting of the Voronoi-corner mesh, and its fit to the true image.

``MeshFitter`` runs one stream. The initial Voronoi fit is computed from the
first ``initial_count`` photons all at once, with their exposure the arrival
time of the last of them. The later photons arrive in batches of
``batch_photons`` (cut at the checkpoints); each batch is scored under the
current mesh (the prequential score), joins the photons, and updates corner
positions and log-colors by the configured step program:

- ``single``: one step on the batch's photons;
- ``batch-multiple``: ``multiple_steps`` steps on the batch's photons;
- ``multiple``: ``multiple_steps`` steps on all photons received so far;
- ``lbfgs``: L-BFGS iterations on all photons received so far;
- ``exact``: one position step on the batch, then the maximum-likelihood
  colors on all photons so far solved by EM with the corners fixed.

Weights (``OptimizerConfig.weighting``, concept: unbiased weighting):
``exposure`` weighs each photon by one and multiplies the reference (or
integral) term by the batch's duration, so the expected step is
proportional to the population gradient; photons pooled over the stream
take the exposure since the initial photons. ``earlier-flux`` weighs each
photon by ``W / k`` with ``W`` the earlier photons' count over their time,
which is biased by ``n / (n - 1)``. The update rule is
Adam or momentum SGD (on the objective divided by the flux estimate); the
step size decays as ``(1 + t / t0) ** -kappa`` over the batch index.

Every displacement passes through ``limit_displacement`` so cells stay
convex. Topology rounds (neighbor exchanges, merges) run every
``interval_batches``; divisions promote arriving photons by independent
thinning with probability ``pi``, and a promoted batch's kept photons are
weighted by ``W / (k (1 - pi))`` (Horvitz-Thompson).

The mesh is recorded at every checkpoint (photon count) for scoring.

Random domains: ``references`` (reference samples), ``moves`` (promotion
and topology candidates), ``ground-truth`` (pixel subsets of the ground-truth
fit). The photon stream is read, never drawn here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from src.apps.photon_flux.config import GroundTruthMethod, MeshGradientMethod, OptimizerConfig
from src.apps.photon_flux.mesh import (
    CornerMesh, QuadratureRule, divided, exchanged, field_integral, field_values,
    initial_voronoi_fit, limit_displacement, locate,
    locate_in_initial_mesh, mean_value_weights, merged, quadrature_nodes, walk)
from src.apps.photon_flux.neighbors import NearestPointIndex
from src.apps.photon_flux.objectives import (
    REFERENCE_FACTORIES, ObjectiveTerms, build_objective, reference_sample_count)
from src.apps.photon_flux.photons import Batch, PhotonStream
from src.core.training.schedules import LearningRateSchedule
from src.core.utils.randomness import RandomDomains


ADAM_EPSILON = 1e-8
ARMIJO = 1e-4


@dataclass
class AdamState:
    """Adam moments of the scaled corner positions and the log-colors."""

    position_first: np.ndarray
    position_second: np.ndarray
    color_first: np.ndarray
    color_second: np.ndarray
    betas: tuple[float, float] = (0.9, 0.99)
    epsilon: float = ADAM_EPSILON
    steps: int = 0

    @classmethod
    def zeros(cls, corners: int, betas: tuple[float, float] = (0.9, 0.99),
              epsilon: float = ADAM_EPSILON) -> "AdamState":
        return cls(np.zeros((corners, 2)), np.zeros((corners, 2)), np.zeros(corners), np.zeros(corners),
                   betas, epsilon)

    def extend(self, corners: int) -> None:
        """Give corners added by a topology move zero moments."""
        extra = corners - len(self.color_first)
        if extra > 0:
            self.position_first = np.vstack([self.position_first, np.zeros((extra, 2))])
            self.position_second = np.vstack([self.position_second, np.zeros((extra, 2))])
            self.color_first = np.append(self.color_first, np.zeros(extra))
            self.color_second = np.append(self.color_second, np.zeros(extra))

    def update(self, position_gradient: np.ndarray, color_gradient: np.ndarray,
               gradient_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """Unit-rate Adam directions for positions and colors.

        Gradients are multiplied by ``gradient_scale`` (one over the flux
        estimate) first, so that ``epsilon`` is scale-free.
        """
        b1, b2 = self.betas
        position_gradient = position_gradient * gradient_scale
        color_gradient = color_gradient * gradient_scale
        self.steps += 1
        self.position_first = b1 * self.position_first + (1 - b1) * position_gradient
        self.position_second = b2 * self.position_second + (1 - b2) * position_gradient ** 2
        self.color_first = b1 * self.color_first + (1 - b1) * color_gradient
        self.color_second = b2 * self.color_second + (1 - b2) * color_gradient ** 2
        c1, c2 = 1 - b1 ** self.steps, 1 - b2 ** self.steps
        position_step = (self.position_first / c1) / (np.sqrt(self.position_second / c2) + self.epsilon)
        color_step = (self.color_first / c1) / (np.sqrt(self.color_second / c2) + self.epsilon)
        return position_step, color_step


@dataclass
class MomentumState:
    """Heavy-ball momentum on the gradient divided by the flux estimate."""

    position_velocity: np.ndarray
    color_velocity: np.ndarray
    momentum: float = 0.9

    @classmethod
    def zeros(cls, corners: int, momentum: float = 0.9) -> "MomentumState":
        return cls(np.zeros((corners, 2)), np.zeros(corners), momentum)

    def extend(self, corners: int) -> None:
        extra = corners - len(self.color_velocity)
        if extra > 0:
            self.position_velocity = np.vstack([self.position_velocity, np.zeros((extra, 2))])
            self.color_velocity = np.append(self.color_velocity, np.zeros(extra))

    def update(self, position_gradient: np.ndarray, color_gradient: np.ndarray,
               gradient_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        self.position_velocity = self.momentum * self.position_velocity + position_gradient * gradient_scale
        self.color_velocity = self.momentum * self.color_velocity + color_gradient * gradient_scale
        return self.position_velocity, self.color_velocity


class ExponentialColors:
    """Colors ``c = exp(v)``: the parameter is the mesh's log-color."""

    def parameters(self, log_colors: np.ndarray) -> np.ndarray:
        return log_colors.copy()

    def log_colors(self, parameters: np.ndarray) -> np.ndarray:
        return parameters.copy()

    def gradient(self, parameters: np.ndarray, log_color_gradient: np.ndarray) -> np.ndarray:
        return log_color_gradient


class SoftplusColors:
    """Colors ``c = log(1 + exp(v))``; gradients follow by the chain rule through ``log c``."""

    def parameters(self, log_colors: np.ndarray) -> np.ndarray:
        colors = np.exp(log_colors)
        # Inverse softplus, written to stay accurate for small and large colors.
        return colors + np.log(-np.expm1(-colors))

    def log_colors(self, parameters: np.ndarray) -> np.ndarray:
        return np.log(np.logaddexp(0.0, parameters))

    def gradient(self, parameters: np.ndarray, log_color_gradient: np.ndarray) -> np.ndarray:
        sigmoid = 0.5 * (1.0 + np.tanh(0.5 * parameters))
        return log_color_gradient * sigmoid / np.logaddexp(0.0, parameters)


COLOR_PARAMETERIZATIONS = {"exp": ExponentialColors, "softplus": SoftplusColors}


def build_update_rule(optimizer: OptimizerConfig, corners: int):
    """The optimizer's update rule (resolved once, before fitting)."""
    factories = {
        "adam": lambda: AdamState.zeros(corners, optimizer.adam_betas, optimizer.adam_epsilon),
        "momentum": lambda: MomentumState.zeros(corners, optimizer.momentum),
    }
    return factories[optimizer.update_rule]()


@dataclass
class ReferenceSet:
    """Reference samples with their density, located in the current mesh."""

    points: np.ndarray
    density: np.ndarray
    cells: np.ndarray


@dataclass
class Weighting:
    """How one objective evaluation weighs its photons (concept: unbiased weighting).

    Attributes:
        weights: Per-photon weights.
        exposure: The factor on the reference (or integral) term.
        mass: NCE's reference scale, fixed for the evaluation.
    """

    weights: np.ndarray
    exposure: float
    mass: float


@dataclass
class FitOutcome:
    """What one stream's fit produced.

    Attributes:
        mesh: The final mesh.
        snapshots: The mesh at each checkpoint, by photon count.
        prequential: Sum over batches of each batch's Poisson log-likelihood
            under the mesh fitted before it arrived.
        readings: Per-batch cell count, smallest cell area and score.
    """

    mesh: CornerMesh
    snapshots: dict[int, CornerMesh]
    prequential: float
    readings: dict[str, list[float]] = field(default_factory=dict)


class MeshFitter:
    """The gradient-fitting lifecycle of one photon stream."""

    def __init__(self, method: MeshGradientMethod, stream: PhotonStream,
                 checkpoints: tuple[int, ...], domains: RandomDomains, score: bool = True) -> None:
        self.score = score
        self.method = method
        self.stream = stream
        self.checkpoints = checkpoints
        self.optimizer = method.optimizer
        self.topology = method.topology
        self.objective = build_objective(method.objective)
        self.rule = QuadratureRule.build(method.mesh.quadrature_subdivisions)
        self.reference_rng = domains.stream("references")
        self.moves_rng = domains.stream("moves")

        initial = stream.initial_photons
        self.initial_count = len(initial)
        self.mesh = initial_voronoi_fit(initial, stream.elapsed(self.initial_count))
        self.sites = NearestPointIndex(initial, approximate=True)
        self.mesh_moved = False
        self.spacing = 1.0 / math.sqrt(len(initial))
        self.reference = REFERENCE_FACTORIES[method.objective.reference](initial)
        self.update_rule = build_update_rule(self.optimizer, self.mesh.corner_count)
        self.colors = COLOR_PARAMETERIZATIONS[self.optimizer.color_parameterization]()
        self.average = self.mesh.copy()
        self.lbfgs_history: list[tuple[np.ndarray, np.ndarray]] = []

        self.photons = np.zeros((0, 2))
        self.photon_cells = np.zeros(0, np.int64)
        self.photon_reference = np.zeros(0)
        self.received = self.initial_count
        self.batches_seen = 0
        self.skipped_steps = 0

    # Field evaluation --------------------------------------------------------

    def _tensors(self, mesh: CornerMesh, requires_grad: bool) -> tuple[torch.Tensor, torch.Tensor]:
        return (torch.tensor(mesh.positions, requires_grad=requires_grad),
                torch.tensor(mesh.log_colors, requires_grad=requires_grad))

    def _locate(self, mesh: CornerMesh, points: np.ndarray) -> np.ndarray:
        if not self.mesh_moved and mesh is self.mesh:
            return locate_in_initial_mesh(mesh, self.sites, points)
        return locate(mesh, points)

    def flux_estimate(self) -> float:
        """Flux from all photons received so far: their count over their exposure."""
        return self.stream.flux_estimate(self.received)

    def draw_reference(self, mesh: CornerMesh, photon_count: int) -> ReferenceSet | None:
        """Fresh reference samples for one objective evaluation."""
        if not self.objective.needs_reference:
            return None
        count = reference_sample_count(self.method.objective, photon_count)
        points = self.reference.sample(count, self.reference_rng)
        return ReferenceSet(points, self.reference.density(points), self._locate(mesh, points))

    def field_at(self, mesh: CornerMesh, positions: torch.Tensor, log_colors: torch.Tensor,
                 cells: np.ndarray, points: np.ndarray) -> torch.Tensor:
        """The field at ``points`` located in ``cells``: corner colors by mean value coordinates."""
        return field_values(positions, log_colors, torch.as_tensor(mesh.padded),
                            torch.as_tensor(cells), torch.as_tensor(points))

    def field_total(self, mesh: CornerMesh, positions: torch.Tensor, log_colors: torch.Tensor) -> torch.Tensor:
        """The quadrature integral of the field over the square."""
        return field_integral(mesh, positions, log_colors, self.rule)

    def loss(self, mesh: CornerMesh, positions: torch.Tensor, log_colors: torch.Tensor,
             photons: np.ndarray, cells: np.ndarray, weighting: Weighting,
             photon_reference: np.ndarray, reference: ReferenceSet | None) -> torch.Tensor:
        """The objective over the given weighted photons."""
        terms = ObjectiveTerms(
            photon_field=self.field_at(mesh, positions, log_colors, cells, photons),
            photon_weights=torch.as_tensor(weighting.weights),
            photon_mass=weighting.mass, exposure=weighting.exposure)
        if self.objective.needs_quadrature:
            terms.integral = self.field_total(mesh, positions, log_colors)
        if reference is not None:
            terms.photon_reference = torch.as_tensor(photon_reference)
            terms.reference_field = self.field_at(mesh, positions, log_colors, reference.cells, reference.points)
            terms.reference_density = torch.as_tensor(reference.density)
        return self.objective.loss(terms)

    def pooled_weighting(self) -> Weighting:
        """The weighting of all photons received after the initial ones.

        ``exposure``: unit weights and the exposure of those photons on the
        reference term; ``earlier-flux``: weights ``W / n`` with ``W`` the
        current flux estimate.
        """
        count = len(self.photons)
        if self.optimizer.weighting == "exposure":
            exposure = self.stream.elapsed(self.received) - self.stream.elapsed(self.initial_count)
            return Weighting(np.ones(count), exposure, self.flux_estimate())
        return Weighting(np.full(count, self.flux_estimate() / max(count, 1)), 1.0, self.flux_estimate())

    def batch_weighting(self, batch: Batch, kept: int, thinning: float) -> Weighting:
        """The weighting of one batch's ``kept`` photons (after promotion with probability ``thinning``).

        ``exposure``: weights ``1 / (1 - thinning)`` (Horvitz-Thompson), the
        batch's duration on the reference term, NCE's scale from the photons
        before the batch, so the expected step is proportional to the
        population gradient. ``earlier-flux``: weights ``W / (k (1 -
        thinning))`` with ``W`` the earlier photons' count over their time
        (biased by ``n / (n - 1)``).
        """
        earlier_flux = self.stream.flux_estimate(batch.first)
        if self.optimizer.weighting == "exposure":
            duration = self.stream.elapsed(batch.stop) - self.stream.elapsed(batch.first)
            return Weighting(np.full(kept, 1.0 / (1.0 - thinning)), duration, earlier_flux)
        return Weighting(np.full(kept, earlier_flux / (batch.size * (1.0 - thinning))), 1.0, self.flux_estimate())

    def prequential_score(self, batch: Batch) -> float:
        """Poisson log-likelihood of a batch on its time interval, under the current mesh."""
        photons = self.stream.positions[batch.first:batch.stop]
        interval = self.stream.elapsed(batch.stop) - self.stream.elapsed(batch.first)
        positions, log_colors = self._tensors(self.mesh, requires_grad=False)
        with torch.no_grad():
            integral = float(self.field_total(self.mesh, positions, log_colors))
            cells = self._locate(self.mesh, photons)
            values = self.field_at(self.mesh, positions, log_colors, cells, photons).numpy()
        return float(np.log(values).sum() - interval * integral)

    # Updates ----------------------------------------------------------------

    def _gradients(self, photons: np.ndarray, cells: np.ndarray, weighting: Weighting,
                   photon_reference: np.ndarray, reference: ReferenceSet | None
                   ) -> tuple[float, np.ndarray, np.ndarray]:
        positions, log_colors = self._tensors(self.mesh, requires_grad=True)
        value = self.loss(self.mesh, positions, log_colors, photons, cells, weighting,
                          photon_reference, reference)
        value.backward()
        position_gradient = positions.grad.numpy() * self.mesh.free_mask
        if not self.optimizer.free_corners:
            position_gradient = np.zeros_like(position_gradient)
        return float(value.detach()), position_gradient, log_colors.grad.numpy()

    def _apply(self, displacement: np.ndarray, color_change: np.ndarray) -> None:
        limited = limit_displacement(self.mesh, displacement, self.method.mesh.step_fraction)
        if np.any(limited):
            self.mesh.positions = self.mesh.positions + limited
            self.mesh_moved = True
        self.mesh.log_colors = self.mesh.log_colors + color_change

    def step(self, photons: np.ndarray, cells: np.ndarray, weighting: Weighting,
             photon_reference: np.ndarray, rate_scale: float, colors: bool = True) -> None:
        """One update of the configured rule on the given weighted photons."""
        reference = self.draw_reference(self.mesh, len(photons))
        value, position_gradient, color_gradient = self._gradients(
            photons, cells, weighting, photon_reference, reference)
        if not (np.isfinite(value) and np.isfinite(position_gradient).all()
                and np.isfinite(color_gradient).all()):
            # A diverged objective leaves the mesh unchanged; the count is a reading.
            self.skipped_steps += 1
            return
        parameters = self.colors.parameters(self.mesh.log_colors)
        position_step, color_step = self.update_rule.update(
            position_gradient * self.spacing, self.colors.gradient(parameters, color_gradient),
            1.0 / self.flux_estimate())
        displacement = -rate_scale * self.optimizer.position_lr * self.spacing * position_step
        color_change = -rate_scale * self.optimizer.color_lr * color_step if colors else 0.0 * color_step
        log_colors = self.colors.log_colors(parameters + color_change)
        self._apply(displacement, log_colors - self.mesh.log_colors)

    def exact_colors(self) -> None:
        """Maximum-likelihood colors on all photons so far, corners fixed, by EM."""
        weighting = self.pooled_weighting()
        log_colors, _ = em_colors(self.mesh, self.photons, weighting.weights / weighting.exposure, self.rule,
                                  self.optimizer.exact_iterations)
        # Corners without supporting photons have maximum-likelihood color
        # zero; a floor far below the scale keeps later log-color steps finite.
        floor = math.log(1e-12) + float(np.max(log_colors))
        self.mesh.log_colors = np.maximum(log_colors, floor)

    def lbfgs_iterations(self) -> None:
        """L-BFGS on all photons received so far, one reference set per batch."""
        reference = self.draw_reference(self.mesh, len(self.photons))
        weighting = self.pooled_weighting()

        def evaluate(mesh: CornerMesh) -> tuple[float, np.ndarray, np.ndarray]:
            cells = walk(mesh, self.photons, self.photon_cells)
            reference_here = None if reference is None else ReferenceSet(
                reference.points, reference.density, walk(mesh, reference.points, reference.cells))
            positions, log_colors = self._tensors(mesh, requires_grad=True)
            value = self.loss(mesh, positions, log_colors, self.photons, cells, weighting,
                              self.photon_reference, reference_here)
            value.backward()
            position_gradient = positions.grad.numpy() * mesh.free_mask * self.spacing
            if not self.optimizer.free_corners:
                position_gradient = np.zeros_like(position_gradient)
            return float(value.detach()), position_gradient, log_colors.grad.numpy()

        value, position_gradient, color_gradient = evaluate(self.mesh)
        gradient = np.concatenate([position_gradient.ravel(), color_gradient])
        if not np.isfinite(gradient).all():
            self.skipped_steps += 1
            return
        for _ in range(self.optimizer.lbfgs_iterations):
            direction = -self._two_loop(gradient)
            slope = float(direction @ gradient)
            if slope >= 0.0:
                self.lbfgs_history.clear()
                direction, slope = -gradient, -float(gradient @ gradient)
            count = self.mesh.corner_count
            position_direction = direction[:2 * count].reshape(count, 2) * self.spacing
            # Each corner's displacement is limited separately, as in the
            # gradient programs: one closing triple must not stall every corner.
            step = 1.0
            accepted = None
            for _ in range(30):
                trial = self.mesh.copy()
                trial.positions = trial.positions + limit_displacement(
                    self.mesh, step * position_direction, self.method.mesh.step_fraction)
                trial.log_colors = trial.log_colors + step * direction[2 * count:]
                trial_value, trial_position_gradient, trial_color_gradient = evaluate(trial)
                if trial_value <= value + ARMIJO * step * slope:
                    accepted = trial
                    break
                step *= 0.5
            if accepted is None:
                return
            trial_gradient = np.concatenate([trial_position_gradient.ravel(), trial_color_gradient])
            s, y = step * direction, trial_gradient - gradient
            if s @ y > 1e-12:
                self.lbfgs_history.append((s, y))
                self.lbfgs_history = self.lbfgs_history[-self.optimizer.lbfgs_memory:]
            self.mesh.positions, self.mesh.log_colors = accepted.positions, accepted.log_colors
            self.mesh_moved = True
            self.photon_cells = walk(self.mesh, self.photons, self.photon_cells)
            value, gradient = trial_value, trial_gradient

    def _two_loop(self, gradient: np.ndarray) -> np.ndarray:
        q = gradient.copy()
        alphas = []
        for s, y in reversed(self.lbfgs_history):
            alpha = (s @ q) / (y @ s)
            alphas.append(alpha)
            q -= alpha * y
        if self.lbfgs_history:
            s, y = self.lbfgs_history[-1]
            q *= (s @ y) / (y @ y)
        for (s, y), alpha in zip(self.lbfgs_history, reversed(alphas)):
            beta = (y @ q) / (y @ s)
            q += (alpha - beta) * s
        return q

    # Topology ---------------------------------------------------------------

    def update_average(self) -> None:
        """Move the averaged mesh toward the live one (``ema_decay``), keeping its cells convex."""
        decay = self.optimizer.ema_decay
        if decay == 0.0 or self.average.cell_count != self.mesh.cell_count:
            self.average = self.mesh.copy()
            return
        displacement = (1.0 - decay) * (self.mesh.positions - self.average.positions)
        self.average.positions = self.average.positions + limit_displacement(
            self.average, displacement, self.method.mesh.step_fraction)
        self.average.log_colors = decay * self.average.log_colors + (1.0 - decay) * self.mesh.log_colors

    def _replace_mesh(self, mesh: CornerMesh) -> None:
        self.average = mesh.copy()
        self.mesh = mesh
        self.mesh_moved = True
        self.update_rule.extend(mesh.corner_count)
        self.lbfgs_history.clear()
        self.photon_cells = locate(mesh, self.photons)

    def _objective_value(self, mesh: CornerMesh, reference_points: np.ndarray | None) -> float:
        cells = locate(mesh, self.photons)
        reference = None if reference_points is None else ReferenceSet(
            reference_points, self.reference.density(reference_points),
            locate(mesh, reference_points))
        positions, log_colors = self._tensors(mesh, requires_grad=False)
        with torch.no_grad():
            return float(self.loss(mesh, positions, log_colors, self.photons, cells,
                                   self.pooled_weighting(), self.photon_reference, reference))

    def topology_round(self) -> None:
        """Neighbor exchanges and merges by the configured rules."""
        if self.topology.exchange_rule == "length":
            edges = self.mesh.interior_edges()
            lengths = np.array([np.linalg.norm(self.mesh.positions[a] - self.mesh.positions[b])
                                for a, b in edges])
            threshold = self.topology.exchange_length_fraction * lengths.mean()
            for (a, b), length in zip(edges, lengths):
                if length < threshold:
                    candidate = exchanged(self.mesh, a, b)
                    if candidate is not None:
                        self._replace_mesh(candidate)
        moves = []
        if self.topology.exchange_rule == "objective":
            moves.append(exchanged)
        if self.topology.merges:
            moves.append(merged)
        if not moves or not len(self.photons):
            return
        reference_points = None
        if self.objective.needs_reference:
            count = reference_sample_count(self.method.objective, len(self.photons))
            reference_points = self.reference.sample(count, self.reference_rng)
        current = self._objective_value(self.mesh, reference_points)
        for move in moves:
            edges = self.mesh.interior_edges()
            picks = self.moves_rng.choice(len(edges), size=min(len(edges), self.topology.candidates_per_round),
                                          replace=False)
            for pick in picks:
                edges_now = self.mesh.interior_edges()
                if pick >= len(edges_now):
                    continue
                a, b = edges_now[pick]
                candidate = move(self.mesh, a, b)
                if candidate is None:
                    continue
                value = self._objective_value(candidate, reference_points)
                if value < current:
                    self._replace_mesh(candidate)
                    current = value

    def promotion_probability(self) -> float:
        """``pi`` such that the cell count follows ``M (n / M) ** beta``."""
        beta = self.topology.division_exponent
        return min(1.0, beta * (self.received / self.initial_count) ** (beta - 1.0))

    def promote(self, photons: np.ndarray, probability: float) -> np.ndarray:
        """Divide cells at promoted photons; return the kept photons."""
        promoted = self.moves_rng.random(len(photons)) < probability
        for photon in photons[promoted]:
            cell = int(locate(self.mesh, photon[None, :])[0])
            center = self.mesh.positions[self.mesh.cells[cell]].mean(axis=0)
            offset = photon - center
            length = np.linalg.norm(offset)
            if length < 1e-12:
                continue
            result = divided(self.mesh, cell, 0.5 * (photon + center), offset / length)
            if result is not None:
                self._replace_mesh(result[0])
        return photons[~promoted]

    # Lifecycle --------------------------------------------------------------

    def receive(self, batch: Batch) -> float:
        """Score, add and fit one batch; returns its prequential score (zero unless scoring)."""
        score = self.prequential_score(batch) if self.score else 0.0
        photons = self.stream.positions[batch.first:batch.stop]
        self.received = batch.stop
        thinning = 0.0
        if self.topology.divisions:
            thinning = self.promotion_probability()
            photons = self.promote(photons, thinning)
        weighting = self.batch_weighting(batch, len(photons), thinning)
        cells = self._locate(self.mesh, photons)
        references = self.reference.density(photons)
        self.photons = np.vstack([self.photons, photons])
        self.photon_cells = np.concatenate([self.photon_cells, cells])
        self.photon_reference = np.concatenate([self.photon_reference, references])
        self.batches_seen += 1

        rate = (1.0 + (self.batches_seen - 1) / self.optimizer.lr_decay_batches) ** -self.optimizer.lr_decay_exponent
        program = self.optimizer.steps
        if program in ("single", "batch-multiple"):
            repeats = 1 if program == "single" else self.optimizer.multiple_steps
            for _ in range(repeats):
                cells = walk(self.mesh, photons, cells)
                self.step(photons, cells, weighting, references, rate)
        elif program == "multiple":
            for _ in range(self.optimizer.multiple_steps):
                self.photon_cells = walk(self.mesh, self.photons, self.photon_cells)
                self.step(self.photons, self.photon_cells, self.pooled_weighting(), self.photon_reference, rate)
        elif program == "lbfgs":
            self.lbfgs_iterations()
        else:
            self.step(photons, cells, weighting, references, rate, colors=False)
            self.photon_cells = walk(self.mesh, self.photons, self.photon_cells)
            if len(self.photons):
                self.exact_colors()
        self.photon_cells = walk(self.mesh, self.photons, self.photon_cells)
        if self.topology.any_moves and self.batches_seen % self.topology.interval_batches == 0:
            self.topology_round()
        self.update_average()
        return score

    def run(self) -> FitOutcome:
        """Fit every batch in order, recording the mesh at each checkpoint."""
        readings: dict[str, list[float]] = {"cells": [], "smallest_area": [], "prequential": []}
        snapshots = {}
        if self.initial_count in self.checkpoints:
            snapshots[self.initial_count] = self.snapshot()
        total = 0.0
        for batch in self.stream.batches(self.optimizer.batch_photons, self.checkpoints):
            score = self.receive(batch)
            total += score
            readings["cells"].append(self.mesh.cell_count)
            readings["smallest_area"].append(float(self.mesh.areas().min()))
            readings["prequential"].append(score)
            if batch.stop in self.checkpoints:
                snapshots[batch.stop] = self.snapshot()
        readings["skipped_steps"] = [float(self.skipped_steps)]
        return FitOutcome(self.snapshot(), snapshots, total, readings)

    def snapshot(self) -> CornerMesh:
        """The recorded state at a checkpoint: the (averaged) mesh."""
        return self.average.copy()


def fit_mesh(method: MeshGradientMethod, stream: PhotonStream, checkpoints: tuple[int, ...],
             domains: RandomDomains, score: bool = True) -> FitOutcome:
    """Run the gradient workflow on one stream (``score``: compute the prequential score)."""
    return MeshFitter(method, stream, checkpoints, domains, score).run()


def basis_integrals(mesh: CornerMesh, rule: QuadratureRule) -> np.ndarray:
    """Quadrature integral of every corner's mean value basis function, ``(K,)``."""
    positions = torch.as_tensor(mesh.positions)
    with torch.no_grad():
        nodes, weights, node_cells = quadrature_nodes(mesh, positions, rule)
        basis, corners = mean_value_weights(positions, torch.as_tensor(mesh.padded), node_cells, nodes)
    integrals = np.zeros(mesh.corner_count)
    np.add.at(integrals, corners.numpy().ravel(), (basis * weights[:, None]).numpy().ravel())
    return integrals


def em_colors(mesh: CornerMesh, photons: np.ndarray, weights: np.ndarray, rule: QuadratureRule,
              iterations: int) -> tuple[np.ndarray, float]:
    """Maximum-likelihood corner colors with corners fixed, by EM.

    With corners fixed the field is linear in the colors ``c`` and the
    objective ``sum_k c_k int phi_k - sum_i w_i log F(x_i)`` is convex in
    them; EM for the Poisson linear model,
    ``c_k <- c_k / int phi_k * sum_i w_i phi_k(x_i) / F(x_i)``, ascends the
    likelihood monotonically. Corners outside every cell keep their colors.
    Returns the log-colors and the KKT residual
    ``max_k c_k |d objective / d c_k| / int phi_k``.
    """
    integrals = basis_integrals(mesh, rule)
    cells = locate(mesh, photons)
    positions = torch.as_tensor(mesh.positions)
    with torch.no_grad():
        basis, corners = mean_value_weights(positions, torch.as_tensor(mesh.padded),
                                            torch.as_tensor(cells), torch.as_tensor(photons))
    basis, corners = basis.numpy(), corners.numpy()
    colors = np.exp(mesh.log_colors)
    used = integrals > 0.0

    def responsibilities(current: np.ndarray) -> np.ndarray:
        field_at_photons = (basis * current[corners]).sum(axis=1)
        totals = np.zeros(mesh.corner_count)
        np.add.at(totals, corners.ravel(), (basis * (weights / field_at_photons)[:, None]).ravel())
        return totals

    for _ in range(iterations):
        colors[used] = colors[used] * responsibilities(colors)[used] / integrals[used]
    gradient = integrals - responsibilities(colors)
    residual = float(np.max((colors * np.abs(gradient))[used] / integrals[used]))
    with np.errstate(divide="ignore"):
        return np.log(colors), residual


def fit_ground_truth(method: GroundTruthMethod, stream: PhotonStream, true_flux: np.ndarray,
                     domains: RandomDomains) -> CornerMesh:
    """Fit the stream's initial mesh to the true image by least squares.

    The topology is the initial fit's; corners and colors minimize the
    squared error at random pixel centers, normalized by the mean squared
    flux, under a cosine-annealed Adam schedule.
    """
    fit = method.fit
    initial = stream.initial_photons
    mesh = initial_voronoi_fit(initial, stream.elapsed(len(initial)))
    spacing = 1.0 / math.sqrt(len(initial))
    resolution = true_flux.shape[0]
    rng = domains.stream("ground-truth")
    schedule = LearningRateSchedule(warmup_iters=0, peak_factor=1.0, min_factor=0.02)
    adam = AdamState.zeros(mesh.corner_count)
    scale = float((true_flux ** 2).mean())
    for step in range(fit.steps):
        pixels = rng.integers(resolution * resolution, size=fit.pixels_per_step)
        rows, columns = np.divmod(pixels, resolution)
        points = np.stack([(columns + 0.5) / resolution, (rows + 0.5) / resolution], axis=1)
        cells = locate(mesh, points)
        positions = torch.tensor(mesh.positions, requires_grad=True)
        log_colors = torch.tensor(mesh.log_colors, requires_grad=True)
        values = field_values(positions, log_colors, torch.as_tensor(mesh.padded),
                              torch.as_tensor(cells), torch.as_tensor(points))
        loss = ((values - torch.as_tensor(true_flux[rows, columns])) ** 2).mean() / scale
        loss.backward()
        position_step, color_step = adam.update(
            positions.grad.numpy() * mesh.free_mask * spacing, log_colors.grad.numpy())
        rate = schedule.factor(step, fit.steps)
        displacement = -rate * fit.position_lr * spacing * position_step
        mesh.positions = mesh.positions + limit_displacement(mesh, displacement, method.mesh.step_fraction)
        mesh.log_colors = mesh.log_colors - rate * fit.color_lr * color_step
    return mesh
