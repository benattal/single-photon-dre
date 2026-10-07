"""Gradient fitting of the Voronoi-corner mesh, and its fit to the true image.

``MeshFitter`` runs one stream. The initial Voronoi fit is computed from the
initial period's photons all at once; then each subsequent period is scored
under the current mesh (the prequential score), joins the photons, and
updates the corner positions and log-colors by the configured step program:

- ``single``: one Adam step on the period's photons, each weighted by one
  over the period's exposure, with the learning rate scaled by the period's
  duration over the mean duration so far (inverse-variance weighting: every
  photon pulls equally);
- ``multiple``: Adam steps on all photons received so far, each weighted by
  one over their total exposure;
- ``lbfgs``: L-BFGS iterations on all photons received so far.

Every displacement passes through ``limit_displacement`` so cells stay
convex. Topology rounds (neighbor exchanges, merges) run every
``interval_periods``; divisions promote arriving photons by independent
thinning with a known probability, and the kept photons' weights use the
effective exposure ``sum_b (1 - pi_b) tau_b``.

Random domains: ``references`` (reference samples), ``moves`` (promotion
and topology candidates), ``ground-truth`` (pixel subsets of the ground-truth
fit). Photon and exposure streams are read, never drawn here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from src.apps.photon_flux.config import GroundTruthMethod, MeshGradientMethod
from src.apps.photon_flux.mesh import (
    CornerMesh, QuadratureRule, divided, exchanged, field_integral, field_values,
    initial_voronoi_fit, largest_joint_step, limit_displacement, locate,
    locate_in_initial_mesh, mean_value_weights, merged, quadrature_nodes, walk)
from src.apps.photon_flux.neighbors import NearestPointIndex
from src.apps.photon_flux.objectives import (
    REFERENCE_FACTORIES, ObjectiveTerms, build_objective, reference_sample_count)
from src.apps.photon_flux.photons import PhotonStream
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
    steps: int = 0

    @classmethod
    def zeros(cls, corners: int) -> "AdamState":
        return cls(np.zeros((corners, 2)), np.zeros((corners, 2)),
                   np.zeros(corners), np.zeros(corners))

    def extend(self, corners: int) -> None:
        """Give corners added by a topology move zero moments."""
        extra = corners - len(self.color_first)
        if extra > 0:
            self.position_first = np.vstack([self.position_first, np.zeros((extra, 2))])
            self.position_second = np.vstack([self.position_second, np.zeros((extra, 2))])
            self.color_first = np.append(self.color_first, np.zeros(extra))
            self.color_second = np.append(self.color_second, np.zeros(extra))

    def update(self, position_gradient: np.ndarray, color_gradient: np.ndarray,
               betas: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        """Unit-rate Adam directions for positions and colors."""
        b1, b2 = betas
        self.steps += 1
        self.position_first = b1 * self.position_first + (1 - b1) * position_gradient
        self.position_second = b2 * self.position_second + (1 - b2) * position_gradient ** 2
        self.color_first = b1 * self.color_first + (1 - b1) * color_gradient
        self.color_second = b2 * self.color_second + (1 - b2) * color_gradient ** 2
        c1, c2 = 1 - b1 ** self.steps, 1 - b2 ** self.steps
        position_step = (self.position_first / c1) / (np.sqrt(self.position_second / c2) + ADAM_EPSILON)
        color_step = (self.color_first / c1) / (np.sqrt(self.color_second / c2) + ADAM_EPSILON)
        return position_step, color_step


@dataclass
class ReferenceSet:
    """Reference samples with their density, located in the current mesh."""

    points: np.ndarray
    density: np.ndarray
    cells: np.ndarray


@dataclass
class FitOutcome:
    """What one stream's fit produced.

    Attributes:
        mesh: The final mesh.
        prequential: Sum over subsequent periods of each period's Poisson
            log-likelihood under the mesh fitted before it arrived.
        readings: Per-period cell count, smallest cell area and score.
    """

    mesh: CornerMesh
    prequential: float
    readings: dict[str, list[float]] = field(default_factory=dict)


class MeshFitter:
    """The gradient-fitting lifecycle of one photon stream."""

    def __init__(self, method: MeshGradientMethod, stream: PhotonStream,
                 domains: RandomDomains) -> None:
        self.method = method
        self.stream = stream
        self.optimizer = method.optimizer
        self.topology = method.topology
        self.objective = build_objective(method.objective)
        self.rule = QuadratureRule.build(method.mesh.quadrature_subdivisions)
        self.reference_rng = domains.stream("references")
        self.moves_rng = domains.stream("moves")

        initial = stream.period_positions(0)
        self.initial_exposure = float(stream.durations[0])
        self.mesh = initial_voronoi_fit(initial, self.initial_exposure)
        self.sites = NearestPointIndex(initial, approximate=True)
        self.mesh_moved = False
        self.spacing = 1.0 / math.sqrt(len(initial))
        self.reference = REFERENCE_FACTORIES[method.objective.reference](initial)
        self.adam = AdamState.zeros(self.mesh.corner_count)
        self.lbfgs_history: list[tuple[np.ndarray, np.ndarray]] = []

        self.photons = np.zeros((0, 2))
        self.photon_cells = np.zeros(0, np.int64)
        self.photon_reference = np.zeros(0)
        self.effective_exposure = 0.0
        self.received = len(initial)
        self.received_exposure = self.initial_exposure
        self.periods_seen = 0
        self.duration_sum = 0.0

    # Field evaluation --------------------------------------------------------

    def _tensors(self, mesh: CornerMesh, requires_grad: bool) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.tensor(mesh.positions, requires_grad=requires_grad)
        log_colors = torch.tensor(mesh.log_colors, requires_grad=requires_grad)
        return positions, log_colors

    def _locate(self, mesh: CornerMesh, points: np.ndarray) -> np.ndarray:
        if not self.mesh_moved and mesh is self.mesh:
            return locate_in_initial_mesh(mesh, self.sites, points)
        return locate(mesh, points)

    def draw_reference(self, mesh: CornerMesh, photon_count: int) -> ReferenceSet | None:
        """Fresh reference samples for one objective evaluation."""
        if not self.objective.needs_reference:
            return None
        count = reference_sample_count(self.method.objective, photon_count)
        points = self.reference.sample(count, self.reference_rng)
        return ReferenceSet(points, self.reference.density(points), self._locate(mesh, points))

    def loss(self, mesh: CornerMesh, positions: torch.Tensor, log_colors: torch.Tensor,
             photons: np.ndarray, cells: np.ndarray, weights: np.ndarray,
             photon_reference: np.ndarray, reference: ReferenceSet | None) -> torch.Tensor:
        """The objective over the given weighted photons."""
        padded = torch.as_tensor(mesh.padded)
        terms = ObjectiveTerms(
            photon_field=field_values(positions, log_colors, padded,
                                      torch.as_tensor(cells), torch.as_tensor(photons)),
            photon_weights=torch.as_tensor(weights),
            photon_mass=self.received / self.received_exposure)
        if self.objective.needs_quadrature:
            terms.integral = field_integral(mesh, positions, log_colors, self.rule)
        if reference is not None:
            terms.photon_reference = torch.as_tensor(photon_reference)
            terms.reference_field = field_values(
                positions, log_colors, padded, torch.as_tensor(reference.cells),
                torch.as_tensor(reference.points))
            terms.reference_density = torch.as_tensor(reference.density)
        return self.objective.loss(terms)

    def pooled_weights(self) -> np.ndarray:
        return np.full(len(self.photons), 1.0 / self.effective_exposure)

    def prequential_score(self, photons: np.ndarray, duration: float) -> float:
        """Poisson log-likelihood of one period's photons under the current mesh."""
        positions, log_colors = self._tensors(self.mesh, requires_grad=False)
        with torch.no_grad():
            integral = float(field_integral(self.mesh, positions, log_colors, self.rule))
            if not len(photons):
                return -duration * integral
            cells = self._locate(self.mesh, photons)
            values = field_values(positions, log_colors, torch.as_tensor(self.mesh.padded),
                                  torch.as_tensor(cells), torch.as_tensor(photons)).numpy()
        return float(np.log(duration * values).sum() - duration * integral)

    # Updates ----------------------------------------------------------------

    def _gradients(self, photons: np.ndarray, cells: np.ndarray, weights: np.ndarray,
                   photon_reference: np.ndarray, reference: ReferenceSet | None
                   ) -> tuple[float, np.ndarray, np.ndarray]:
        positions, log_colors = self._tensors(self.mesh, requires_grad=True)
        value = self.loss(self.mesh, positions, log_colors, photons, cells, weights,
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

    def adam_step(self, photons: np.ndarray, cells: np.ndarray, weights: np.ndarray,
                  photon_reference: np.ndarray, rate_scale: float) -> float:
        """One Adam step; returns the objective before the step."""
        reference = self.draw_reference(self.mesh, len(photons))
        value, position_gradient, color_gradient = self._gradients(
            photons, cells, weights, photon_reference, reference)
        position_step, color_step = self.adam.update(
            position_gradient * self.spacing, color_gradient, self.optimizer.adam_betas)
        displacement = -rate_scale * self.optimizer.position_lr * self.spacing * position_step
        self._apply(displacement, -rate_scale * self.optimizer.color_lr * color_step)
        return value

    def lbfgs_iterations(self) -> None:
        """L-BFGS on all photons received so far, one reference set per period."""
        reference = self.draw_reference(self.mesh, len(self.photons))
        weights = self.pooled_weights()

        def evaluate(mesh: CornerMesh) -> tuple[float, np.ndarray, np.ndarray]:
            cells = walk(mesh, self.photons, self.photon_cells)
            reference_here = None if reference is None else ReferenceSet(
                reference.points, reference.density, walk(mesh, reference.points, reference.cells))
            positions, log_colors = self._tensors(mesh, requires_grad=True)
            value = self.loss(mesh, positions, log_colors, self.photons, cells, weights,
                              self.photon_reference, reference_here)
            value.backward()
            position_gradient = positions.grad.numpy() * mesh.free_mask * self.spacing
            if not self.optimizer.free_corners:
                position_gradient = np.zeros_like(position_gradient)
            return float(value.detach()), position_gradient, log_colors.grad.numpy()

        value, position_gradient, color_gradient = evaluate(self.mesh)
        gradient = np.concatenate([position_gradient.ravel(), color_gradient])
        for _ in range(self.optimizer.lbfgs_iterations):
            direction = -self._two_loop(gradient)
            slope = float(direction @ gradient)
            if slope >= 0.0:
                self.lbfgs_history.clear()
                direction, slope = -gradient, -float(gradient @ gradient)
            count = self.mesh.corner_count
            position_direction = direction[:2 * count].reshape(count, 2) * self.spacing
            step = min(1.0, self.method.mesh.step_fraction
                       * largest_joint_step(self.mesh, position_direction))
            accepted = None
            for _ in range(30):
                trial = self.mesh.copy()
                trial.positions = trial.positions + step * position_direction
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

    def _replace_mesh(self, mesh: CornerMesh) -> None:
        self.mesh = mesh
        self.mesh_moved = True
        self.adam.extend(mesh.corner_count)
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
                                   self.pooled_weights(), self.photon_reference, reference))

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
                if pick >= len(self.mesh.interior_edges()):
                    continue
                a, b = self.mesh.interior_edges()[pick]
                candidate = move(self.mesh, a, b)
                if candidate is None:
                    continue
                value = self._objective_value(candidate, reference_points)
                if value < current:
                    self._replace_mesh(candidate)
                    current = value

    def promote(self, photons: np.ndarray) -> tuple[np.ndarray, float]:
        """Divide cells at promoted photons; return the kept photons and ``pi_b``."""
        probability = min(1.0, self.topology.division_scale / 3.0 * self.received ** (-2.0 / 3.0))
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
        return photons[~promoted], probability

    # Lifecycle --------------------------------------------------------------

    def receive(self, period: int) -> float:
        """Score, add and fit one subsequent period; returns its prequential score."""
        photons = self.stream.period_positions(period)
        duration = float(self.stream.durations[period])
        score = self.prequential_score(photons, duration)
        self.received += len(photons)
        self.received_exposure += duration
        thinning = 0.0
        if self.topology.divisions and len(photons):
            photons, thinning = self.promote(photons)
        kept_exposure = (1.0 - thinning) * duration
        cells = self._locate(self.mesh, photons)
        self.photons = np.vstack([self.photons, photons])
        self.photon_cells = np.concatenate([self.photon_cells, cells])
        self.photon_reference = np.concatenate([self.photon_reference, self.reference.density(photons)])
        self.effective_exposure += kept_exposure
        self.periods_seen += 1
        self.duration_sum += duration

        decay = (1.0 + (self.periods_seen - 1) / self.optimizer.lr_decay_periods) ** -0.5
        if self.optimizer.steps == "single":
            rate_scale = decay * duration / (self.duration_sum / self.periods_seen)
            self.adam_step(photons, cells, np.full(len(photons), 1.0 / kept_exposure),
                           self.reference.density(photons), rate_scale)
        elif self.optimizer.steps == "multiple":
            for _ in range(self.optimizer.multiple_steps):
                self.adam_step(self.photons, self.photon_cells, self.pooled_weights(),
                               self.photon_reference, decay)
                self.photon_cells = walk(self.mesh, self.photons, self.photon_cells)
        else:
            self.lbfgs_iterations()
        self.photon_cells = walk(self.mesh, self.photons, self.photon_cells)
        if self.topology.any_moves and self.periods_seen % self.topology.interval_periods == 0:
            self.topology_round()
        return score

    def run(self) -> FitOutcome:
        """Fit every subsequent period in order."""
        readings: dict[str, list[float]] = {"cells": [], "smallest_area": [], "prequential": []}
        total = 0.0
        for period in range(1, self.stream.period_count):
            score = self.receive(period)
            total += score
            readings["cells"].append(self.mesh.cell_count)
            readings["smallest_area"].append(float(self.mesh.areas().min()))
            readings["prequential"].append(score)
        return FitOutcome(self.mesh, total, readings)


def fit_mesh(method: MeshGradientMethod, stream: PhotonStream,
             domains: RandomDomains) -> FitOutcome:
    """Run the gradient workflow on one stream."""
    return MeshFitter(method, stream, domains).run()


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
    likelihood monotonically. Returns the log-colors and the KKT residual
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

    def responsibilities(current: np.ndarray) -> np.ndarray:
        field_at_photons = (basis * current[corners]).sum(axis=1)
        totals = np.zeros(mesh.corner_count)
        np.add.at(totals, corners.ravel(), (basis * (weights / field_at_photons)[:, None]).ravel())
        return totals

    for _ in range(iterations):
        colors = colors * responsibilities(colors) / integrals
    gradient = integrals - responsibilities(colors)
    residual = float(np.max(colors * np.abs(gradient) / integrals))
    return np.log(colors), residual


def fit_ground_truth(method: GroundTruthMethod, stream: PhotonStream, true_flux: np.ndarray,
                     domains: RandomDomains) -> CornerMesh:
    """Fit the stream's initial mesh to the true image by least squares.

    The topology is the initial fit's; corners and colors minimize the
    squared error at random pixel centers, normalized by the mean squared
    flux, under a cosine-annealed Adam schedule.
    """
    fit = method.fit
    initial = stream.period_positions(0)
    mesh = initial_voronoi_fit(initial, float(stream.durations[0]))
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
            positions.grad.numpy() * mesh.free_mask * spacing, log_colors.grad.numpy(), (0.9, 0.99))
        rate = schedule.factor(step, fit.steps)
        displacement = -rate * fit.position_lr * spacing * position_step
        mesh.positions = mesh.positions + limit_displacement(mesh, displacement, method.mesh.step_fraction)
        mesh.log_colors = mesh.log_colors - rate * fit.color_lr * color_step
    return mesh
