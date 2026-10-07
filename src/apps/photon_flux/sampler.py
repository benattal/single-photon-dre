"""Hamiltonian Monte Carlo with topology moves on the Voronoi-corner mesh.

The target is the generalized posterior over corner positions, log-colors
and topology,

    pi(theta, tau) ~ exp(-eta * T * J(theta; tau)) * prior(theta, tau),

where ``T J`` is the negative Poisson log-likelihood (``mle``, integral by
quadrature) or ``T`` times the NCE objective with one fixed set of reference
samples (``nce``), so the potential is a fixed function. The prior is Poisson
on the cell count, Lebesgue on valid corner positions (unit density per free
coordinate), and i.i.d. Gaussian on log-colors.

Each iteration runs one HMC trajectory within the current topology (leapfrog
in positions scaled by the mean photon spacing and in log-colors, momentum
reflected off the convexity boundary), then Metropolis-Hastings topology
proposals:

- a neighbor exchange of a uniform interior edge with a uniform quarter-turn
  direction, which the opposite turn undoes (a symmetric proposal);
- a reversible-jump division: a uniform cell, a line of uniform direction and
  uniform offset across the cell, each new corner moved off its edge by a
  Gaussian offset (none on the image boundary), each new color perturbed by a
  log-normal factor around the edge interpolation;
- the reverse merge of a uniform removable edge.

The acceptance ratio carries the prior ratio, the proposal densities and the
Jacobian of the map from the line and offsets to the new corner positions.

Random domains: ``moves`` (momenta, proposals, acceptances) and
``references`` (NCE's fixed reference set).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import zoom

from src.apps.photon_flux.config import (
    MeshGradientMethod, MeshSamplerMethod, ObjectiveConfig, SamplerConfig)
from src.apps.photon_flux.fitting import fit_mesh
from src.apps.photon_flux.mesh import (
    FIXED, INTERIOR, CornerMesh, QuadratureRule, compacted, cross_2d, divided, exchanged,
    field_integral, field_values, first_nonpositive, locate, merged, rasterize, walk)
from src.apps.photon_flux.objectives import NoiseContrastive, ObjectiveTerms, UniformReference
from src.apps.photon_flux.photons import PhotonStream
from src.core.utils.randomness import RandomDomains


MAX_REFLECTIONS = 64
POSTERIOR_MEAN_RESOLUTION = 256
JACOBIAN_STEP = 1e-7


@dataclass
class Prior:
    """Poisson cell count, Lebesgue positions, i.i.d. Gaussian log-colors."""

    mean_cells: float
    color_mean: float
    color_std: float

    def log_density(self, mesh: CornerMesh) -> float:
        used = np.zeros(mesh.corner_count, bool)
        for cell in mesh.cells:
            used[cell] = True
        colors = mesh.log_colors[used]
        cells = mesh.cell_count
        return (cells * math.log(self.mean_cells) - math.lgamma(cells + 1)
                - 0.5 * float((((colors - self.color_mean) / self.color_std) ** 2).sum())
                - len(colors) * math.log(self.color_std * math.sqrt(2.0 * math.pi)))

    def color_gradient(self, mesh: CornerMesh) -> np.ndarray:
        """Gradient of ``-log prior`` with respect to the log-colors."""
        return (mesh.log_colors - self.color_mean) / self.color_std ** 2


class MeshPosterior:
    """The potential ``-log pi`` and its gradient for one fixed photon set."""

    def __init__(self, photons: np.ndarray, exposure: float, objective: str, nce_ratio: float,
                 prior: Prior, rng: np.random.Generator) -> None:
        self.photons, self.exposure, self.objective, self.prior = photons, exposure, objective, prior
        self.eta = 1.0
        self.rule = QuadratureRule.build(1)
        self.photon_cells: np.ndarray | None = None
        self.reference_cells: np.ndarray | None = None
        if objective == "nce":
            self.nce = NoiseContrastive(nce_ratio)
            count = max(64, int(math.ceil(nce_ratio * len(photons))))
            self.reference = UniformReference().sample(count, rng)

    def forget_locations(self) -> None:
        """Locate from scratch next time (after a topology change)."""
        self.photon_cells = self.reference_cells = None

    def _cells(self, mesh: CornerMesh, points: np.ndarray, cached: np.ndarray | None) -> np.ndarray:
        return locate(mesh, points) if cached is None else walk(mesh, points, cached)

    def evaluate(self, mesh: CornerMesh, gradient: bool) -> tuple[float, np.ndarray, np.ndarray]:
        """Potential and, if asked, its gradients in positions and log-colors."""
        self.photon_cells = self._cells(mesh, self.photons, self.photon_cells)
        positions = torch.tensor(mesh.positions, requires_grad=gradient)
        log_colors = torch.tensor(mesh.log_colors, requires_grad=gradient)
        padded = torch.as_tensor(mesh.padded)
        with torch.set_grad_enabled(gradient):
            photon_field = field_values(positions, log_colors, padded,
                                        torch.as_tensor(self.photon_cells), torch.as_tensor(self.photons))
            if self.objective == "mle":
                likelihood = (self.exposure * field_integral(mesh, positions, log_colors, self.rule)
                              - torch.log(photon_field).sum())
            else:
                self.reference_cells = self._cells(mesh, self.reference, self.reference_cells)
                count = len(self.photons)
                terms = ObjectiveTerms(
                    photon_field=photon_field,
                    photon_weights=torch.full((count,), 1.0 / self.exposure, dtype=torch.float64),
                    photon_reference=torch.ones(count, dtype=torch.float64),
                    reference_field=field_values(positions, log_colors, padded,
                                                 torch.as_tensor(self.reference_cells),
                                                 torch.as_tensor(self.reference)),
                    reference_density=torch.ones(len(self.reference), dtype=torch.float64),
                    photon_mass=count / self.exposure)
                likelihood = self.exposure * self.nce.loss(terms)
            potential = self.eta * likelihood
        value = float(potential.detach()) - self.prior.log_density(mesh)
        if not gradient:
            return value, np.zeros(0), np.zeros(0)
        potential.backward()
        return (value, positions.grad.numpy() * mesh.free_mask,
                log_colors.grad.numpy() + self.prior.color_gradient(mesh))

    def potential(self, mesh: CornerMesh) -> float:
        """Potential of a proposed mesh, located from scratch."""
        saved = self.photon_cells, self.reference_cells
        self.forget_locations()
        value = self.evaluate(mesh, gradient=False)[0]
        self.photon_cells, self.reference_cells = saved
        return value


# Reflection off the convexity boundary ----------------------------------------------

def _triple_normal(mesh: CornerMesh, triple: int, spacing: float) -> np.ndarray:
    """Gradient of one triple's signed area with respect to scaled positions."""
    a, b, c = mesh.triples[triple]
    u, v = mesh.positions[b] - mesh.positions[a], mesh.positions[c] - mesh.positions[b]
    normal = np.zeros_like(mesh.positions)
    normal[a] -= np.array([v[1], -v[0]])
    normal[b] += np.array([v[1], -v[0]]) - np.array([-u[1], u[0]])
    normal[c] += np.array([-u[1], u[0]])
    return normal * mesh.free_mask * spacing


def reflective_move(mesh: CornerMesh, momentum: np.ndarray, epsilon: float, spacing: float) -> np.ndarray:
    """Move positions by ``epsilon * momentum`` (scaled), reflecting off the convexity boundary.

    Updates ``mesh.positions`` and returns the reflected momentum.
    """
    momentum = momentum * mesh.free_mask
    remaining = 1.0
    a, b, c = mesh.triples.T
    for _ in range(MAX_REFLECTIONS):
        displacement = epsilon * remaining * momentum * spacing
        p = mesh.positions
        e1, e2 = p[b] - p[a], p[c] - p[b]
        f1, f2 = displacement[b] - displacement[a], displacement[c] - displacement[b]
        allowed = first_nonpositive(cross_2d(e1, e2), cross_2d(e1, f2) + cross_2d(f1, e2), cross_2d(f1, f2))
        hit = int(np.argmin(allowed))
        if allowed[hit] >= 1.0:
            mesh.positions = mesh.positions + displacement
            return momentum
        fraction = max(float(allowed[hit]) * (1.0 - 1e-9), 0.0)
        mesh.positions = mesh.positions + fraction * displacement
        remaining *= 1.0 - fraction
        normal = _triple_normal(mesh, hit, spacing)
        momentum = momentum - 2.0 * float((momentum * normal).sum() / (normal * normal).sum()) * normal
    return momentum


# Division and merge geometry -----------------------------------------------------

def _canonical_normal(mesh: CornerMesh, i: int, j: int) -> np.ndarray:
    low, high = (i, j) if i < j else (j, i)
    direction = mesh.positions[high] - mesh.positions[low]
    direction = direction / np.linalg.norm(direction)
    return np.array([-direction[1], direction[0]])


def removable(mesh: CornerMesh, corner: int) -> bool:
    """Whether a merge of an edge at ``corner`` removes it (see ``mesh.merged``)."""
    cells = len(mesh.corner_cells[corner])
    if mesh.kinds[corner] == FIXED:
        return False
    return cells == 3 if mesh.kinds[corner] == INTERIOR else cells == 2


def mergeable_edges(mesh: CornerMesh) -> list[tuple[int, int]]:
    """Interior edges whose two corners a merge would remove."""
    return [(a, b) for (a, b) in mesh.interior_edges() if removable(mesh, a) and removable(mesh, b)]


def joined_corners(mesh: CornerMesh, corner: int, partner: int, first: int, second: int) -> tuple[int, int]:
    """The two corners a merge of edge ``(corner, partner)`` joins when it removes ``corner``.

    For an interior corner they are its neighbors in the third cell; for a
    corner on the image edge, its neighbors along that edge.
    """
    if mesh.kinds[corner] == INTERIOR:
        third = next(c for c in mesh.corner_cells[corner] if c not in (first, second))
        ring = list(mesh.cells[third])
        k = ring.index(corner)
        return ring[k - 1], ring[(k + 1) % len(ring)]
    neighbors = set()
    for owner in (first, second):
        ring = list(mesh.cells[owner])
        k = ring.index(corner)
        neighbors.update((ring[k - 1], ring[(k + 1) % len(ring)]))
    neighbors.discard(partner)
    i, j = sorted(neighbors)
    return i, j


def divide_with_offsets(mesh: CornerMesh, cell: int, angle: float, offset: float,
                        shifts: tuple[float, float], color_shifts: tuple[float, float]
                        ) -> tuple[CornerMesh, list[int]] | None:
    """Divide ``cell`` along the line ``x . n(angle) = offset``, then offset the new corners.

    Interior new corners move by ``shifts`` along the canonical normal of the
    edge they were created on; new log-colors gain ``color_shifts``.
    """
    normal = np.array([math.cos(angle), math.sin(angle)])
    outcome = divided(mesh, cell, offset * normal, normal)
    if outcome is None:
        return None
    result, corners = outcome
    second = result.cell_count - 1
    for corner, shift, color in zip(corners, shifts, color_shifts):
        if result.kinds[corner] == INTERIOR:
            partner = corners[1] if corner == corners[0] else corners[0]
            i, j = joined_corners(result, corner, partner, cell, second)
            result.positions[corner] = result.positions[corner] + shift * _canonical_normal(result, i, j)
        result.log_colors[corner] += color
    result.rebuild()
    if not result.is_valid():
        return None
    return result, corners


def division_jacobian(mesh: CornerMesh, cell: int, angle: float, offset: float,
                      shifts: tuple[float, float], interior: list[bool]) -> float:
    """``|det|`` of the map from (angle, offset, interior shifts) to the new corners' free coordinates."""
    def coordinates(parameters: np.ndarray) -> np.ndarray:
        outcome = divide_with_offsets(mesh, cell, parameters[0], parameters[1],
                                      (parameters[2], parameters[3]), (0.0, 0.0))
        if outcome is None:
            raise ValueError("the division left the valid set during differentiation")
        result, corners = outcome
        values = []
        for corner in corners:
            point = result.positions[corner]
            values.extend(point[result.free_mask[corner] > 0])
        return np.array(values)

    base = np.array([angle, offset, shifts[0], shifts[1]])
    columns = [0, 1] + [2 + k for k, inside in enumerate(interior) if inside]
    jacobian = np.empty((len(columns), len(columns)))
    for index, column in enumerate(columns):
        delta = np.zeros(4)
        delta[column] = JACOBIAN_STEP
        jacobian[:, index] = (coordinates(base + delta) - coordinates(base - delta)) / (2 * JACOBIAN_STEP)
    return abs(float(np.linalg.det(jacobian)))


@dataclass(frozen=True)
class DivisionParameters:
    """A division's random choices: the cell, the line, and the new corners' offsets."""

    cell: int
    angle: float
    offset: float
    shifts: tuple[float, float]
    color_shifts: tuple[float, float]


def _parameter_log_density(shifts: list[float], color_shifts: list[float], support: float,
                           offset_std: float, color_std: float) -> float:
    log_density = -math.log(math.pi) - math.log(support)
    log_density += sum(-0.5 * (s / offset_std) ** 2 - math.log(offset_std * math.sqrt(2 * math.pi))
                       for s in shifts)
    log_density += sum(-0.5 * (c / color_std) ** 2 - math.log(color_std * math.sqrt(2 * math.pi))
                       for c in color_shifts)
    return log_density


def propose_division(mesh: CornerMesh, parameters: DivisionParameters, offset_std: float,
                     color_std: float) -> tuple[CornerMesh, float] | None:
    """The divided mesh and ``log`` of (reverse proposal / forward proposal * Jacobian).

    Offsets of new corners on the image boundary are ignored (those corners
    stay on the boundary). Move-type probabilities cancel and are left out.
    """
    normal = np.array([math.cos(parameters.angle), math.sin(parameters.angle)])
    probe = divided(mesh, parameters.cell, parameters.offset * normal, normal)
    if probe is None:
        return None
    interior = [probe[0].kinds[corner] == INTERIOR for corner in probe[1]]
    shifts = tuple(s if inside else 0.0 for s, inside in zip(parameters.shifts, interior))
    outcome = divide_with_offsets(mesh, parameters.cell, parameters.angle, parameters.offset,
                                  shifts, parameters.color_shifts)
    if outcome is None:
        return None
    candidate, corners = outcome
    edges = mergeable_edges(candidate)
    if (min(corners), max(corners)) not in edges:
        return None
    try:
        jacobian = division_jacobian(mesh, parameters.cell, parameters.angle, parameters.offset, shifts, interior)
    except ValueError:
        return None
    projections = mesh.positions[mesh.cells[parameters.cell]] @ normal
    forward = -math.log(mesh.cell_count) + _parameter_log_density(
        [s for s, inside in zip(shifts, interior) if inside], list(parameters.color_shifts),
        float(projections.max() - projections.min()), offset_std, color_std)
    reverse = -math.log(len(edges))
    return candidate, reverse - forward + math.log(jacobian)


def propose_merge(mesh: CornerMesh, a: int, b: int, offset_std: float, color_std: float
                  ) -> tuple[CornerMesh, float, DivisionParameters] | None:
    """The merged (compacted) mesh, the ``log`` proposal ratio, and the reverse division."""
    edges = mergeable_edges(mesh)
    if (min(a, b), max(a, b)) not in edges or mesh.cell_count <= 2:
        return None
    first, second = mesh.edge_owner[(a, b)][0], mesh.edge_owner[(b, a)][0]
    colors = np.exp(mesh.log_colors)
    crossings, shifts, color_shifts, interior = [], [], [], []
    for corner, partner in ((a, b), (b, a)):
        i, j = joined_corners(mesh, corner, partner, first, second)
        pi, pj = mesh.positions[i], mesh.positions[j]
        t = float((mesh.positions[corner] - pi) @ (pj - pi) / ((pj - pi) @ (pj - pi)))
        if not 0.0 < t < 1.0:
            return None
        crossing = pi + t * (pj - pi)
        inside = mesh.kinds[corner] == INTERIOR
        crossings.append(crossing)
        shifts.append(float((mesh.positions[corner] - crossing) @ _canonical_normal(mesh, i, j)) if inside else 0.0)
        color_shifts.append(float(mesh.log_colors[corner] - math.log((1 - t) * colors[i] + t * colors[j])))
        interior.append(inside)
    candidate = merged(mesh, a, b)
    if candidate is None:
        return None
    candidate, _ = compacted(candidate)
    merged_cell = first if first < second else first - 1
    direction = crossings[1] - crossings[0]
    normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
    if normal[1] < 0.0 or (normal[1] == 0.0 and normal[0] < 0.0):
        normal = -normal
    reverse_parameters = DivisionParameters(
        merged_cell, math.atan2(normal[1], normal[0]), float(crossings[0] @ normal),
        (shifts[0], shifts[1]), (color_shifts[0], color_shifts[1]))
    reverse = propose_division(candidate, reverse_parameters, offset_std, color_std)
    if reverse is None:
        return None
    return candidate, -reverse[1], reverse_parameters


class MeshSampler:
    """One chain: HMC trajectories and topology proposals."""

    def __init__(self, config: SamplerConfig, mesh: CornerMesh, posterior: MeshPosterior,
                 spacing: float, rng: np.random.Generator) -> None:
        self.config, self.mesh, self.posterior, self.spacing, self.rng = config, mesh, posterior, spacing, rng
        self.step_size = config.initial_step_size
        self.refresh()
        self.accepted = {"hmc": 0, "exchange": 0, "division": 0, "merge": 0}
        self.proposed = {"hmc": 0, "exchange": 0, "division": 0, "merge": 0}
        self.energy_errors: list[float] = []
        # Dual averaging (Hoffman and Gelman), during burn-in only.
        self.log_step_average, self.statistic, self.adaptations = 0.0, 0.0, 0
        self.log_step_target = math.log(10.0 * self.step_size)

    def refresh(self) -> None:
        self.potential, self.position_gradient, self.color_gradient = self.posterior.evaluate(self.mesh, True)

    # HMC ------------------------------------------------------------------------

    def hmc(self, adapt: bool) -> None:
        start_mesh = self.mesh.copy()
        start_state = (self.potential, self.position_gradient, self.color_gradient)
        start_cells = (self.posterior.photon_cells, self.posterior.reference_cells)
        position_momentum = self.rng.standard_normal(self.mesh.positions.shape) * self.mesh.free_mask
        color_momentum = self.rng.standard_normal(self.mesh.corner_count)
        energy = lambda: self.potential + 0.5 * float((position_momentum ** 2).sum() + (color_momentum ** 2).sum())
        initial_energy = energy()
        epsilon = self.step_size
        for _ in range(self.config.leapfrog_steps):
            position_momentum = position_momentum - 0.5 * epsilon * self.position_gradient * self.spacing
            color_momentum = color_momentum - 0.5 * epsilon * self.color_gradient
            position_momentum = reflective_move(self.mesh, position_momentum, epsilon, self.spacing)
            self.mesh.log_colors = self.mesh.log_colors + epsilon * color_momentum
            self.refresh()
            position_momentum = position_momentum - 0.5 * epsilon * self.position_gradient * self.spacing
            color_momentum = color_momentum - 0.5 * epsilon * self.color_gradient
        error = energy() - initial_energy
        acceptance = min(1.0, math.exp(-error)) if np.isfinite(error) else 0.0
        self.energy_errors.append(float(error) if np.isfinite(error) else float("inf"))
        self.proposed["hmc"] += 1
        if self.rng.random() < acceptance:
            self.accepted["hmc"] += 1
        else:
            self.mesh = start_mesh
            self.potential, self.position_gradient, self.color_gradient = start_state
            self.posterior.photon_cells, self.posterior.reference_cells = start_cells
        if adapt:
            self._adapt(acceptance)

    def _adapt(self, acceptance: float) -> None:
        self.adaptations += 1
        t = self.adaptations
        self.statistic += ((self.config.target_acceptance - acceptance) - self.statistic) / (t + 10)
        log_step = self.log_step_target - math.sqrt(t) / 0.05 * self.statistic
        weight = t ** -0.75
        self.log_step_average = weight * log_step + (1 - weight) * self.log_step_average
        self.step_size = math.exp(log_step)

    def finish_adaptation(self) -> None:
        """Fix the step size at the dual-averaging average (end of burn-in)."""
        if self.adaptations:
            self.step_size = math.exp(self.log_step_average)

    # Topology -------------------------------------------------------------------

    def _metropolis(self, candidate: CornerMesh, log_proposal_ratio: float, kind: str) -> None:
        self.proposed[kind] += 1
        log_ratio = self.potential - self.posterior.potential(candidate) + log_proposal_ratio
        if np.isfinite(log_ratio) and math.log(self.rng.random() + 1e-300) < log_ratio:
            self.accepted[kind] += 1
            self.mesh = candidate
            self.posterior.forget_locations()
            self.refresh()

    def _reject(self, kind: str) -> None:
        self.proposed[kind] += 1

    def exchange(self) -> None:
        edges = self.mesh.interior_edges()
        a, b = edges[int(self.rng.integers(len(edges)))]
        candidate = exchanged(self.mesh, a, b, 1 if self.rng.random() < 0.5 else -1)
        if candidate is None:
            self._reject("exchange")
            return
        self._metropolis(candidate, 0.0, "exchange")

    def division(self) -> None:
        mesh = self.mesh
        cell = int(self.rng.integers(mesh.cell_count))
        angle = float(self.rng.uniform(0.0, math.pi))
        normal = np.array([math.cos(angle), math.sin(angle)])
        projections = mesh.positions[mesh.cells[cell]] @ normal
        offset = float(self.rng.uniform(projections.min(), projections.max()))
        offset_std = self.config.division_offset_std * self.spacing
        shifts = tuple(float(s) for s in self.rng.normal(0.0, offset_std, 2))
        color_shifts = tuple(float(c) for c in self.rng.normal(0.0, self.config.division_color_std, 2))
        proposal = propose_division(mesh, DivisionParameters(cell, angle, offset, shifts, color_shifts),
                                    offset_std, self.config.division_color_std)
        if proposal is None:
            self._reject("division")
            return
        self._metropolis(proposal[0], proposal[1], "division")

    def merge(self) -> None:
        edges = mergeable_edges(self.mesh)
        if not edges:
            self._reject("merge")
            return
        a, b = edges[int(self.rng.integers(len(edges)))]
        proposal = propose_merge(self.mesh, a, b, self.config.division_offset_std * self.spacing,
                                 self.config.division_color_std)
        if proposal is None:
            self._reject("merge")
            return
        self._metropolis(proposal[0], proposal[1], "merge")

    def topology_step(self) -> None:
        """One topology proposal: exchange (1/2), division (1/4) or merge (1/4)."""
        choice = self.rng.random()
        if choice < 0.5:
            self.exchange()
        elif choice < 0.75:
            self.division()
        else:
            self.merge()


def sample_mesh(sampler_method: MeshSamplerMethod, stream: PhotonStream, resolution: int,
                supersample: int, domains: RandomDomains) -> tuple[np.ndarray, dict[str, float], CornerMesh]:
    """The sampler workflow: the base gradient fit, then the chain on all subsequent photons.

    Returns the estimate (posterior mean, or the anneal's final state), chain
    statistics, and the final mesh.
    """
    config = sampler_method.sampler
    final = len(stream.times)
    warm = fit_mesh(MeshGradientMethod(objective=ObjectiveConfig(), mesh=sampler_method.mesh),
                    stream, (final,), domains, score=False)
    mesh, _ = compacted(warm.mesh)
    initial = stream.initial_photons
    prior = Prior(mean_cells=float(len(initial)),
                  color_mean=math.log(stream.flux_estimate(len(initial))),
                  color_std=config.color_prior_std)
    # The later photons are a Poisson process on (t_M, t_N].
    exposure = stream.elapsed(final) - stream.elapsed(len(initial))
    posterior = MeshPosterior(stream.positions[len(initial):], exposure,
                              config.objective, config.nce_ratio, prior, domains.stream("references"))
    chain = MeshSampler(config, mesh, posterior, 1.0 / math.sqrt(len(initial)), domains.stream("moves"))
    total = config.burn_in + config.iterations
    mean = np.zeros((POSTERIOR_MEAN_RESOLUTION, POSTERIOR_MEAN_RESOLUTION))
    samples = 0
    for iteration in range(total):
        if config.estimate == "anneal":
            posterior.eta = config.anneal_final_eta ** (iteration / max(total - 1, 1))
            chain.refresh()
        chain.hmc(adapt=iteration < config.burn_in)
        if iteration == config.burn_in - 1:
            chain.finish_adaptation()
        for _ in range(config.topology_moves_per_iteration):
            chain.topology_step()
        after_burn_in = iteration - config.burn_in
        if config.estimate == "posterior-mean" and after_burn_in >= 0 and after_burn_in % config.thinning == 0:
            mean += rasterize(chain.mesh, POSTERIOR_MEAN_RESOLUTION, 1)
            samples += 1
    if config.estimate == "posterior-mean":
        estimate = zoom(mean / samples, resolution / POSTERIOR_MEAN_RESOLUTION, order=1)
    else:
        estimate = rasterize(chain.mesh, resolution, supersample)
    statistics = {f"acceptance_{kind}": chain.accepted[kind] / max(chain.proposed[kind], 1)
                  for kind in chain.accepted}
    statistics.update({"step_size": chain.step_size,
                       "median_abs_energy_error": float(np.median(np.abs(chain.energy_errors)))})
    return estimate, statistics, chain.mesh
