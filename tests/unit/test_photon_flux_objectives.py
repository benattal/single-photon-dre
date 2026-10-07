"""Todo 6, 8 and 9 gates: neighbors, objectives, EM, and multiple steps."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.apps.photon_flux.config import MeshGradientMethod, OptimizerConfig
from src.apps.photon_flux.fitting import AdamState, em_colors
from src.apps.photon_flux.mesh import (
    QuadratureRule, field_integral, field_values, initial_voronoi_fit, locate, quadrature_nodes)
from src.apps.photon_flux.neighbors import exact_knn
from src.apps.photon_flux.objectives import (
    MaximumLikelihood, NoiseContrastive, ObjectiveTerms, PowerRatio)


def test_faiss_neighbors_match_brute_force_in_float64() -> None:
    rng = np.random.default_rng(0)
    photons, queries = rng.random((10_000, 2)), rng.random((500, 2))
    indices, distances = exact_knn(photons, queries, 8)
    brute = np.sqrt(((queries[:, None, :] - photons[None, :, :]) ** 2).sum(-1))
    order = np.argsort(brute, axis=1)[:, :8]
    assert np.array_equal(indices, order)
    assert np.allclose(distances, np.take_along_axis(brute, order, axis=1), rtol=0, atol=1e-15)


def _fixed_mesh(seed: int = 0, sites: int = 25):
    rng = np.random.default_rng(seed)
    return initial_voronoi_fit(rng.random((sites, 2)), exposure=1.0), rng


def test_sampled_reference_term_converges_to_the_quadrature_integral() -> None:
    mesh, rng = _fixed_mesh(1)
    positions, log_colors = torch.as_tensor(mesh.positions), torch.as_tensor(mesh.log_colors)
    photons = rng.random((200, 2))
    padded = torch.as_tensor(mesh.padded)
    photon_field = field_values(positions, log_colors, padded, torch.as_tensor(locate(mesh, photons)),
                                torch.as_tensor(photons))
    weights = torch.full((200,), 0.05, dtype=torch.float64)
    likelihood = float(MaximumLikelihood().loss(ObjectiveTerms(
        photon_field, weights, integral=field_integral(mesh, positions, log_colors, QuadratureRule.build(3)))))
    deviations = []
    for count in (1_000, 10_000, 100_000):
        values = []
        for _ in range(12):
            reference = rng.random((count, 2))
            reference_field = field_values(positions, log_colors, padded,
                                           torch.as_tensor(locate(mesh, reference)), torch.as_tensor(reference))
            values.append(float(PowerRatio(1.0).loss(ObjectiveTerms(
                photon_field, weights, photon_reference=torch.ones(200, dtype=torch.float64),
                reference_field=reference_field, reference_density=torch.ones(count, dtype=torch.float64)))))
        # The a = 1 objective is the likelihood objective minus one (Psi = s - 1).
        deviations.append(np.sqrt(np.mean((np.array(values) + 1.0 - likelihood) ** 2)))
    ratios = np.array(deviations[:-1]) / np.array(deviations[1:])
    assert ((ratios > 2.0) & (ratios < 5.0)).all(), deviations


@pytest.mark.parametrize("objective", [MaximumLikelihood(), PowerRatio(1.0), PowerRatio(1.5),
                                       PowerRatio(2.0), NoiseContrastive(1.0), NoiseContrastive(16.0)],
                         ids=["mle", "power-1", "power-1.5", "power-2", "nce-1", "nce-16"])
def test_population_gradient_vanishes_at_the_true_flux(objective) -> None:
    """With the target in the mesh's span, every objective is stationary at F = L.

    Photon and reference expectations are both taken by quadrature against
    the true ramp, so the identity is tested without sampling noise.
    """
    mesh, _ = _fixed_mesh(2)
    ramp = 0.2 + 0.8 * mesh.positions[:, 0]
    positions = torch.as_tensor(mesh.positions)
    log_colors = torch.tensor(np.log(ramp), requires_grad=True)
    nodes, node_weights, node_cells = quadrature_nodes(mesh, positions, QuadratureRule.build(2))
    padded = torch.as_tensor(mesh.padded)
    field = field_values(positions, log_colors, padded, node_cells, nodes)
    target = 0.2 + 0.8 * nodes[:, 0]
    mass = float((node_weights * target).sum())
    terms = ObjectiveTerms(
        photon_field=field, photon_weights=node_weights * target,
        photon_reference=torch.ones(len(nodes), dtype=torch.float64),
        integral=(node_weights * field).sum(), photon_mass=mass)
    if objective.needs_reference:
        # Reference expectations under the uniform density, by the same quadrature.
        s_scale = mass if isinstance(objective, NoiseContrastive) else 1.0
        s = field / s_scale
        reference = (objective.nu * torch.log1p(s / objective.nu) * s_scale
                     if isinstance(objective, NoiseContrastive) else objective.reference_term(s))
        photon = objective.loss(ObjectiveTerms(
            photon_field=field, photon_weights=node_weights * target,
            photon_reference=torch.ones(len(nodes), dtype=torch.float64),
            reference_field=torch.zeros(1, dtype=torch.float64) + 1e300,
            reference_density=torch.ones(1, dtype=torch.float64), photon_mass=mass))
        reference_constant = objective.loss(ObjectiveTerms(
            photon_field=field, photon_weights=torch.zeros(len(nodes), dtype=torch.float64),
            photon_reference=torch.ones(len(nodes), dtype=torch.float64),
            reference_field=torch.zeros(1, dtype=torch.float64) + 1e300,
            reference_density=torch.ones(1, dtype=torch.float64), photon_mass=mass))
        loss = (node_weights * reference).sum() + (photon - reference_constant)
    else:
        loss = objective.loss(terms)
    loss.backward()
    gradient = log_colors.grad.numpy()
    assert np.abs(gradient).max() < 1e-10 * max(1.0, mass), gradient


def test_em_reaches_the_likelihood_fixed_point() -> None:
    mesh, rng = _fixed_mesh(3)
    photons = rng.random((400, 2)) ** np.array([1.0, 1.5])
    _, residual = em_colors(mesh, photons, np.full(400, 1.0 / 2.0), QuadratureRule.build(1), iterations=20_000)
    assert residual < 1e-8


def test_multiple_steps_with_fixed_corners_converge_to_the_em_solution() -> None:
    mesh, rng = _fixed_mesh(4, sites=12)
    photons = rng.random((300, 2)) ** np.array([1.0, 1.5])
    weights = np.full(300, 1.0 / 3.0)
    rule = QuadratureRule.build(1)
    target, _ = em_colors(mesh, photons, weights, rule, iterations=20_000)
    cells = locate(mesh, photons)
    adam = AdamState.zeros(mesh.corner_count)
    for step in range(4000):
        positions = torch.as_tensor(mesh.positions)
        log_colors = torch.tensor(mesh.log_colors, requires_grad=True)
        field = field_values(positions, log_colors, torch.as_tensor(mesh.padded),
                             torch.as_tensor(cells), torch.as_tensor(photons))
        loss = MaximumLikelihood().loss(ObjectiveTerms(field, torch.as_tensor(weights),
                                        integral=field_integral(mesh, positions, log_colors, rule)))
        loss.backward()
        _, color_step = adam.update(np.zeros((mesh.corner_count, 2)), log_colors.grad.numpy(), (0.9, 0.99))
        mesh.log_colors = mesh.log_colors - 0.02 * (1.0 + step / 200.0) ** -0.5 * color_step
    # Corners without supporting photons have maximum-likelihood color zero,
    # which log-colors approach without reaching; compare colors.
    colors, target_colors = np.exp(mesh.log_colors), np.exp(target)
    assert np.abs(colors - target_colors).max() < 1e-3 * target_colors.max()
