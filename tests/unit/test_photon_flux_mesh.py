"""Todo 5 and 7 gates: evaluation, the initial fit, field, quadrature, limits, location."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.apps.photon_flux.data import RAMP_OFFSET, RAMP_SLOPE, analytic_flux
from src.apps.photon_flux.evaluation import error_pyramid, relative_squared_error
from src.apps.photon_flux.mesh import (
    QuadratureRule, contains, field_integral, field_values, initial_voronoi_fit,
    limit_displacement, locate, mean_value_weights, walk, _locate_exhaustively)
from src.apps.photon_flux.objectives import (
    MaximumLikelihood, NoiseContrastive, ObjectiveTerms, PowerRatio)


def _mesh(seed: int = 0, sites: int = 30):
    rng = np.random.default_rng(seed)
    mesh = initial_voronoi_fit(rng.random((sites, 2)), exposure=1.5)
    return mesh, rng


def _perturbed(seed: int = 0):
    mesh, rng = _mesh(seed)
    spacing = 1.0 / np.sqrt(mesh.cell_count)
    for _ in range(5):
        step = limit_displacement(mesh, 0.3 * spacing * rng.standard_normal(mesh.positions.shape), 0.8)
        mesh.positions = mesh.positions + step
    mesh.log_colors = mesh.log_colors + 0.3 * rng.standard_normal(mesh.corner_count)
    return mesh, rng


# Evaluation (todo 5) ---------------------------------------------------------

def test_the_true_image_scores_zero_at_every_level() -> None:
    truth = analytic_flux("test-bump", 128)
    assert all(value == 0.0 for value in error_pyramid(truth, truth, 16).values())


def test_a_constant_reproduces_its_closed_form_error() -> None:
    truth = analytic_flux("test-ramp", 512)
    mean = RAMP_OFFSET + RAMP_SLOPE / 2
    variance = RAMP_SLOPE ** 2 / 12
    closed_form = variance / (mean ** 2 + variance)
    assert relative_squared_error(np.full_like(truth, mean), truth) == pytest.approx(closed_form, rel=1e-5)


# Initial fit and field (todo 7) ------------------------------------------------

def test_initial_fit_tiles_the_square_with_convex_cells() -> None:
    mesh, _ = _mesh()
    assert mesh.is_valid()
    assert mesh.areas().sum() == pytest.approx(1.0, abs=1e-12)
    assert mesh.cell_count == 30


def test_mean_value_coordinates_are_barycentric_on_triangles() -> None:
    positions = torch.tensor([[0.1, 0.2], [0.9, 0.3], [0.4, 0.8]], dtype=torch.float64)
    padded = torch.tensor([[0, 1, 2, 2]])
    rng = np.random.default_rng(1)
    u, v = rng.random(500), rng.random(500)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    barycentric = np.stack([1 - u - v, u, v], axis=1)
    points = torch.as_tensor(barycentric @ positions.numpy())
    weights, corners = mean_value_weights(positions, padded, torch.zeros(500, dtype=torch.long), points)
    collapsed = np.zeros((500, 3))
    np.add.at(collapsed, (np.repeat(np.arange(500), 4), corners.numpy().ravel()), weights.numpy().ravel())
    assert np.allclose(collapsed, barycentric, atol=1e-12)


def test_the_field_reproduces_a_linear_ramp() -> None:
    mesh, rng = _perturbed(2)
    ramp = RAMP_OFFSET + RAMP_SLOPE * mesh.positions[:, 0]
    points = rng.random((2000, 2))
    cells = locate(mesh, points)
    values = field_values(torch.as_tensor(mesh.positions), torch.as_tensor(np.log(ramp)),
                          torch.as_tensor(mesh.padded), torch.as_tensor(cells), torch.as_tensor(points))
    assert np.allclose(values.numpy(), RAMP_OFFSET + RAMP_SLOPE * points[:, 0], rtol=1e-11)


def test_random_large_steps_never_break_convexity() -> None:
    mesh, rng = _mesh(3)
    spacing = 1.0 / np.sqrt(mesh.cell_count)
    for _ in range(200):
        step = limit_displacement(mesh, 3.0 * spacing * rng.standard_normal(mesh.positions.shape), 0.8)
        mesh.positions = mesh.positions + step
        assert mesh.is_valid()
    assert mesh.areas().sum() == pytest.approx(1.0, abs=1e-10)


def test_tracked_cells_match_exhaustive_location_after_moves() -> None:
    mesh, rng = _mesh(4)
    points = rng.random((3000, 2))
    cells = locate(mesh, points)
    spacing = 1.0 / np.sqrt(mesh.cell_count)
    for _ in range(10):
        mesh.positions = mesh.positions + limit_displacement(
            mesh, 0.5 * spacing * rng.standard_normal(mesh.positions.shape), 0.8)
        cells = walk(mesh, points, cells)
        assert contains(mesh, cells, points).all()
        assert np.array_equal(cells, _locate_exhaustively(mesh, points))


def test_quadrature_converges_to_the_field_integral() -> None:
    mesh, _ = _perturbed(5)
    positions, log_colors = torch.as_tensor(mesh.positions), torch.as_tensor(mesh.log_colors)
    reference = float(field_integral(mesh, positions, log_colors, QuadratureRule.build(4)))
    errors = [abs(float(field_integral(mesh, positions, log_colors, QuadratureRule.build(level))) - reference)
              / reference for level in range(4)]
    assert errors[1] < 1e-5
    assert errors[0] > errors[1] > errors[2]


# Derivatives (todo 7) --------------------------------------------------------

def _objective_terms(mesh, rng, photon_weight: float):
    photons = rng.random((120, 2))
    reference = rng.random((400, 2))
    photon_cells, reference_cells = locate(mesh, photons), locate(mesh, reference)
    padded = torch.as_tensor(mesh.padded)
    rule = QuadratureRule.build(1)

    def terms(positions, log_colors):
        return ObjectiveTerms(
            photon_field=field_values(positions, log_colors, padded, torch.as_tensor(photon_cells),
                                      torch.as_tensor(photons)),
            photon_weights=torch.full((120,), photon_weight, dtype=torch.float64),
            photon_reference=torch.ones(120, dtype=torch.float64),
            reference_field=field_values(positions, log_colors, padded, torch.as_tensor(reference_cells),
                                         torch.as_tensor(reference)),
            reference_density=torch.ones(400, dtype=torch.float64),
            integral=field_integral(mesh, positions, log_colors, rule),
            photon_mass=1.2)
    return terms


@pytest.mark.parametrize("objective", [MaximumLikelihood(), PowerRatio(1.0), PowerRatio(1.5),
                                       PowerRatio(2.0), NoiseContrastive(4.0)],
                         ids=["mle", "power-1", "power-1.5", "power-2", "nce-4"])
@pytest.mark.parametrize("photon_weight", [0.01, 0.0], ids=["total", "reference-term"])
def test_derivatives_match_central_differences(objective, photon_weight) -> None:
    """Both the total and the reference (or integral) term alone; the photon
    term is their difference."""
    mesh, rng = _perturbed(6)
    terms = _objective_terms(mesh, rng, photon_weight)
    positions = torch.tensor(mesh.positions, requires_grad=True)
    log_colors = torch.tensor(mesh.log_colors, requires_grad=True)
    objective.loss(terms(positions, log_colors)).backward()
    analytic = np.concatenate([(positions.grad.numpy() * mesh.free_mask).ravel(), log_colors.grad.numpy()])

    def value(flat: np.ndarray) -> float:
        count = mesh.corner_count
        p = torch.as_tensor(mesh.positions + flat[:2 * count].reshape(count, 2) * mesh.free_mask)
        u = torch.as_tensor(mesh.log_colors + flat[2 * count:])
        with torch.no_grad():
            return float(objective.loss(terms(p, u)))

    picks = rng.choice(len(analytic), size=40, replace=False)
    step = 1e-6
    for pick in picks:
        delta = np.zeros(len(analytic))
        delta[pick] = step
        numeric = (value(delta) - value(-delta)) / (2 * step)
        assert numeric == pytest.approx(analytic[pick], rel=1e-6, abs=1e-9), pick
