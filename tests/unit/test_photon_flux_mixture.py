"""The Gaussian feature mixture fits a stream from its first photon (needs CUDA and tiny-cuda-nn)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.apps.photon_flux.config import MixtureConfig, MixtureFieldMethod, ObjectiveConfig, StreamConfig
from src.apps.photon_flux.data import analytic_flux
from src.apps.photon_flux.evaluation import relative_squared_error
from src.apps.photon_flux.photons import simulate_stream
from src.core.utils.randomness import RandomDomains

if not torch.cuda.is_available():  # tiny-cuda-nn raises OSError, not ImportError, without a GPU
    pytest.skip("the Gaussian mixture needs CUDA", allow_module_level=True)
tcnn = pytest.importorskip("tinycudann")


def test_the_mixture_sum_matches_a_brute_force_sum_over_its_neighbors() -> None:
    from src.apps.photon_flux.mixture_field import MixtureField

    field = MixtureField(MixtureConfig(grid_side=8, neighbors=64), seed=1)
    with torch.no_grad():
        field.encoding.params.uniform_(-0.1, 0.1)
        field.shear.uniform_(-0.5, 0.5)
        field.log_deviations.add_(torch.rand_like(field.log_deviations) * 0.3)
    points = np.random.default_rng(0).random((32, 2))
    with torch.no_grad():
        summed = field.mixture(points).cpu().double()
        offsets = torch.as_tensor(points)[:, None, :] - field.centers.cpu().double()[None]
        deviations = torch.exp(field.log_deviations.cpu().double())
        first = offsets[..., 0] / deviations[:, 0]
        second = offsets[..., 1] / deviations[:, 1] - field.shear.cpu().double() * first
        weights = torch.exp(field.log_magnitudes.cpu().double() - 0.5 * (first ** 2 + second ** 2))
        reference = weights @ field.features().cpu().double()
    assert torch.allclose(summed, reference, rtol=1e-4, atol=1e-6)


def test_gradients_reach_the_hash_grid_and_the_centers() -> None:
    from src.apps.photon_flux.mixture_field import MixtureField

    field = MixtureField(MixtureConfig(grid_side=8, neighbors=8), seed=2)
    with torch.no_grad():
        field.encoding.params.uniform_(-0.1, 0.1)
    field.log_values(np.random.default_rng(1).random((64, 2))).sum().backward()
    for parameter in (field.centers, field.log_deviations, field.log_magnitudes, field.encoding.params,
                      field.decoder.params):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert float(parameter.grad.abs().sum()) > 0.0


@pytest.mark.parametrize("objective", [ObjectiveConfig(name="power", power_a=1.0),
                                       ObjectiveConfig(name="nce", nce_ratio=16.0)])
def test_the_mixture_starts_at_the_first_photon_and_improves_on_a_constant(objective: ObjectiveConfig) -> None:
    from src.apps.photon_flux.field_fitting import rasterize_field
    from src.apps.photon_flux.mixture_field import fit_mixture_field

    truth = analytic_flux("test-bump", 64)
    stream = simulate_stream(truth, StreamConfig(image="test-bump", resolution=64, final_count=2000,
                                                 checkpoints=(100, 2000)), RandomDomains(5))
    method = MixtureFieldMethod(objective=objective, mixture=MixtureConfig(grid_side=16))
    outcome, field = fit_mixture_field(method, stream, (100, 2000), RandomDomains(5), score=True)
    assert sorted(outcome.snapshots) == [100, 2000] and np.isfinite(outcome.prequential)
    image = rasterize_field(field, outcome.snapshots[2000], 64, 1)
    constant = np.full_like(truth, truth.mean())
    assert np.isfinite(image).all() and (image > 0.0).all()
    assert relative_squared_error(image, truth) < relative_squared_error(constant, truth)
