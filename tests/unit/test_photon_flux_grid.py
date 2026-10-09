"""The feature grid fits a stream from its first photon (needs CUDA and tiny-cuda-nn)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.apps.photon_flux.config import GridFieldMethod, ObjectiveConfig, StreamConfig
from src.apps.photon_flux.data import analytic_flux
from src.apps.photon_flux.evaluation import relative_squared_error
from src.apps.photon_flux.photons import simulate_stream
from src.core.utils.randomness import RandomDomains

if not torch.cuda.is_available():  # tiny-cuda-nn raises OSError, not ImportError, without a GPU
    pytest.skip("the feature grid needs CUDA", allow_module_level=True)
tcnn = pytest.importorskip("tinycudann")


@pytest.mark.parametrize("objective", [ObjectiveConfig(name="power", power_a=1.0),
                                       ObjectiveConfig(name="nce", nce_ratio=4.0),
                                       ObjectiveConfig(name="mle")])
def test_the_grid_starts_at_the_first_photon_and_improves_on_a_constant(objective: ObjectiveConfig) -> None:
    from src.apps.photon_flux.field_fitting import rasterize_field
    from src.apps.photon_flux.grid_field import fit_grid_field

    truth = analytic_flux("test-bump", 64)
    stream = simulate_stream(truth, StreamConfig(image="test-bump", resolution=64, final_count=2000,
                                                 checkpoints=(100, 2000)), RandomDomains(5))
    outcome, field = fit_grid_field(GridFieldMethod(objective=objective), stream, (100, 2000), RandomDomains(5),
                                    score=True)
    assert sorted(outcome.snapshots) == [100, 2000]
    assert np.isfinite(outcome.prequential) and outcome.readings["skipped_steps"] == [0.0]
    image = rasterize_field(field, outcome.snapshots[2000], 64, 1)
    constant = np.full_like(truth, truth.mean())
    assert np.isfinite(image).all() and (image > 0.0).all()
    assert relative_squared_error(image, truth) < relative_squared_error(constant, truth)


def test_tiny_cuda_nn_runs_in_full_precision() -> None:
    """The fp32 build is required: an fp16 build would differ from float32 by about 1e-3 relative."""
    network = tcnn.Network(n_input_dims=16, n_output_dims=1, seed=3, network_config={
        "otype": "CutlassMLP", "activation": "LeakyReLU", "output_activation": "None",
        "n_neurons": 64, "n_hidden_layers": 2})
    encoding = tcnn.Encoding(n_input_dims=2, seed=3, encoding_config={
        "otype": "HashGrid", "n_levels": 4, "n_features_per_level": 2, "log2_hashmap_size": 12,
        "base_resolution": 16, "per_level_scale": 1.5})
    for module in (network, encoding):
        assert str(module.native_tcnn_module.param_precision()) == "Precision.Fp32"
        assert str(module.native_tcnn_module.output_precision()) == "Precision.Fp32"
    torch.manual_seed(0)
    with torch.no_grad():
        network.params.copy_(torch.randn_like(network.params) * 0.2)
    inputs = torch.rand(1024, 16, device="cuda")
    weights, offset, hidden = network.params.detach(), 0, inputs
    for index, (rows, columns) in enumerate([(64, 16), (64, 64), (16, 64)]):
        hidden = hidden @ weights[offset:offset + rows * columns].view(rows, columns).T
        offset += rows * columns
        if index < 2:
            hidden = torch.nn.functional.leaky_relu(hidden, 0.01)
    reference = hidden[:, :1]
    relative = (network(inputs).float() - reference).abs().max() / reference.abs().max()
    assert float(relative) < 1e-5


def test_scale_selection_reports_one_candidate_per_checkpoint() -> None:
    from dataclasses import replace

    from src.apps.photon_flux.config import (
        GridConfig, PhotonFluxExperimentConfig, SelectedFieldMethod)
    from src.apps.photon_flux.experiment import WORKFLOWS

    truth = analytic_flux("test-bump", 64)
    stream_config = StreamConfig(image="test-bump", resolution=64, final_count=600, checkpoints=(100, 600))
    stream = simulate_stream(truth, stream_config, RandomDomains(5))
    candidates = tuple(GridFieldMethod(objective=ObjectiveConfig(name="power", power_a=1.0),
                                       grid=GridConfig(finest_resolution=side, levels=levels, base_resolution=min(16, side)))
                       for side, levels in ((32, 3), (128, 7)))
    config = PhotonFluxExperimentConfig(experiment_name="selection-test", stream=stream_config,
                                        method=SelectedFieldMethod(candidates=candidates))
    result = WORKFLOWS[SelectedFieldMethod](config, stream, truth, RandomDomains(5))
    assert sorted(result.estimates) == [100, 600]
    assert all(np.isfinite(image).all() and (image > 0).all() for image in result.estimates.values())
    assert {result.statistics[f"chosen_candidate_at_{count}"] for count in (100, 600)} <= {0.0, 1.0}
