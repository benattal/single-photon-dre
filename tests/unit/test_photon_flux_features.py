"""The feature mesh starts at the initial Voronoi fit and fits a stream (needs CUDA and tiny-cuda-nn)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from src.apps.photon_flux.config import FeatureConfig, FeatureMeshMethod, StreamConfig
from src.apps.photon_flux.data import analytic_flux
from src.apps.photon_flux.mesh import initial_voronoi_fit, rasterize
from src.apps.photon_flux.photons import simulate_stream
from src.core.utils.randomness import RandomDomains

if not torch.cuda.is_available():  # tiny-cuda-nn raises OSError, not ImportError, without a GPU
    pytest.skip("the feature mesh needs CUDA", allow_module_level=True)
tcnn = pytest.importorskip("tinycudann")


def _stream(final_count: int = 160):
    truth = analytic_flux("test-bump", 64)
    config = StreamConfig(image="test-bump", resolution=64, final_count=final_count,
                          checkpoints=(100, final_count))
    return truth, simulate_stream(truth, config, RandomDomains(3))


def test_initial_fit_reproduces_the_initial_voronoi_fit() -> None:
    from src.apps.photon_flux.features import FeatureMeshFitter, rasterize_features

    _, stream = _stream()
    fitter = FeatureMeshFitter(FeatureMeshMethod(), stream, (100,), RandomDomains(3), score=False)
    assert fitter.initial_fit_error < 1e-3
    color_mesh = initial_voronoi_fit(stream.initial_photons, stream.elapsed(100))
    reference = rasterize(color_mesh, 64, 1)
    image = rasterize_features(fitter.field, fitter.snapshot(), 64, 1)
    assert ((image - reference) ** 2).sum() / (reference ** 2).sum() < 2e-3


def test_a_short_fit_records_finite_positive_images() -> None:
    from src.apps.photon_flux.features import fit_feature_mesh, rasterize_features

    _, stream = _stream()
    method = replace(FeatureMeshMethod(), features=FeatureConfig(initial_fit_steps=200))
    outcome, field, _ = fit_feature_mesh(method, stream, (100, 160), RandomDomains(3), score=True)
    assert sorted(outcome.snapshots) == [100, 160]
    assert np.isfinite(outcome.prequential)
    for state in outcome.snapshots.values():
        image = rasterize_features(field, state, 32, 1)
        assert np.isfinite(image).all() and (image > 0.0).all()
