"""The deep image prior fits a stream from its first photon (needs CUDA)."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from src.apps.photon_flux.config import DeepPriorConfig, DeepPriorMethod, ObjectiveConfig, StreamConfig
from src.apps.photon_flux.data import analytic_flux
from src.apps.photon_flux.evaluation import relative_squared_error
from src.apps.photon_flux.photons import simulate_stream
from src.core.utils.randomness import RandomDomains

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the deep prior needs CUDA")

SMALL = DeepPriorConfig(resolution=64, channels=32, levels=3)


@pytest.mark.parametrize("objective", [ObjectiveConfig(name="power", power_a=1.0),
                                       ObjectiveConfig(name="nce", nce_ratio=4.0),
                                       ObjectiveConfig(name="mle")])
def test_the_prior_starts_at_the_first_photon_and_improves_on_a_constant(objective: ObjectiveConfig) -> None:
    from src.apps.photon_flux.deep_prior import fit_deep_prior
    from src.apps.photon_flux.field_fitting import rasterize_field

    truth = analytic_flux("test-bump", 64)
    stream = simulate_stream(truth, StreamConfig(image="test-bump", resolution=64, final_count=2000,
                                                 checkpoints=(100, 2000)), RandomDomains(5))
    outcome, field = fit_deep_prior(DeepPriorMethod(objective=objective, prior=SMALL), stream, (100, 2000),
                                    RandomDomains(5), score=True)
    assert sorted(outcome.snapshots) == [100, 2000]
    assert np.isfinite(outcome.prequential) and outcome.readings["skipped_steps"] == [0.0]
    image = rasterize_field(field, outcome.snapshots[2000], 64, 1)
    constant = np.full_like(truth, truth.mean())
    assert np.isfinite(image).all() and (image > 0.0).all()
    assert relative_squared_error(image, truth) < relative_squared_error(constant, truth)


def test_the_output_depends_only_on_the_weights_and_the_input() -> None:
    from src.apps.photon_flux.deep_prior import DeepPriorField

    field = DeepPriorField(SMALL, seed=3)
    points = np.random.default_rng(0).random((257, 2))
    first, second = field.log_values(points), field.log_values(points[::-1].copy())
    assert torch.equal(first, second.flip(0))
    other = DeepPriorField(SMALL, seed=3)
    other.load(field.state())
    assert torch.equal(other.log_values(points), first)


def test_the_convolutions_run_in_full_precision() -> None:
    """TF32 would differ from float64 by about 1e-3 relative; float32 by about 1e-6."""
    from src.apps.photon_flux.deep_prior import DeepPriorField

    field = DeepPriorField(SMALL, seed=3)
    assert not torch.backends.cudnn.allow_tf32
    with torch.no_grad():
        single = field.image().double()
        double = copy.deepcopy(field.network).double()(field.input.double())
    relative = (single - double).abs().max() / double.abs().max()
    assert float(relative) < 1e-5


def test_meta_training_writes_initializations_that_load_and_reject_other_architectures(tmp_path) -> None:
    from dataclasses import replace

    from src.apps.photon_flux.config import PriorMetaConfig
    from src.apps.photon_flux.deep_prior import DeepPriorField, meta_train

    rng = np.random.default_rng(0)
    photographs = [rng.random((160, 200)).astype(np.float32) + 0.1 for _ in range(2)]
    meta = PriorMetaConfig(method=DeepPriorMethod(prior=SMALL), iterations=3, photons=150, crop=128,
                           validation_every=2, validation_streams=1)
    calls = []
    log = meta_train(meta, photographs, tmp_path, lambda method: calls.append(method) or {"score": 0.0})
    assert [entry["iteration"] for entry in log] == [0, 2, 3]
    assert all(call.prior.initialization for call in calls)
    initial = DeepPriorField(replace(SMALL, initialization=str(tmp_path / "initialization-0.pt")), seed=9)
    final = DeepPriorField(replace(SMALL, initialization=str(tmp_path / "initialization.pt")), seed=9)
    points = rng.random((64, 2))
    assert not torch.equal(initial.log_values(points), final.log_values(points))
    assert torch.equal(initial.input, final.input)
    with pytest.raises(ValueError):
        DeepPriorField(replace(SMALL, channels=16, initialization=str(tmp_path / "initialization.pt")), seed=9)
    redrawn = tmp_path / "redrawn"
    meta_train(replace(meta, redraw_input=True), photographs, redrawn, lambda method: {"score": 0.0})
    first = DeepPriorField(replace(SMALL, initialization=str(redrawn / "initialization-0.pt")), seed=9)
    last = DeepPriorField(replace(SMALL, initialization=str(redrawn / "initialization.pt")), seed=9)
    assert torch.equal(first.input, last.input) and torch.equal(first.input, initial.input)


def test_random_crops_are_flux_images_at_the_requested_resolution() -> None:
    from src.apps.photon_flux.data import random_flux_crop

    luminance = np.arange(300 * 400, dtype=np.float32).reshape(300, 400)
    crop = random_flux_crop(luminance, 256, 64, np.random.default_rng(1))
    assert crop.shape == (64, 64) and crop.dtype == np.float64
    assert luminance.min() <= crop.min() and crop.max() <= luminance.max()
