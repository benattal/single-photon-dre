"""Todo 4 gates: the photon simulator and the true images."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.apps.photon_flux.config import StreamConfig
from src.apps.photon_flux.data import load_true_flux, srgb_to_linear, analytic_flux
from src.apps.photon_flux.photons import simulate_stream
from src.core.utils.randomness import RandomDomains


def test_srgb_decoding_matches_tabulated_values() -> None:
    encoded = np.array([0.0, 0.04045, 0.5, 0.735356983052, 1.0])
    expected = np.array([0.0, 0.0031308049535603713, 0.21404114048223255, 0.5, 1.0])
    assert np.allclose(srgb_to_linear(encoded), expected, rtol=1e-9, atol=1e-12)


def test_per_pixel_counts_are_poisson_at_a_million_photons() -> None:
    truth = analytic_flux("test-bump", 128)
    stream = StreamConfig(image="test-bump", resolution=128, expected_count=1e6,
                          period_center_count=2e5)
    photons = simulate_stream(truth, stream, RandomDomains(3))
    exposure = photons.total_exposure
    counts = np.zeros(128 * 128)
    pixels = (np.floor(photons.positions[:, 1] * 128) * 128 + np.floor(photons.positions[:, 0] * 128)).astype(int)
    np.add.at(counts, pixels, 1.0)
    means = exposure * truth.ravel() / 128 ** 2
    dispersion = ((counts - means) ** 2 / means).sum()
    dof = counts.size
    assert abs(dispersion - dof) / np.sqrt(2 * dof) < 4.0


def test_weighted_photons_average_to_the_true_flux() -> None:
    truth = analytic_flux("test-bump", 64)
    for spread in (1.0, 16.0):
        stream = StreamConfig(image="test-bump", resolution=64, expected_count=400.0,
                              period_duration_spread=spread)
        blocks = np.zeros((300, 4, 4))
        for seed in range(300):
            photons = simulate_stream(truth, stream, RandomDomains(seed))
            later = photons.periods > 0
            weight = 1.0 / photons.durations[1:].sum()
            histogram, _, _ = np.histogram2d(photons.positions[later, 1], photons.positions[later, 0],
                                             bins=4, range=[[0, 1], [0, 1]])
            blocks[seed] = histogram * weight * 16.0
        mean = blocks.mean(axis=0)
        error = blocks.std(axis=0, ddof=1) / np.sqrt(len(blocks))
        expected = truth.reshape(4, 16, 4, 16).mean(axis=(1, 3))
        assert (np.abs(mean - expected) < 4.0 * error).all(), spread


def test_streams_reproduce_and_seeds_differ() -> None:
    truth = analytic_flux("test-ramp", 64)
    stream = StreamConfig(image="test-ramp", resolution=64, expected_count=200.0)
    first = simulate_stream(truth, stream, RandomDomains(5))
    again = simulate_stream(truth, stream, RandomDomains(5))
    other = simulate_stream(truth, stream, RandomDomains(6))
    assert np.array_equal(first.positions, again.positions)
    assert np.array_equal(first.durations, again.durations)
    assert not np.array_equal(first.durations, other.durations)


def test_exposure_draws_do_not_depend_on_the_image() -> None:
    stream = StreamConfig(image="test-ramp", resolution=64, expected_count=200.0)
    ramp = simulate_stream(analytic_flux("test-ramp", 64), stream, RandomDomains(2))
    bump = simulate_stream(analytic_flux("test-bump", 64), replace(stream, image="test-bump"), RandomDomains(2))
    ratio = ramp.durations / bump.durations[:len(ramp.durations)]
    assert np.allclose(ratio, ratio[0])


def test_kodak_images_are_processed_linear_luminance() -> None:
    if not Path("data/resources/kodak/IMG0023.tif").is_file():
        pytest.skip("Kodak images not downloaded (scripts/install/download_kodak.py)")
    flux = load_true_flux("kodim23", 512, "data/resources/kodak")
    assert flux.shape == (512, 512)
    assert 0.0 <= flux.min() and flux.max() <= 1.0
