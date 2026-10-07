"""Todo 4 and 12 gates: the photon simulator, batches and the true images."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.apps.photon_flux.config import StreamConfig
from src.apps.photon_flux.data import analytic_flux, load_true_flux, srgb_to_linear
from src.apps.photon_flux.photons import simulate_stream
from src.core.utils.randomness import RandomDomains


def test_srgb_decoding_matches_tabulated_values() -> None:
    encoded = np.array([0.0, 0.04045, 0.5, 0.735356983052, 1.0])
    expected = np.array([0.0, 0.0031308049535603713, 0.21404114048223255, 0.5, 1.0])
    assert np.allclose(srgb_to_linear(encoded), expected, rtol=1e-9, atol=1e-12)


def test_per_pixel_counts_are_poisson_at_a_million_photons() -> None:
    truth = analytic_flux("test-bump", 128)
    stream = StreamConfig(image="test-bump", resolution=128, final_count=1_000_000,
                          checkpoints=(100, 1_000_000))
    photons = simulate_stream(truth, stream, RandomDomains(3))
    counts = np.zeros(128 * 128)
    pixels = (np.floor(photons.positions[:, 1] * 128) * 128 + np.floor(photons.positions[:, 0] * 128)).astype(int)
    np.add.at(counts, pixels, 1.0)
    means = photons.elapsed(len(photons.times)) * truth.ravel() / 128 ** 2
    dispersion = ((counts - means) ** 2 / means).sum()
    assert abs(dispersion - counts.size) / np.sqrt(2 * counts.size) < 4.0


def test_streams_hold_exactly_the_final_count_in_arrival_order() -> None:
    truth = analytic_flux("test-ramp", 64)
    photons = simulate_stream(truth, StreamConfig(image="test-ramp", resolution=64), RandomDomains(1))
    assert len(photons.times) == 500 and photons.initial_count == 100
    assert np.all(np.diff(photons.times) > 0.0)
    assert photons.initial_photons.shape == (100, 2)


def test_later_photons_estimate_the_true_flux() -> None:
    truth = analytic_flux("test-bump", 64)
    stream = StreamConfig(image="test-bump", resolution=64)
    blocks, rates = np.zeros((300, 4, 4)), []
    for seed in range(300):
        photons = simulate_stream(truth, stream, RandomDomains(seed))
        later = photons.positions[100:]
        flux = photons.flux_estimate(500)
        rates.append(flux)
        histogram, _, _ = np.histogram2d(later[:, 1], later[:, 0], bins=4, range=[[0, 1], [0, 1]])
        blocks[seed] = histogram / len(later) * 16.0 * flux
    expected = truth.reshape(4, 16, 4, 16).mean(axis=(1, 3))
    error = blocks.std(axis=0, ddof=1) / np.sqrt(len(blocks))
    # A count-stopped exposure overestimates the flux by N / (N - 1).
    assert (np.abs(blocks.mean(axis=0) - expected * 500 / 499) < 4.0 * error).all()
    rate_error = np.std(rates) / np.sqrt(len(rates))
    assert abs(np.mean(rates) - truth.mean() * 500 / 499) < 4.0 * rate_error


def test_batches_have_fixed_counts_and_respect_checkpoints() -> None:
    truth = analytic_flux("test-ramp", 64)
    photons = simulate_stream(truth, StreamConfig(image="test-ramp", resolution=64), RandomDomains(2))
    for size in (1, 4, 16, 64):
        batches = photons.batches(size, (100, 200, 300, 400, 500))
        assert batches[0].first == 100 and batches[-1].stop == 500
        assert all(a.stop == b.first for a, b in zip(batches, batches[1:]))
        assert all(batch.size <= size for batch in batches)
        assert {200, 300, 400, 500} <= {batch.stop for batch in batches}


def test_streams_reproduce_and_seeds_differ() -> None:
    truth = analytic_flux("test-ramp", 64)
    stream = StreamConfig(image="test-ramp", resolution=64)
    first = simulate_stream(truth, stream, RandomDomains(5))
    again = simulate_stream(truth, stream, RandomDomains(5))
    other = simulate_stream(truth, stream, RandomDomains(6))
    assert np.array_equal(first.positions, again.positions)
    assert np.array_equal(first.times, again.times)
    assert not np.array_equal(first.positions, other.positions)


def test_the_initial_count_has_a_minimum_of_one_hundred() -> None:
    with pytest.raises(ValueError, match="at least 100"):
        StreamConfig(initial_count=50, checkpoints=(50, 500))


def test_kodak_images_are_processed_linear_luminance() -> None:
    if not Path("data/resources/kodak/IMG0023.tif").is_file():
        pytest.skip("Kodak images not downloaded (scripts/install/download_kodak.py)")
    flux = load_true_flux("kodim23", 512, "data/resources/kodak")
    assert flux.shape == (512, 512)
    assert 0.0 <= flux.min() and flux.max() <= 1.0
