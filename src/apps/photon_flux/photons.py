"""Photon streams simulated from a true flux image over exposure periods.

A stream has an initial period of duration ``T0`` and subsequent periods of
durations ``tau_b``, log-uniform over ``period_duration_spread`` around a
center duration. In every period each pixel's count is Poisson with mean
``tau_b`` times the pixel's flux times its area, independently across pixels
and periods, and each photon is uniform within its pixel. This is the
per-pixel Poisson process of the observation model, drawn literally.

Random domains: ``exposure`` draws the period durations, ``photons`` the
counts and positions. Both depend only on the replicate seed, so every arm
run on the same seed and image sees the same stream.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.apps.photon_flux.config import StreamConfig
from src.core.utils.randomness import RandomDomains


@dataclass(frozen=True)
class PhotonStream:
    """Photons of one stream, grouped by exposure period.

    Attributes:
        positions: ``(N, 2)`` photon positions on the unit square, in period
            order and, within a period, in random order.
        periods: ``(N,)`` index of each photon's period; 0 is the initial
            period.
        durations: ``(B + 1,)`` duration of each period, the initial one first.
    """

    positions: np.ndarray
    periods: np.ndarray
    durations: np.ndarray

    @property
    def period_count(self) -> int:
        """Number of periods, the initial one included."""
        return len(self.durations)

    def period_positions(self, period: int) -> np.ndarray:
        """Positions of the photons of one period."""
        return self.positions[self.periods == period]

    @property
    def total_exposure(self) -> float:
        """Duration of all periods together."""
        return float(self.durations.sum())


def period_durations(stream: StreamConfig, flux_integral: float,
                     rng: np.random.Generator) -> np.ndarray:
    """Durations of the initial and subsequent periods of one stream.

    The initial period expects ``stream.initial_expected_count`` photons. The
    subsequent periods fill the remaining expected count; the last is cut so
    that the total exposure expects ``stream.expected_count`` photons.
    """
    initial = stream.initial_expected_count / flux_integral
    remaining = (stream.expected_count - stream.initial_expected_count) / flux_integral
    center = stream.period_center_count / flux_integral
    half_log_spread = 0.5 * np.log(stream.period_duration_spread)
    durations = [initial]
    elapsed = 0.0
    while elapsed < remaining:
        duration = center * float(np.exp(rng.uniform(-half_log_spread, half_log_spread)))
        duration = min(duration, remaining - elapsed)
        durations.append(duration)
        elapsed += duration
    return np.asarray(durations)


def simulate_stream(true_flux: np.ndarray, stream: StreamConfig,
                    domains: RandomDomains) -> PhotonStream:
    """Draw one photon stream from the per-pixel Poisson model."""
    resolution = true_flux.shape[0]
    pixel_area = 1.0 / resolution ** 2
    flux_integral = float(true_flux.mean())
    durations = period_durations(stream, flux_integral, domains.stream("exposure"))
    rng = domains.stream("photons")
    pixel_means = true_flux.ravel() * pixel_area
    positions, periods = [], []
    for period, duration in enumerate(durations):
        counts = rng.poisson(duration * pixel_means)
        pixels = np.repeat(np.arange(counts.size), counts)
        rng.shuffle(pixels)
        rows, columns = np.divmod(pixels, resolution)
        jitter = rng.random((len(pixels), 2))
        positions.append(np.stack([columns + jitter[:, 0], rows + jitter[:, 1]], axis=1) / resolution)
        periods.append(np.full(len(pixels), period, np.int64))
    return PhotonStream(np.concatenate(positions), np.concatenate(periods), durations)
