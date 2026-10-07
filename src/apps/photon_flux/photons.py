"""Photon streams simulated from a true flux image.

The exposure is a per-pixel Poisson process: over an exposure of length
``T`` each pixel's count is Poisson with mean ``T`` times the pixel's flux
times its area, independently across pixels; each photon is uniform within
its pixel and its arrival time uniform on ``[0, T]``. The exposure is drawn
long enough to hold ``final_count`` photons (extended by further exposures
when it does not), and the stream is its first ``final_count`` photons in
arrival order.

The first ``initial_count`` photons build the initial mesh. The later
photons are grouped into batches of a fixed number of photons, cut at the
checkpoints. Given their number, a batch's photons are independent draws
from the normalized flux; the absolute scale comes from the flux estimated
by all earlier photons, their count over the elapsed time.

Random domains: ``photons`` draws counts, positions and arrival times; it
depends only on the replicate seed, so every arm run on the same seed and
image sees the same stream. ``load_or_simulate`` caches streams on disk
under a key of the stream configuration, the seed and ``STREAM_FORMAT``;
because named domains do not depend on draw order, a cached stream leaves
every other domain's draws unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.apps.photon_flux.config import StreamConfig
from src.core.utils.randomness import RandomDomains


# Bump when the simulator's draws change, so cached streams are not reused.
STREAM_FORMAT = 3


# Expected photons of each exposure drawn, relative to the photons still needed.
EXPOSURE_MARGIN = 1.3


@dataclass(frozen=True)
class Batch:
    """Photons ``first`` to ``stop - 1`` of the stream (arrival order)."""

    first: int
    stop: int

    @property
    def size(self) -> int:
        return self.stop - self.first


@dataclass(frozen=True)
class PhotonStream:
    """One stream's photons in arrival order.

    Attributes:
        positions: ``(N, 2)`` photon positions on the unit square.
        times: ``(N,)`` arrival times, increasing.
        initial_count: Photons building the initial mesh.
    """

    positions: np.ndarray
    times: np.ndarray
    initial_count: int

    @property
    def initial_photons(self) -> np.ndarray:
        return self.positions[:self.initial_count]

    def elapsed(self, count: int) -> float:
        """Arrival time of the ``count``-th photon: the exposure of the first ``count``."""
        return float(self.times[count - 1])

    def flux_estimate(self, count: int) -> float:
        """Flux from the first ``count`` photons: their count over their exposure."""
        return count / self.elapsed(count)

    def batches(self, size: int, checkpoints: tuple[int, ...]) -> list[Batch]:
        """Consecutive batches of ``size`` photons after the initial ones, cut at checkpoints."""
        cuts = sorted({count for count in checkpoints if count > self.initial_count} | {len(self.times)})
        batches, first = [], self.initial_count
        for cut in cuts:
            while first < cut:
                stop = min(first + size, cut)
                batches.append(Batch(first, stop))
                first = stop
        return batches


def simulate_stream(true_flux: np.ndarray, stream: StreamConfig,
                    domains: RandomDomains) -> PhotonStream:
    """Draw one photon stream from the per-pixel Poisson model."""
    resolution = true_flux.shape[0]
    pixel_means = true_flux.ravel() / resolution ** 2
    flux_integral = float(true_flux.mean())
    rng = domains.stream("photons")
    positions, times = [], []
    elapsed, received = 0.0, 0
    while received < stream.final_count:
        duration = EXPOSURE_MARGIN * (stream.final_count - received) / flux_integral
        counts = rng.poisson(duration * pixel_means)
        pixels = np.repeat(np.arange(counts.size), counts)
        rows, columns = np.divmod(pixels, resolution)
        jitter = rng.random((len(pixels), 2))
        positions.append(np.stack([columns + jitter[:, 0], rows + jitter[:, 1]], axis=1) / resolution)
        times.append(elapsed + duration * rng.random(len(pixels)))
        elapsed += duration
        received += len(pixels)
    positions, times = np.concatenate(positions), np.concatenate(times)
    order = np.argsort(times, kind="stable")[:stream.final_count]
    return PhotonStream(positions[order], times[order], stream.initial_count)


def stream_key(stream: StreamConfig, replicate: int) -> str:
    """Cache key of one replicate stream."""
    description = json.dumps({"stream": asdict(stream), "replicate": replicate,
                              "format": STREAM_FORMAT}, sort_keys=True)
    return hashlib.sha256(description.encode("utf-8")).hexdigest()[:24]


def load_or_simulate(true_flux: np.ndarray, stream: StreamConfig, replicate: int,
                     cache: str | None) -> PhotonStream:
    """The replicate's stream, from the cache directory when present."""
    if cache is None:
        return simulate_stream(true_flux, stream, RandomDomains(replicate))
    path = Path(cache) / f"{stream.image}-{stream_key(stream, replicate)}.npz"
    if path.is_file():
        with np.load(path) as saved:
            return PhotonStream(saved["positions"], saved["times"], stream.initial_count)
    photons = simulate_stream(true_flux, stream, RandomDomains(replicate))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(temporary, positions=photons.positions, times=photons.times)
    os.replace(temporary, path)
    return photons
