"""Kernel-family baselines: flux estimates from all photons of a run.

Each photon is weighted by one over the exposure of the photons used, so
every estimate is a flux in the true image's units. The estimators and their
smoothing schedules are the concept's baseline table:

- ``kde``: Gaussian kernels of bandwidth ``h0 * N ** (-1/6)``, each
  renormalized to unit mass inside the square;
- ``knn``: the photon-map estimate ``k / (T * area(disc_k(x) & square))``
  with ``k = k0 * N ** (2/3)``;
- ``abramson``: Gaussian kernels with Abramson's per-photon bandwidths
  ``h * (pilot(x_i) / g) ** (-1/2)`` around the fixed KDE pilot;
- ``progressive``: photon ``i`` in arrival order has radius
  ``r1 * i ** ((alpha - 1) / 2)``;
- ``voronoi``: one photon over its clipped Voronoi cell's area;
- ``dtfe``: the Delaunay tessellation field estimate, linear on the
  triangles of the photons and their reflections across the sides;
- ``voronoi-resampled``: the mean over independent thinnings with retention
  ``rho`` of the thinned Voronoi estimate divided by ``rho``.

Every neighbor query goes through ``neighbors`` (FAISS). Random domain:
``baseline`` (thinnings).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay
from scipy.special import erf

from src.apps.photon_flux.config import BaselineConfig
from src.apps.photon_flux.mesh import sample_grid, voronoi_cells
from src.apps.photon_flux.neighbors import exact_knn, exact_nearest
from src.apps.photon_flux.photons import PhotonStream


DISC_QUADRATURE = 64
# Midpoint grid side for integrals with no closed form (k-NN, DTFE).
INTEGRAL_GRID = 128


def _interval_masses(centers: np.ndarray, widths: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Gaussian masses of each interval ``[edges[j], edges[j + 1]]``, ``(N, J)``."""
    scale = 1.0 / (widths[:, None] * math.sqrt(2.0))
    cumulative = 0.5 * erf((edges[None, :] - centers[:, None]) * scale)
    return np.diff(cumulative, axis=1)


@dataclass
class GaussianKernels:
    """A sum of square-truncated isotropic Gaussians with photon weights."""

    centers: np.ndarray
    widths: np.ndarray
    weights: np.ndarray

    def __post_init__(self) -> None:
        unit = np.array([0.0, 1.0])
        inside_x = _interval_masses(self.centers[:, 0], self.widths, unit)[:, 0]
        inside_y = _interval_masses(self.centers[:, 1], self.widths, unit)[:, 0]
        self.normalized = self.weights / (inside_x * inside_y)

    def at(self, points: np.ndarray) -> np.ndarray:
        squared = ((points[:, None, :] - self.centers[None, :, :]) ** 2).sum(-1)
        variance = self.widths ** 2
        kernels = np.exp(-0.5 * squared / variance) / (2.0 * math.pi * variance)
        return kernels @ self.normalized

    def pixel_averages(self, resolution: int) -> np.ndarray:
        edges = np.arange(resolution + 1) / resolution
        masses_x = _interval_masses(self.centers[:, 0], self.widths, edges)
        masses_y = _interval_masses(self.centers[:, 1], self.widths, edges)
        return (masses_y.T * self.normalized) @ masses_x * resolution ** 2

    def integral(self) -> float:
        return float(self.weights.sum())


def disc_square_area(centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Area of each disc intersected with the unit square.

    Discs inside the square have area ``pi r^2``; the others use a midpoint
    rule in ``x`` over the clipped chord lengths.
    """
    area = np.pi * radii ** 2
    crossing = ((centers - radii[:, None] < 0.0) | (centers + radii[:, None] > 1.0)).any(axis=1)
    if crossing.any():
        area[crossing] = _clipped_disc_area(centers[crossing], radii[crossing])
    return area


def _clipped_disc_area(centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    nodes = (np.arange(DISC_QUADRATURE) + 0.5) / DISC_QUADRATURE
    low = np.clip(centers[:, 0] - radii, 0.0, 1.0)
    high = np.clip(centers[:, 0] + radii, 0.0, 1.0)
    x = low[:, None] + (high - low)[:, None] * nodes[None, :]
    half = np.sqrt(np.clip(radii[:, None] ** 2 - (x - centers[:, 0, None]) ** 2, 0.0, None))
    span = (np.clip(centers[:, 1, None] + half, 0.0, 1.0)
            - np.clip(centers[:, 1, None] - half, 0.0, 1.0))
    return span.mean(axis=1) * (high - low)


class NearestNeighborFlux:
    """The photon-map (balloon) estimate with ``k`` neighbors."""

    def __init__(self, photons: np.ndarray, exposure: float, k: int) -> None:
        self.photons, self.exposure, self.k = photons, exposure, min(k, len(photons))

    def at(self, points: np.ndarray) -> np.ndarray:
        _, distances = exact_knn(self.photons, points, self.k)
        return self.k / (self.exposure * disc_square_area(points, distances[:, -1]))

    def integral(self) -> float:
        return float(self.at(sample_grid(INTEGRAL_GRID, 1)).mean())


class VoronoiFlux:
    """One photon over its clipped Voronoi cell's area."""

    def __init__(self, photons: np.ndarray, exposure: float) -> None:
        self.photons, self.exposure = photons, exposure
        positions, cells = voronoi_cells(photons)
        areas = np.array([0.5 * abs((positions[c, 0] * np.roll(positions[c, 1], -1)
                                     - positions[c, 1] * np.roll(positions[c, 0], -1)).sum())
                          for c in cells])
        self.cell_flux = 1.0 / (exposure * areas)

    def at(self, points: np.ndarray) -> np.ndarray:
        return self.cell_flux[exact_nearest(self.photons, points)]

    def integral(self) -> float:
        # Each cell holds one photon: the cell fluxes integrate to N / T.
        return float(len(self.photons) / self.exposure)


class DelaunayFieldFlux:
    """DTFE: ``3 / (T * star area)`` at photons, linear on Delaunay triangles."""

    def __init__(self, photons: np.ndarray, exposure: float) -> None:
        x, y = photons[:, 0], photons[:, 1]
        count = len(photons)
        mirrored = np.concatenate([photons, np.c_[-x, y], np.c_[2.0 - x, y],
                                   np.c_[x, -y], np.c_[x, 2.0 - y]])
        self.triangulation = Delaunay(mirrored)
        corners = mirrored[self.triangulation.simplices]
        areas = 0.5 * np.abs((corners[:, 1, 0] - corners[:, 0, 0]) * (corners[:, 2, 1] - corners[:, 0, 1])
                             - (corners[:, 2, 0] - corners[:, 0, 0]) * (corners[:, 1, 1] - corners[:, 0, 1]))
        stars = np.zeros(len(mirrored))
        np.add.at(stars, self.triangulation.simplices.ravel(), np.repeat(areas, 3))
        original = np.arange(len(mirrored)) % count
        self.vertex_flux = 3.0 / (exposure * stars[original])

    def at(self, points: np.ndarray) -> np.ndarray:
        simplices = self.triangulation.find_simplex(points)
        transforms = self.triangulation.transform[simplices]
        partial = np.einsum("pij,pj->pi", transforms[:, :2], points - transforms[:, 2])
        barycentric = np.c_[partial, 1.0 - partial.sum(axis=1)]
        values = self.vertex_flux[self.triangulation.simplices[simplices]]
        return (barycentric * values).sum(axis=1)

    def integral(self) -> float:
        return float(self.at(sample_grid(INTEGRAL_GRID, 1)).mean())


class ResampledVoronoiFlux:
    """Mean of thinned Voronoi estimates divided by the retention."""

    def __init__(self, photons: np.ndarray, exposure: float, retention: float,
                 resamples: int, rng: np.random.Generator) -> None:
        self.members = []
        for _ in range(resamples):
            kept = photons[rng.random(len(photons)) < retention]
            if len(kept) >= 2:
                self.members.append(VoronoiFlux(kept, retention * exposure))

    def at(self, points: np.ndarray) -> np.ndarray:
        return np.mean([member.at(points) for member in self.members], axis=0)

    def integral(self) -> float:
        return float(np.mean([member.integral() for member in self.members]))


def build_estimate(config: BaselineConfig, photons: np.ndarray, exposure: float,
                   rng: np.random.Generator):
    """The baseline estimate from ``photons`` collected over ``exposure``.

    Photon order is arrival order (used by the progressive radii).
    """
    count = len(photons)
    weights = np.full(count, 1.0 / exposure)
    if config.name == "kde":
        bandwidth = config.bandwidth_scale * count ** (-1.0 / 6.0)
        return GaussianKernels(photons, np.full(count, bandwidth), weights)
    if config.name == "abramson":
        bandwidth = config.bandwidth_scale * count ** (-1.0 / 6.0)
        pilot = GaussianKernels(photons, np.full(count, bandwidth), weights).at(photons)
        geometric = math.exp(float(np.log(pilot).mean()))
        return GaussianKernels(photons, bandwidth * (pilot / geometric) ** -0.5, weights)
    if config.name == "progressive":
        order = np.arange(1, count + 1)
        radii = config.progressive_initial_radius * order ** ((config.progressive_alpha - 1.0) / 2.0)
        return GaussianKernels(photons, radii, weights)
    if config.name == "knn":
        k = max(1, int(round(config.neighbors_scale * count ** (2.0 / 3.0))))
        return NearestNeighborFlux(photons, exposure, k)
    if config.name == "voronoi":
        return VoronoiFlux(photons, exposure)
    if config.name == "dtfe":
        return DelaunayFieldFlux(photons, exposure)
    return ResampledVoronoiFlux(photons, exposure, config.retention, config.resamples, rng)


def pixel_averages(estimate, resolution: int, supersample: int, chunk: int = 131072) -> np.ndarray:
    """The estimate's pixel averages, exact for Gaussian kernels, else supersampled."""
    if isinstance(estimate, GaussianKernels):
        return estimate.pixel_averages(resolution)
    points = sample_grid(resolution, supersample)
    values = np.concatenate([estimate.at(points[start:start + chunk])
                             for start in range(0, len(points), chunk)])
    return values.reshape(resolution, supersample, resolution, supersample).mean(axis=(1, 3))


def baseline_flux(config: BaselineConfig, stream: PhotonStream, resolution: int,
                  supersample: int, rng: np.random.Generator) -> np.ndarray:
    """The baseline's flux image from every photon of the stream."""
    estimate = build_estimate(config, stream.positions, stream.total_exposure, rng)
    return pixel_averages(estimate, resolution, supersample)


def baseline_prequential(config: BaselineConfig, stream: PhotonStream,
                         rng: np.random.Generator) -> float:
    """Sum over subsequent periods of each period's Poisson log-likelihood.

    Period ``b`` is scored under the estimate built from the photons of the
    periods before it, the initial period included.
    """
    total = 0.0
    for period in range(1, stream.period_count):
        before = stream.periods < period
        photons = stream.positions[before]
        if len(photons) < 3:
            continue
        estimate = build_estimate(config, photons, float(stream.durations[:period].sum()), rng)
        duration = float(stream.durations[period])
        current = stream.period_positions(period)
        integral = estimate.integral()
        values = estimate.at(current) if len(current) else np.zeros(0)
        total += float(np.log(duration * values).sum() - duration * integral)
    return total
