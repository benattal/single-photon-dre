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
- ``kde-adaptive``: Gaussian kernels whose per-photon width is the distance
  to the photon's ``k``-th nearest other photon, ``k = k0 * N ** (2/3)``
  (the sample-point estimator of Breiman, Meisel and Purcell, as in
  adaptive photon mapping): narrow where photons are dense;
- ``kde-lscv``: Gaussian kernels of one bandwidth chosen from the photons
  alone by least-squares cross-validation (exact pair sums up to 2000
  photons, binned FFT pair sums above);
- ``progressive``: photon ``i`` in arrival order has radius
  ``r1 * i ** ((alpha - 1) / 2)``;
- ``ppm``: per-pixel progressive photon mapping (Hachisuka, Ogaki and
  Jensen 2008), one photon per pass: each pixel's radius shrinks with the
  photons it has gathered, ``R'^2 = R^2 (n + alpha) / (n + 1)``, so dense
  regions sharpen first;
- ``rdp``: multiscale Poisson intensity estimation (Kolaczyk and Nowak):
  a recursive dyadic partition pruned by penalized Poisson likelihood
  (``c log N`` per leaf), piecewise constant, averaged over shifted
  partitions;
- ``voronoi``: the photons in each clipped Voronoi cell of the first
  ``ceil(N / kappa)`` photons over the cell's area;
- ``dtfe``: the Delaunay tessellation field estimate on the same sites,
  linear on the triangles of the sites and their reflections across the
  sides, each site's value the photon mass of its star over the star's area;
- ``voronoi-resampled``: the mean over ``ceil(m0 * kappa)`` independent
  thinnings with retention ``1 / kappa`` of the thinned Voronoi estimate
  divided by the retention.

The Voronoi family's photons per cell, ``kappa = max(1, kappa0 * N ** gamma)``,
plays the role of a kernel radius that shrinks as photons arrive: with
``gamma`` in (0, 1) the cells shrink while the photons in each grow, which
makes the estimates consistent. ``kappa = 1`` gives the classical Voronoi
and DTFE estimators, one photon per cell.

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
# Point-kernel pairs per block of a dense Gaussian evaluation (bounds memory).
KERNEL_BLOCK = 1 << 23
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
        variance = self.widths ** 2
        values = np.empty(len(points))
        block = max(1, KERNEL_BLOCK // max(len(self.centers), 1))
        for start in range(0, len(points), block):
            squared = ((points[start:start + block, None, :] - self.centers[None, :, :]) ** 2).sum(-1)
            kernels = np.exp(-0.5 * squared / variance) / (2.0 * math.pi * variance)
            values[start:start + block] = kernels @ self.normalized
        return values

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


class GridFlux:
    """A flux image on a ``resolution``-square pixel grid of the unit square (pixel averages)."""

    def __init__(self, image: np.ndarray) -> None:
        self.image = image

    def at(self, points: np.ndarray) -> np.ndarray:
        side = self.image.shape[0]
        columns = np.clip((points[:, 0] * side).astype(np.int64), 0, side - 1)
        rows = np.clip((points[:, 1] * side).astype(np.int64), 0, side - 1)
        return self.image[rows, columns]

    def pixel_averages(self, resolution: int) -> np.ndarray:
        side = self.image.shape[0]
        if side % resolution:
            raise ValueError(f"the evaluation resolution {resolution} must divide the grid's {side}")
        factor = side // resolution
        return self.image.reshape(resolution, factor, resolution, factor).mean(axis=(1, 3))

    def integral(self) -> float:
        return float(self.image.mean())


def progressive_photon_map(photons: np.ndarray, exposure: float, resolution: int,
                           initial_radius: float, alpha: float) -> np.ndarray:
    """Per-pixel progressive photon mapping with one photon per pass.

    Every pixel center keeps a radius ``R`` (from ``initial_radius``), a
    reduced photon count ``n`` and a reduced flux ``tau``. A photon inside a
    pixel's disc updates it as Hachisuka, Ogaki and Jensen (2008):
    ``n' = n + alpha``, ``R'^2 = R^2 (n + alpha) / (n + 1)``,
    ``tau' = (tau + 1) R'^2 / R^2``. The flux is
    ``tau / (T * area(disc(R) & square))``. Photons are processed in arrival
    order; radii only shrink, so a photon's candidate pixels lie within the
    initial radius.
    """
    centers = (np.arange(resolution) + 0.5) / resolution
    reach = int(np.ceil(initial_radius * resolution))
    offsets = np.arange(-reach, reach + 1)
    stencil_rows, stencil_columns = np.meshgrid(offsets, offsets, indexing="ij")
    stencil_rows, stencil_columns = stencil_rows.ravel(), stencil_columns.ravel()
    radius2 = np.full(resolution * resolution, initial_radius ** 2)
    count = np.zeros(resolution * resolution)
    tau = np.zeros(resolution * resolution)
    for x, y in photons:
        rows = int(y * resolution) + stencil_rows
        columns = int(x * resolution) + stencil_columns
        inside = (rows >= 0) & (rows < resolution) & (columns >= 0) & (columns < resolution)
        rows, columns = rows[inside], columns[inside]
        pixels = rows * resolution + columns
        distance2 = (centers[columns] - x) ** 2 + (centers[rows] - y) ** 2
        hit = distance2 < radius2[pixels]
        pixels = pixels[hit]
        shrink = (count[pixels] + alpha) / (count[pixels] + 1.0)
        tau[pixels] = (tau[pixels] + 1.0) * shrink
        radius2[pixels] *= shrink
        count[pixels] += alpha
    rows, columns = np.divmod(np.arange(resolution * resolution), resolution)
    area = disc_square_area(np.stack([centers[columns], centers[rows]], axis=1), np.sqrt(radius2))
    return (tau / (exposure * area)).reshape(resolution, resolution)


def dyadic_partition_flux(photons: np.ndarray, exposure: float, resolution: int, penalty: float,
                          shifts: int, rng: np.random.Generator) -> np.ndarray:
    """Multiscale Poisson intensity: penalized-likelihood dyadic partitions, averaged over shifts.

    For each shift, the unit square sits at a random pixel offset inside a
    dyadic square of twice its side, with ``2 * resolution`` finest cells per
    side. A node's leaf cost is minus the Poisson log-likelihood of a
    constant flux on its area inside the unit square, ``-(n log(n / (A T)) -
    n)``, plus ``penalty`` if that area is positive; bottom-up, a node is
    split when its children's best costs sum below its leaf cost. The pruned
    partition's flux (count over area and exposure) is averaged over the
    shifts (cycle spinning). Random domain: the caller's (shift offsets).
    """
    side = 2 * resolution
    levels = int(math.log2(side))
    total = np.zeros((resolution, resolution))
    for offset_x, offset_y in rng.integers(resolution, size=(shifts, 2)):
        columns = np.floor(photons[:, 0] * resolution).astype(np.int64) + offset_x
        rows = np.floor(photons[:, 1] * resolution).astype(np.int64) + offset_y
        counts = np.zeros((side, side))
        np.add.at(counts, (rows, columns), 1.0)
        areas = np.zeros((side, side))
        areas[offset_y:offset_y + resolution, offset_x:offset_x + resolution] = 1.0 / resolution ** 2
        level_counts, level_areas, leaf_costs, best = [counts], [areas], [], []
        for level in range(levels + 1):
            n, area = level_counts[level], level_areas[level]
            with np.errstate(divide="ignore", invalid="ignore"):
                loglik = np.where(n > 0, n * np.log(n / np.maximum(area * exposure, 1e-300)) - n, 0.0)
            leaf = -loglik + penalty * (area > 0)
            leaf_costs.append(leaf)
            if level == 0:
                best.append(leaf)
            else:
                children = best[level - 1].reshape(n.shape[0], 2, n.shape[1], 2).sum(axis=(1, 3))
                best.append(np.minimum(leaf, children))
            if level < levels:
                level_counts.append(n.reshape(n.shape[0] // 2, 2, n.shape[1] // 2, 2).sum(axis=(1, 3)))
                level_areas.append(area.reshape(area.shape[0] // 2, 2, area.shape[1] // 2, 2).sum(axis=(1, 3)))
        value = np.zeros((1, 1))
        assigned = np.zeros((1, 1), dtype=bool)
        for level in range(levels, -1, -1):
            if level < levels:
                value = np.repeat(np.repeat(value, 2, axis=0), 2, axis=1)
                assigned = np.repeat(np.repeat(assigned, 2, axis=0), 2, axis=1)
            n, area = level_counts[level], level_areas[level]
            leaf = (leaf_costs[level] <= best[level]) | (level == 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                flux = np.where(area > 0, n / np.maximum(area * exposure, 1e-300), 0.0)
            choose = leaf & ~assigned
            value = np.where(choose, flux, value)
            assigned |= choose
        total += value[offset_y:offset_y + resolution, offset_x:offset_x + resolution]
    return total / shifts


LSCV_CANDIDATES = np.geomspace(5e-4, 0.5, 64)


def lscv_bandwidth(photons: np.ndarray, rng: np.random.Generator, exact_limit: int = 2000,
                   bins: int = 1024) -> float:
    """Least-squares cross-validation bandwidth of a Gaussian KDE, from the photons alone.

    Minimizes ``int f^2 - (2 / N) sum_i f_{-i}(x_i)`` over a log grid of
    bandwidths, with the square's boundary ignored. Up to ``exact_limit``
    photons the pair sums are exact; above it they are binned (photon counts
    on a ``bins``-square grid, pair sums by zero-padded FFT convolution with
    the kernel sampled at bin-center offsets), so every photon takes part at
    any count. ``rng`` is unused; it keeps the baselines' signature.
    """
    count = len(photons)
    if count <= exact_limit:
        squared = ((photons[:, None, :] - photons[None, :, :]) ** 2).sum(-1)
        off_diagonal = ~np.eye(count, dtype=bool)

        def pair_sum(h: float, include_self: bool) -> float:
            values = np.exp(-squared / (2.0 * h * h)) / (2.0 * math.pi * h * h)
            return float(values.sum() if include_self else values[off_diagonal].sum())
    else:
        counts, _, _ = np.histogram2d(photons[:, 1], photons[:, 0], bins=bins, range=[[0.0, 1.0], [0.0, 1.0]])
        transform = np.fft.rfft2(counts, s=(2 * bins, 2 * bins))
        offsets = np.arange(2 * bins)
        distance = np.minimum(offsets, 2 * bins - offsets) / bins
        squared_grid = distance[:, None] ** 2 + distance[None, :] ** 2

        def pair_sum(h: float, include_self: bool) -> float:
            kernel = np.exp(-squared_grid / (2.0 * h * h)) / (2.0 * math.pi * h * h)
            convolved = np.fft.irfft2(transform * np.fft.rfft2(kernel), s=(2 * bins, 2 * bins))[:bins, :bins]
            total = float((counts * convolved).sum())
            return total if include_self else total - count / (2.0 * math.pi * h * h)
    scores = [pair_sum(math.sqrt(2.0) * h, True) / count ** 2
              - 2.0 * pair_sum(h, False) / (count * (count - 1)) for h in LSCV_CANDIDATES]
    return float(LSCV_CANDIDATES[int(np.argmin(scores))])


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
    """Photon counts over the clipped Voronoi cells of the first ``sites`` photons.

    With every photon a site, each cell holds its own photon and the estimate
    is the classical Voronoi estimator ``1 / (T * area)``.
    """

    def __init__(self, photons: np.ndarray, exposure: float, sites: int) -> None:
        self.sites = photons[:sites]
        positions, cells = voronoi_cells(self.sites)
        areas = np.array([0.5 * abs((positions[c, 0] * np.roll(positions[c, 1], -1)
                                     - positions[c, 1] * np.roll(positions[c, 0], -1)).sum())
                          for c in cells])
        counts = np.bincount(exact_nearest(self.sites, photons), minlength=len(self.sites))
        self.cell_flux = counts / (exposure * areas)
        self.total = len(photons) / exposure

    def at(self, points: np.ndarray) -> np.ndarray:
        return self.cell_flux[exact_nearest(self.sites, points)]

    def integral(self) -> float:
        # Every photon lies in exactly one cell.
        return float(self.total)


def _mirrored(points: np.ndarray) -> np.ndarray:
    """``points`` followed by their reflections across the four sides of the square."""
    x, y = points[:, 0], points[:, 1]
    return np.concatenate([points, np.c_[-x, y], np.c_[2.0 - x, y], np.c_[x, -y], np.c_[x, 2.0 - y]])


class DelaunayFieldFlux:
    """DTFE on the first ``sites`` photons: ``star mass / (T * star area)`` at sites, linear on triangles.

    A site's star mass is three for its own photon plus one for every other
    photon, or reflection of one, in a triangle of its star. Each non-site
    photon lies in one triangle and so is counted in three stars, as each
    site photon is counted three times in its own; the interpolated field
    therefore integrates to about ``N / T``. With every photon a site, the
    star mass is three and the estimate is the classical DTFE.
    """

    def __init__(self, photons: np.ndarray, exposure: float, sites: int) -> None:
        mirrored = _mirrored(photons[:sites])
        self.triangulation = Delaunay(mirrored)
        simplices = self.triangulation.simplices
        corners = mirrored[simplices]
        areas = 0.5 * np.abs((corners[:, 1, 0] - corners[:, 0, 0]) * (corners[:, 2, 1] - corners[:, 0, 1])
                             - (corners[:, 2, 0] - corners[:, 0, 0]) * (corners[:, 1, 1] - corners[:, 0, 1]))
        stars = np.zeros(len(mirrored))
        np.add.at(stars, simplices.ravel(), np.repeat(areas, 3))
        mass = np.full(len(mirrored), 3.0)
        if len(photons) > sites:
            containing = self.triangulation.find_simplex(_mirrored(photons[sites:]))
            # Reflections far outside the square fall outside the hull; they
            # lie in no star of a site inside it.
            np.add.at(mass, simplices[containing[containing >= 0]].ravel(), 1.0)
        original = np.arange(len(mirrored)) % sites
        self.vertex_flux = mass[original] / (exposure * stars[original])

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
                self.members.append(VoronoiFlux(kept, retention * exposure, len(kept)))

    def at(self, points: np.ndarray) -> np.ndarray:
        return np.mean([member.at(points) for member in self.members], axis=0)

    def integral(self) -> float:
        return float(np.mean([member.integral() for member in self.members]))


def cell_photons(config: BaselineConfig, count: int) -> float:
    """The Voronoi family's photons per cell, ``max(1, kappa0 * N ** gamma)``.

    At least one: a cell cannot hold fewer photons than its own site.
    """
    return max(1.0, config.cell_photons_scale * count ** config.cell_photons_exponent)


def build_estimate(config: BaselineConfig, photons: np.ndarray, exposure: float,
                   rng: np.random.Generator):
    """The baseline estimate from ``photons`` collected over ``exposure``.

    Photon order is arrival order (used by the progressive radii and the
    Voronoi family's sites).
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
        return GaussianKernels(photons, bandwidth * (pilot / geometric) ** -config.adaptive_sensitivity, weights)
    if config.name == "kde-lscv":
        return GaussianKernels(photons, np.full(count, lscv_bandwidth(photons, rng)), weights)
    if config.name == "ppm":
        return GridFlux(progressive_photon_map(photons, exposure, config.grid_resolution,
                                               config.ppm_initial_radius, config.progressive_alpha))
    if config.name == "rdp":
        return GridFlux(dyadic_partition_flux(photons, exposure, config.grid_resolution,
                                              config.rdp_penalty * math.log(count), config.rdp_shifts, rng))
    if config.name == "kde-adaptive":
        k = min(count - 1, max(1, int(round(config.neighbors_scale * count ** (2.0 / 3.0)))))
        # The nearest point of each photon is itself; column k is its k-th other neighbor.
        _, distances = exact_knn(photons, photons, k + 1)
        return GaussianKernels(photons, distances[:, k], weights)
    if config.name == "progressive":
        order = np.arange(1, count + 1)
        radii = config.progressive_initial_radius * order ** ((config.progressive_alpha - 1.0) / 2.0)
        return GaussianKernels(photons, radii, weights)
    if config.name == "knn":
        k = max(1, int(round(config.neighbors_scale * count ** (2.0 / 3.0))))
        return NearestNeighborFlux(photons, exposure, k)
    kappa = cell_photons(config, count)
    if config.name == "voronoi":
        return VoronoiFlux(photons, exposure, math.ceil(count / kappa))
    if config.name == "dtfe":
        return DelaunayFieldFlux(photons, exposure, math.ceil(count / kappa))
    return ResampledVoronoiFlux(photons, exposure, 1.0 / kappa,
                                math.ceil(config.resample_coverage * kappa), rng)


def pixel_averages(estimate, resolution: int, supersample: int, chunk: int = 131072) -> np.ndarray:
    """The estimate's pixel averages, exact for Gaussian kernels, else supersampled."""
    if isinstance(estimate, (GaussianKernels, GridFlux)):
        return estimate.pixel_averages(resolution)
    points = sample_grid(resolution, supersample)
    values = np.concatenate([estimate.at(points[start:start + chunk])
                             for start in range(0, len(points), chunk)])
    return values.reshape(resolution, supersample, resolution, supersample).mean(axis=(1, 3))


# Photons per batch in a baseline's prequential score.
PREQUENTIAL_BATCH = 4


def baseline_flux(config: BaselineConfig, photons: np.ndarray, exposure: float, resolution: int,
                  supersample: int, rng: np.random.Generator) -> np.ndarray:
    """The baseline's flux image from ``photons`` collected over ``exposure``."""
    return pixel_averages(build_estimate(config, photons, exposure, rng), resolution, supersample)


def baseline_prequential(config: BaselineConfig, stream: PhotonStream, checkpoints: tuple[int, ...],
                         rng: np.random.Generator) -> float:
    """Sum over batches of each batch's Poisson log-likelihood on its time interval.

    A batch is scored under the estimate built from all earlier photons (the
    initial ones included), with their exposure the last earlier arrival.
    """
    total = 0.0
    for batch in stream.batches(PREQUENTIAL_BATCH, checkpoints):
        estimate = build_estimate(config, stream.positions[:batch.first], stream.elapsed(batch.first), rng)
        interval = stream.elapsed(batch.stop) - stream.elapsed(batch.first)
        values = estimate.at(stream.positions[batch.first:batch.stop])
        total += float(np.log(values).sum() - interval * estimate.integral())
    return total
