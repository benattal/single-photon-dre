"""The Voronoi family reduces to the classical estimators at one photon per cell and keeps its mass."""

from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay

from src.apps.photon_flux.baselines import DelaunayFieldFlux, VoronoiFlux, build_estimate, cell_photons
from src.apps.photon_flux.config import BaselineConfig
from src.apps.photon_flux.mesh import sample_grid, voronoi_cells


def _photons(count: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((count, 2)) ** np.array([1.0, 1.5])


def test_one_photon_per_cell_is_the_classical_voronoi_estimator() -> None:
    photons, exposure = _photons(200), 2.0
    positions, cells = voronoi_cells(photons)
    areas = np.array([0.5 * abs((positions[c, 0] * np.roll(positions[c, 1], -1)
                                 - positions[c, 1] * np.roll(positions[c, 0], -1)).sum()) for c in cells])
    estimate = VoronoiFlux(photons, exposure, len(photons))
    np.testing.assert_allclose(estimate.cell_flux, 1.0 / (exposure * areas), rtol=1e-12)


def test_one_photon_per_cell_is_the_classical_dtfe() -> None:
    photons, exposure = _photons(150), 1.5
    x, y = photons[:, 0], photons[:, 1]
    mirrored = np.concatenate([photons, np.c_[-x, y], np.c_[2.0 - x, y], np.c_[x, -y], np.c_[x, 2.0 - y]])
    triangulation = Delaunay(mirrored)
    corners = mirrored[triangulation.simplices]
    first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    areas = 0.5 * np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    stars = np.zeros(len(mirrored))
    np.add.at(stars, triangulation.simplices.ravel(), np.repeat(areas, 3))
    classical = 3.0 / (exposure * stars[np.arange(len(mirrored)) % len(photons)])
    np.testing.assert_allclose(DelaunayFieldFlux(photons, exposure, len(photons)).vertex_flux, classical,
                               rtol=1e-12)


def test_counted_cells_keep_the_photon_mass() -> None:
    photons, exposure = _photons(4000, seed=1), 4.0
    grid = sample_grid(256, 1)
    voronoi = VoronoiFlux(photons, exposure, 200)
    assert abs(voronoi.at(grid).mean() * exposure / len(photons) - 1.0) < 0.02
    dtfe = DelaunayFieldFlux(photons, exposure, 200)
    assert abs(dtfe.at(grid).mean() * exposure / len(photons) - 1.0) < 0.03


def test_photons_per_cell_grow_without_bound_while_cells_shrink() -> None:
    config = BaselineConfig(name="voronoi", cell_photons_scale=0.3, cell_photons_exponent=0.5)
    kappas = [cell_photons(config, count) for count in (10**3, 10**5, 10**7)]
    assert kappas[0] < kappas[1] < kappas[2]
    assert all(count / kappa < (10 * count) / cell_photons(config, 10 * count)
               for count, kappa in zip((10**3, 10**5), kappas))
    classical = BaselineConfig(name="voronoi", cell_photons_scale=1.0, cell_photons_exponent=0.0)
    estimate = build_estimate(classical, _photons(300), 1.0, np.random.default_rng(0))
    assert len(estimate.sites) == 300
