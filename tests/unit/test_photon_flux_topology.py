"""Todo 10 gates: neighbor exchanges, divisions, merges, promotion."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.apps.photon_flux.config import MeshGradientMethod, StreamConfig, TopologyConfig
from src.apps.photon_flux.data import analytic_flux
from src.apps.photon_flux.fitting import MeshFitter
from src.apps.photon_flux.mesh import INTERIOR, divided, exchanged, initial_voronoi_fit, merged
from src.apps.photon_flux.photons import simulate_stream
from src.core.utils.randomness import RandomDomains


def _mesh(seed: int = 0, sites: int = 40):
    rng = np.random.default_rng(seed)
    mesh = initial_voronoi_fit(rng.random((sites, 2)), exposure=1.0)
    mesh.log_colors = mesh.log_colors + 0.3 * rng.standard_normal(mesh.corner_count)
    return mesh, rng


def test_exchanges_keep_cells_convex_and_corners_shared_by_three() -> None:
    mesh, _ = _mesh(1)
    applied = 0
    for a, b in mesh.interior_edges():
        result = exchanged(mesh, a, b)
        if result is None:
            continue
        applied += 1
        assert result.is_valid()
        assert result.cell_count == mesh.cell_count
        assert len(result.corner_cells[a]) == 3 and len(result.corner_cells[b]) == 3
        assert abs(result.areas().sum() - 1.0) < 1e-12
    assert applied > 0


def test_divisions_keep_cells_convex_and_the_cut_edges_field() -> None:
    mesh, rng = _mesh(2)
    colors = np.exp(mesh.log_colors)
    for cell in range(mesh.cell_count):
        center = mesh.positions[mesh.cells[cell]].mean(axis=0)
        angle = rng.uniform(0, np.pi)
        outcome = divided(mesh, cell, center, np.array([np.cos(angle), np.sin(angle)]))
        if outcome is None:
            continue
        result, new_corners = outcome
        assert result.is_valid()
        assert result.cell_count == mesh.cell_count + 1
        assert abs(result.areas().sum() - 1.0) < 1e-12
        for corner in new_corners:
            # The new corner lies on an old edge with the edge's linear color.
            neighbors = [c for c in result.cells if corner in c]
            for owner in neighbors:
                ring = list(owner)
                k = ring.index(corner)
                i, j = ring[k - 1], ring[(k + 1) % len(ring)]
                if i < mesh.corner_count and j < mesh.corner_count:
                    pi, pj, p = mesh.positions[i], mesh.positions[j], result.positions[corner]
                    t = np.linalg.norm(p - pi) / np.linalg.norm(pj - pi)
                    if abs((pj - pi)[0] * (p - pi)[1] - (pj - pi)[1] * (p - pi)[0]) < 1e-12:
                        expected = (1 - t) * colors[i] + t * colors[j]
                        assert abs(np.exp(result.log_colors[corner]) - expected) < 1e-12 * expected


def test_merges_keep_cells_convex() -> None:
    mesh, _ = _mesh(3)
    applied = 0
    for a, b in mesh.interior_edges():
        result = merged(mesh, a, b)
        if result is None:
            continue
        applied += 1
        assert result.is_valid()
        assert result.cell_count == mesh.cell_count - 1
        assert abs(result.areas().sum() - 1.0) < 1e-12
    assert applied > 0


def _fitter(topology: TopologyConfig, seed: int = 0) -> MeshFitter:
    truth = analytic_flux("test-bump", 128)
    stream_config = StreamConfig(image="test-bump", resolution=128, final_count=300, checkpoints=(100, 300))
    stream = simulate_stream(truth, stream_config, RandomDomains(seed))
    return MeshFitter(replace(MeshGradientMethod(), topology=topology), stream,
                      stream_config.checkpoints, RandomDomains(seed))


def test_promoted_photons_leave_the_objective() -> None:
    fitter = _fitter(TopologyConfig(divisions=True))
    kept = fitter.promote(fitter.stream.positions[100:110], 1.0)
    assert len(kept) == 0
    assert fitter.mesh.cell_count > 100 and fitter.mesh.is_valid()


def test_promotion_follows_the_growth_target() -> None:
    fitter = _fitter(TopologyConfig(divisions=True, division_exponent=1.0 / 3.0))
    fitter.received = 100
    assert fitter.promotion_probability() == 1.0 / 3.0
    fitter.received = 800
    assert abs(fitter.promotion_probability() - (1.0 / 3.0) * 8.0 ** (-2.0 / 3.0)) < 1e-12


def test_objective_driven_moves_never_raise_the_objective() -> None:
    fitter = _fitter(TopologyConfig(exchange_rule="objective", merges=True, candidates_per_round=64))
    for batch in fitter.stream.batches(4, fitter.checkpoints)[:15]:
        fitter.receive(batch)
    before = fitter._objective_value(fitter.mesh, None)
    fitter.topology_round()
    after = fitter._objective_value(fitter.mesh, None)
    assert after <= before + 1e-12
    assert fitter.mesh.is_valid()
    # Corners removed by merges belong to no cell; every other interior corner
    # is shared by at least two cells.
    assert all(not cells or kind != INTERIOR or len(cells) >= 2
               for kind, cells in zip(fitter.mesh.kinds, fitter.mesh.corner_cells))
