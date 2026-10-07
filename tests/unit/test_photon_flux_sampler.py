"""Todo 11 gates (fast part): reversibility and stationarity of the topology moves."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from src.apps.photon_flux.config import SamplerConfig
from src.apps.photon_flux.mesh import exchanged, initial_voronoi_fit
from src.apps.photon_flux.sampler import (
    DivisionParameters, MeshPosterior, MeshSampler, Prior, mergeable_edges, propose_division,
    propose_merge)


def _mesh(seed: int, sites: int = 20):
    rng = np.random.default_rng(seed)
    mesh = initial_voronoi_fit(rng.random((sites, 2)), exposure=1.0)
    mesh.log_colors = mesh.log_colors + 0.2 * rng.standard_normal(mesh.corner_count)
    return mesh, rng


def _canonical_cells(mesh) -> set[tuple[int, ...]]:
    return {tuple(np.roll(cell, -int(np.argmin(cell)))) for cell in mesh.cells}


def test_a_merge_exactly_inverts_a_division() -> None:
    checked = 0
    for seed in range(12):
        mesh, rng = _mesh(seed)
        spacing = 1.0 / math.sqrt(mesh.cell_count)
        for _ in range(40):
            cell = int(rng.integers(mesh.cell_count))
            angle = float(rng.uniform(0.0, math.pi))
            normal = np.array([math.cos(angle), math.sin(angle)])
            projections = mesh.positions[mesh.cells[cell]] @ normal
            parameters = DivisionParameters(
                cell, angle, float(rng.uniform(projections.min(), projections.max())),
                tuple(rng.normal(0.0, 0.05 * spacing, 2)), tuple(rng.normal(0.0, 0.3, 2)))
            division = propose_division(mesh, parameters, 0.05 * spacing, 0.3)
            if division is None:
                continue
            divided_mesh, forward_ratio = division
            new_corners = (mesh.corner_count, mesh.corner_count + 1)
            merge = propose_merge(divided_mesh, *new_corners, 0.05 * spacing, 0.3)
            assert merge is not None
            restored, reverse_ratio, recovered = merge
            assert np.allclose(restored.positions, mesh.positions, atol=1e-12)
            assert np.allclose(restored.log_colors, mesh.log_colors, atol=1e-12)
            assert _canonical_cells(restored) == _canonical_cells(mesh)
            # The merge keeps the union at one of the two cells' indices, so the
            # recovered cell is compared by its corners, not its index.
            original = tuple(np.roll(mesh.cells[cell], -int(np.argmin(mesh.cells[cell]))))
            ring = restored.cells[recovered.cell]
            assert tuple(np.roll(ring, -int(np.argmin(ring)))) == original
            assert math.isclose(recovered.angle, parameters.angle, abs_tol=1e-9)
            assert math.isclose(recovered.offset, parameters.offset, abs_tol=1e-12)
            assert math.isclose(forward_ratio, -reverse_ratio, abs_tol=1e-6)
            checked += 1
    assert checked > 20


def test_an_exchange_is_undone_by_the_opposite_turn() -> None:
    mesh, _ = _mesh(1, sites=40)
    for a, b in mesh.interior_edges():
        for turn in (1, -1):
            once = exchanged(mesh, a, b, turn)
            if once is None:
                continue
            twice = exchanged(once, a, b, -turn)
            assert twice is not None
            assert np.allclose(twice.positions, mesh.positions, atol=1e-14)
            assert _canonical_cells(twice) == _canonical_cells(mesh)


def test_exchange_only_chain_visits_states_in_proportion_to_the_posterior() -> None:
    mesh, rng = _mesh(4, sites=6)
    photons = rng.random((60, 2))
    prior = Prior(mean_cells=6.0, color_mean=float(np.mean(mesh.log_colors)), color_std=1.0)
    posterior = MeshPosterior(photons, 2.0, "mle", 4.0, prior, rng)
    chain = MeshSampler(SamplerConfig(), mesh, posterior, 1.0 / math.sqrt(6), np.random.default_rng(7))
    counts: Counter = Counter()
    potentials: dict = {}
    for _ in range(20_000):
        chain.exchange()
        key = (tuple(sorted(_canonical_cells(chain.mesh))), tuple(np.round(chain.mesh.positions, 9).ravel()))
        counts[key] += 1
        potentials.setdefault(key, chain.potential)
    assert len(counts) >= 2
    states = list(counts)
    frequency = np.array([counts[s] for s in states], float) / sum(counts.values())
    weights = np.exp(-(np.array([potentials[s] for s in states]) - min(potentials.values())))
    expected = weights / weights.sum()
    visible = expected > 0.02
    assert np.allclose(frequency[visible], expected[visible], atol=0.03), (frequency, expected)
