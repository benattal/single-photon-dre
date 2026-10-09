"""Heavier gates of the sparse-photon flux plan (todos 6 to 9).

Usage:

    python scripts/verify/verify_photon_flux_gates.py [--gate NAME ...] [--json PATH]

Gates (each prints its numbers and PASS or FAIL):

- ``kde-slope``: on the bump test image at 128 x 128, fixed KDE and
  progressive KDE (alpha = 2/3) with constants selected against the true
  image have a log-log slope of relative squared error against photon count
  within 0.1 of -2/3 over [2e2, 1e5] (a stream must extend past its
  100-photon initial count); the classical Voronoi estimator (one
  photon per cell) stops decreasing.
- ``baseline-consistency``: on the bump test image at 256 x 256, every
  baseline arm, with its preset constants, has a log-log error slope of at
  most -0.3 over [1e3, 1e5] photons: the estimates converge. The classical
  one-photon-per-cell Voronoi and DTFE estimators and the fixed-retention
  resample-smoothed estimator are recorded beside them as references.
- ``initial-fit-scaling``: the initial Voronoi fit's time over ``N log N``
  stays within a factor of two over N in [1e3, 1e6].
- ``objective-agreement``: on a fixed mesh with the linear-ramp target and
  1e5 photons, every objective's fitted corner colors match the ramp within
  sampling error (median relative error below 5%); and the difference
  between NCE's colors at nu = 1 and nu = 64, fitted on the same photons,
  shrinks by at least a factor of two from 1e5 to 1e6 photons, so nu moves
  only the finite-sample error, not the fixed point.
- ``ground-truth-exact``: the ground-truth fit drives the relative squared
  error below 1e-8 on the constant and linear-ramp test images.
- ``geweke``: the sampler's successive-conditional simulator (photons
  resimulated from each state's field, then one chain iteration) keeps the
  log-color moments at their prior values, within four batch-means standard
  errors.

The unit tests under ``tests/unit/test_photon_flux_*.py`` hold the fast gates.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.apps.photon_flux.baselines import build_estimate, pixel_averages  # noqa: E402
from src.apps.photon_flux.config import (  # noqa: E402
    BaselineConfig, GroundTruthConfig, GroundTruthMethod, ObjectiveConfig, StreamConfig)
from src.apps.photon_flux.data import RAMP_OFFSET, RAMP_SLOPE, analytic_flux  # noqa: E402
from src.apps.photon_flux.evaluation import relative_squared_error  # noqa: E402
from src.apps.photon_flux.fitting import AdamState, fit_ground_truth  # noqa: E402
from src.apps.photon_flux.mesh import (  # noqa: E402
    QuadratureRule, field_integral, field_values, initial_voronoi_fit, locate,
    locate_in_initial_mesh, rasterize)
from src.apps.photon_flux.neighbors import NearestPointIndex  # noqa: E402
from src.apps.photon_flux.objectives import ObjectiveTerms, build_objective  # noqa: E402
from src.apps.photon_flux.photons import simulate_stream  # noqa: E402
from src.apps.photon_flux.presets import ARMS  # noqa: E402
from src.core.utils.randomness import RandomDomains  # noqa: E402


def _stream(image: str, resolution: int, count: float):
    return StreamConfig(image=image, resolution=resolution, final_count=int(count),
                        checkpoints=(100, int(count)))


def _slope(counts: np.ndarray, errors: np.ndarray) -> float:
    return float(np.polyfit(np.log(counts), np.log(errors), 1)[0])


def gate_kde_slope() -> dict:
    resolution, replicates = 128, 6
    truth = analytic_flux("test-bump", resolution)
    counts = np.array([2e2, 5e2, 1e3, 3e3, 1e4, 3e4, 1e5])
    streams = {count: [simulate_stream(truth, _stream("test-bump", resolution, count), RandomDomains(seed))
                       for seed in range(replicates)] for count in counts}

    def curve(config: BaselineConfig) -> np.ndarray:
        return np.array([np.mean([relative_squared_error(pixel_averages(build_estimate(
            config, stream.positions, stream.elapsed(len(stream.times)), np.random.default_rng(0)), resolution, 1),
            truth) for stream in streams[count]]) for count in counts])

    results = {}
    for name, field, grid in (("kde", "bandwidth_scale", np.geomspace(0.05, 1.0, 9)),
                              ("progressive", "progressive_initial_radius", np.geomspace(0.05, 1.0, 9))):
        # One constant for all counts, selected against the true image.
        totals = [np.log(curve(BaselineConfig(name=name, **{field: value}))).sum() for value in grid]
        best = float(grid[int(np.argmin(totals))])
        errors = curve(BaselineConfig(name=name, **{field: best}))
        slope = _slope(counts, errors)
        results[name] = {"constant": best, "errors": errors.tolist(), "slope": slope,
                         "pass": abs(slope + 2.0 / 3.0) <= 0.1}
    voronoi = curve(BaselineConfig(name="voronoi", cell_photons_scale=1.0, cell_photons_exponent=0.0))
    tail = _slope(counts[-3:], voronoi[-3:])
    results["voronoi"] = {"errors": voronoi.tolist(), "tail_slope": tail, "pass": tail > -0.15}
    results["pass"] = all(entry["pass"] for entry in results.values() if isinstance(entry, dict))
    return results


BASELINE_ARMS = ("kde", "kde-small", "knn", "abramson", "kde-adaptive", "progressive", "voronoi", "dtfe",
                 "voronoi-resampled")
# Classical estimators that hold the photons per cell fixed, for comparison.
FIXED_CELL_REFERENCES = {
    "voronoi, one photon per cell": BaselineConfig(name="voronoi", cell_photons_scale=1.0,
                                                   cell_photons_exponent=0.0),
    "dtfe, one photon per cell": BaselineConfig(name="dtfe", cell_photons_scale=1.0, cell_photons_exponent=0.0),
    "voronoi-resampled, retention 1/2": BaselineConfig(name="voronoi-resampled", cell_photons_scale=2.0,
                                                       cell_photons_exponent=0.0, resample_coverage=25.0),
}


def gate_baseline_consistency() -> dict:
    resolution, replicates = 256, 3
    truth = analytic_flux("test-bump", resolution)
    counts = np.array([2e2, 1e3, 1e4, 1e5])
    streams = {count: [simulate_stream(truth, _stream("test-bump", resolution, count), RandomDomains(seed))
                       for seed in range(replicates)] for count in counts}
    configs = {arm: ARMS[arm][0].baseline for arm in BASELINE_ARMS}
    results = {}
    for name, config in {**configs, **FIXED_CELL_REFERENCES}.items():
        start = time.perf_counter()
        errors = np.array([np.mean([relative_squared_error(pixel_averages(build_estimate(
            config, stream.positions, stream.elapsed(len(stream.times)), np.random.default_rng(seed)),
            resolution, 1), truth) for seed, stream in enumerate(streams[count])]) for count in counts])
        tail = _slope(counts[1:], errors[1:])
        entry = {"errors": errors.tolist(), "tail_slope": tail}
        if name in configs:
            entry["pass"] = tail <= -0.3
        results[name] = entry
        print(f"  {name}: errors {np.array2string(errors, precision=4)}, slope over [1e3, 1e5] {tail:.2f} "
              f"({time.perf_counter() - start:.0f} s)", flush=True)
    results["pass"] = all(entry["pass"] for entry in results.values() if "pass" in entry)
    return results


def gate_initial_fit_scaling() -> dict:
    rng = np.random.default_rng(0)
    sizes = [1_000, 10_000, 100_000, 1_000_000]
    ratios = []
    for size in sizes:
        photons = rng.random((size, 2))
        queries = rng.random((size, 2))
        start = time.perf_counter()
        mesh = initial_voronoi_fit(photons, exposure=1.0)
        index = NearestPointIndex(photons, approximate=True)
        locate_in_initial_mesh(mesh, index, queries)
        seconds = time.perf_counter() - start
        ratios.append(seconds / (size * math.log(size)))
        print(f"  N = {size:>8}: {seconds:.2f} s", flush=True)
    spread = max(ratios) / min(ratios)
    return {"sizes": sizes, "seconds_per_n_log_n": ratios, "spread": spread, "pass": spread <= 2.0}


def _fit_colors(mesh, photons: np.ndarray, weight: float, config: ObjectiveConfig,
                seed: int, steps: int = 4_000) -> np.ndarray:
    """Corner colors fitted with corners fixed, by minibatch Adam (common random numbers per seed)."""
    rng = np.random.default_rng(seed)
    objective = build_objective(config)
    rule = QuadratureRule.build(1)
    padded = torch.as_tensor(mesh.padded)
    positions = torch.as_tensor(mesh.positions)
    cells = locate(mesh, photons)
    batch, references = 4_000, 8_000
    log_colors_np = np.log(np.full(mesh.corner_count, len(photons) * weight))
    adam = AdamState.zeros(mesh.corner_count)
    for step in range(steps):
        picks = rng.integers(len(photons), size=batch)
        points = rng.random((references, 2))
        log_colors = torch.tensor(log_colors_np, requires_grad=True)
        terms = ObjectiveTerms(
            photon_field=field_values(positions, log_colors, padded, torch.as_tensor(cells[picks]),
                                      torch.as_tensor(photons[picks])),
            photon_weights=torch.full((batch,), weight * len(photons) / batch, dtype=torch.float64),
            photon_reference=torch.ones(batch, dtype=torch.float64),
            photon_mass=len(photons) * weight)
        if objective.needs_quadrature:
            terms.integral = field_integral(mesh, positions, log_colors, rule)
        else:
            terms.reference_field = field_values(positions, log_colors, padded,
                                                 torch.as_tensor(locate(mesh, points)), torch.as_tensor(points))
            terms.reference_density = torch.ones(references, dtype=torch.float64)
        objective.loss(terms).backward()
        _, color_step = adam.update(np.zeros((mesh.corner_count, 2)), log_colors.grad.numpy(), (0.9, 0.999))
        log_colors_np = log_colors_np - 0.05 * (1.0 + step / 100.0) ** -0.5 * color_step
    return np.exp(log_colors_np)


def gate_objective_agreement() -> dict:
    rng = np.random.default_rng(0)
    mesh = initial_voronoi_fit(rng.random((25, 2)), exposure=1.0)
    truth = analytic_flux("test-ramp", 256)
    ramp_colors = RAMP_OFFSET + RAMP_SLOPE * mesh.positions[:, 0]
    configs = {"mle": ObjectiveConfig(), "power-1": ObjectiveConfig(name="power", power_a=1.0),
               "power-1.5": ObjectiveConfig(name="power", power_a=1.5),
               "power-2": ObjectiveConfig(name="power", power_a=2.0)}
    for nu in (1.0, 4.0, 16.0, 64.0):
        configs[f"nce-{nu:g}"] = ObjectiveConfig(name="nce", nce_ratio=nu)
    stream = simulate_stream(truth, _stream("test-ramp", 256, 1e5), RandomDomains(0))
    weight = 1.0 / stream.elapsed(len(stream.times))
    medians = {}
    for name, config in configs.items():
        colors = _fit_colors(mesh, stream.positions, weight, config, seed=1)
        error = np.abs(colors / ramp_colors - 1.0)
        medians[name] = float(np.median(error))
        print(f"  {name:10s} median relative color error {medians[name]:.4f}, max {error.max():.4f}", flush=True)
    spreads = {}
    for count in (1e5, 1e6):
        photons = simulate_stream(truth, _stream("test-ramp", 256, count), RandomDomains(1))
        weight = 1.0 / photons.elapsed(len(photons.times))
        low = _fit_colors(mesh, photons.positions, weight, configs["nce-1"], seed=2, steps=6_000)
        high = _fit_colors(mesh, photons.positions, weight, configs["nce-64"], seed=2, steps=6_000)
        spreads[int(count)] = float(np.median(np.abs(low / high - 1.0)))
        print(f"  {int(count):>8} photons: median |nce-1 / nce-64 - 1| = {spreads[int(count)]:.4f}", flush=True)
    passed = max(medians.values()) < 0.05 and spreads[1_000_000] * 2.0 <= spreads[100_000]
    return {"median_relative_color_error": medians, "nce_nu_spread": spreads, "pass": passed}


def gate_ground_truth_exact() -> dict:
    results = {}
    for image in ("test-constant", "test-ramp"):
        truth = analytic_flux(image, 256)
        stream = simulate_stream(truth, StreamConfig(image=image, resolution=256, final_count=300,
                                                     checkpoints=(100, 300)), RandomDomains(0))
        method = GroundTruthMethod(fit=GroundTruthConfig(steps=3000, pixels_per_step=16384,
                                                         position_lr=0.01, color_lr=0.05))
        mesh = fit_ground_truth(method, stream, truth, RandomDomains(0))
        error = relative_squared_error(rasterize(mesh, 256, 1), truth)
        results[image] = error
        print(f"  {image}: relative squared error {error:.3e}", flush=True)
    results["pass"] = all(value < 1e-8 for value in results.values() if isinstance(value, float))
    return results


def _simulate_photons(mesh, exposure: float, rng: np.random.Generator) -> np.ndarray:
    """A Poisson process with intensity ``exposure * F`` by rejection from the uniform density."""
    positions, log_colors = torch.as_tensor(mesh.positions), torch.as_tensor(mesh.log_colors)
    with torch.no_grad():
        integral = float(field_integral(mesh, positions, log_colors, QuadratureRule.build(1)))
    used = np.unique(np.concatenate(mesh.cells))
    bound = float(np.exp(mesh.log_colors[used]).max())
    count = rng.poisson(exposure * integral)
    accepted = []
    while sum(len(a) for a in accepted) < count:
        points = rng.random((4 * count + 16, 2))
        with torch.no_grad():
            values = field_values(positions, log_colors, torch.as_tensor(mesh.padded),
                                  torch.as_tensor(locate(mesh, points)), torch.as_tensor(points)).numpy()
        accepted.append(points[rng.random(len(points)) * bound < values])
    return np.concatenate(accepted)[:count]


def gate_geweke() -> dict:
    from src.apps.photon_flux.config import SamplerConfig
    from src.apps.photon_flux.sampler import MeshPosterior, MeshSampler, Prior

    rng = np.random.default_rng(0)
    prior = Prior(mean_cells=6.0, color_mean=math.log(30.0), color_std=0.5)
    mesh = initial_voronoi_fit(rng.random((6, 2)), exposure=1.0)
    mesh.log_colors = prior.color_mean + prior.color_std * rng.standard_normal(mesh.corner_count)
    config = SamplerConfig(leapfrog_steps=5, initial_step_size=0.1)
    first_moments, second_moments, cells = [], [], []
    iterations, burn_in = 6000, 500
    for iteration in range(iterations):
        photons = _simulate_photons(mesh, 1.0, rng)
        posterior = MeshPosterior(photons, 1.0, "mle", 4.0, prior, rng)
        chain = MeshSampler(config, mesh, posterior, 1.0 / math.sqrt(6.0), rng)
        chain.hmc(adapt=False)
        for _ in range(2):
            chain.topology_step()
        mesh = chain.mesh
        if iteration >= burn_in:
            used = np.unique(np.concatenate(mesh.cells))
            deviation = mesh.log_colors[used] - prior.color_mean
            first_moments.append(deviation.mean())
            second_moments.append((deviation ** 2).mean())
            cells.append(mesh.cell_count)

    def z_score(values: list[float], expected: float) -> float:
        batches = np.array(values[:len(values) // 50 * 50]).reshape(50, -1).mean(axis=1)
        return float((batches.mean() - expected) / (batches.std(ddof=1) / np.sqrt(len(batches))))

    first = z_score(first_moments, 0.0)
    second = z_score(second_moments, prior.color_std ** 2)
    print(f"  mean log-color deviation z = {first:.2f}; mean squared deviation z = {second:.2f}; "
          f"cells {np.mean(cells):.2f}", flush=True)
    return {"first_moment_z": first, "second_moment_z": second, "mean_cells": float(np.mean(cells)),
            "pass": abs(first) < 4.0 and abs(second) < 4.0}


GATES = {
    "kde-slope": gate_kde_slope,
    "baseline-consistency": gate_baseline_consistency,
    "initial-fit-scaling": gate_initial_fit_scaling,
    "objective-agreement": gate_objective_agreement,
    "ground-truth-exact": gate_ground_truth_exact,
    "geweke": gate_geweke,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gate", action="append", choices=sorted(GATES))
    parser.add_argument("--json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = {}
    for name in args.gate or list(GATES):
        print(f"[{name}]", flush=True)
        start = time.perf_counter()
        report[name] = GATES[name]()
        report[name]["seconds"] = time.perf_counter() - start
        print(f"[{name}] {'PASS' if report[name]['pass'] else 'FAIL'} "
              f"({report[name]['seconds']:.0f} s)", flush=True)
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(report, handle, indent=2, default=float)
    return 0 if all(entry["pass"] for entry in report.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
