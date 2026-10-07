"""The experiment lifecycle: replicate streams, one workflow, scores, artifacts.

``run_experiment`` simulates each replicate stream from its seed, runs the
method's workflow (resolved from the method's type through ``WORKFLOWS``),
scores the reconstruction against the true image, and writes the run
directory:

- ``config.json``, ``provenance.json``: what executed;
- ``metrics.json``: per-replicate error pyramids, prequential scores and
  run statistics, with means and standard errors;
- ``maps.npz``: replicate mean and standard deviation of the reconstruction,
  the true image, and the first ``saved_reconstructions`` reconstructions
  (float32);
- ``views.png``: the registered views.

Replicates run in a pool of single-threaded worker processes; each draws
only from its own seed's named domains, so results do not depend on the
number of workers.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

from src.apps.photon_flux.baselines import baseline_flux, baseline_prequential
from src.apps.photon_flux.config import (
    BaselineMethod, GroundTruthMethod, InitialFitMethod, MeshGradientMethod,
    MeshSamplerMethod, PhotonFluxExperimentConfig)
from src.apps.photon_flux.data import load_true_flux
from src.apps.photon_flux.evaluation import ReplicateMaps, ViewPanels, error_pyramid, summarize
from src.apps.photon_flux.fitting import fit_ground_truth, fit_mesh
from src.apps.photon_flux.mesh import CornerMesh, initial_voronoi_fit, rasterize
from src.apps.photon_flux.neighbors import set_threads
from src.apps.photon_flux.photons import PhotonStream, load_or_simulate
from src.apps.photon_flux.sampler import sample_mesh
from src.core.training.run_context import RunContext
from src.core.utils.randomness import RandomDomains


@dataclass
class WorkflowResult:
    """A workflow's reconstruction of one stream and its by-products."""

    estimate: np.ndarray
    statistics: dict[str, float] = field(default_factory=dict)
    mesh: CornerMesh | None = None


def mesh_segments(mesh: CornerMesh) -> list[np.ndarray]:
    """Edges of a mesh as ``(2, 2)`` segments for plotting."""
    return [mesh.positions[[a, b]] for (a, b) in mesh.edge_owner if a < b or (b, a) not in mesh.edge_owner]


def _mesh_statistics(mesh: CornerMesh) -> dict[str, float]:
    return {"cells": float(mesh.cell_count), "corners": float(mesh.corner_count),
            "smallest_cell_area": float(mesh.areas().min())}


def run_initial_fit(config: PhotonFluxExperimentConfig, stream: PhotonStream,
                    truth: np.ndarray, domains: RandomDomains) -> WorkflowResult:
    mesh = initial_voronoi_fit(stream.period_positions(0), float(stream.durations[0]))
    estimate = rasterize(mesh, config.stream.resolution, config.evaluation.supersample)
    return WorkflowResult(estimate, _mesh_statistics(mesh), mesh)


def run_mesh_gradient(config: PhotonFluxExperimentConfig, stream: PhotonStream,
                      truth: np.ndarray, domains: RandomDomains) -> WorkflowResult:
    outcome = fit_mesh(config.method, stream, domains)
    estimate = rasterize(outcome.mesh, config.stream.resolution, config.evaluation.supersample)
    statistics = _mesh_statistics(outcome.mesh)
    statistics["prequential"] = outcome.prequential
    statistics["smallest_cell_area_during_fit"] = float(min(outcome.readings["smallest_area"], default=np.nan))
    return WorkflowResult(estimate, statistics, outcome.mesh)


def run_ground_truth(config: PhotonFluxExperimentConfig, stream: PhotonStream,
                     truth: np.ndarray, domains: RandomDomains) -> WorkflowResult:
    mesh = fit_ground_truth(config.method, stream, truth, domains)
    estimate = rasterize(mesh, config.stream.resolution, config.evaluation.supersample)
    return WorkflowResult(estimate, _mesh_statistics(mesh), mesh)


def run_sampler(config: PhotonFluxExperimentConfig, stream: PhotonStream,
                truth: np.ndarray, domains: RandomDomains) -> WorkflowResult:
    estimate, statistics, mesh = sample_mesh(config.method, stream, config.stream.resolution,
                                             config.evaluation.supersample, domains)
    statistics.update(_mesh_statistics(mesh))
    return WorkflowResult(estimate, statistics, mesh)


def run_baseline(config: PhotonFluxExperimentConfig, stream: PhotonStream,
                 truth: np.ndarray, domains: RandomDomains) -> WorkflowResult:
    baseline = config.method.baseline
    estimate = baseline_flux(baseline, stream, config.stream.resolution,
                             config.evaluation.supersample, domains.stream("baseline"))
    statistics = {}
    if config.evaluation.prequential:
        statistics["prequential"] = baseline_prequential(baseline, stream, domains.stream("baseline-prequential"))
    return WorkflowResult(estimate, statistics)


WORKFLOWS: dict[type, Callable[..., WorkflowResult]] = {
    InitialFitMethod: run_initial_fit,
    MeshGradientMethod: run_mesh_gradient,
    MeshSamplerMethod: run_sampler,
    GroundTruthMethod: run_ground_truth,
    BaselineMethod: run_baseline,
}


_TRUTH_CACHE: dict[tuple[str, int, str], np.ndarray] = {}


def true_flux(config: PhotonFluxExperimentConfig) -> np.ndarray:
    """The experiment's true image, cached per process."""
    key = (config.stream.image, config.stream.resolution, config.data_root)
    if key not in _TRUTH_CACHE:
        _TRUTH_CACHE[key] = load_true_flux(*key)
    return _TRUTH_CACHE[key]


def _initialize_worker() -> None:
    torch.set_num_threads(1)
    set_threads(1)


def run_replicate(config: PhotonFluxExperimentConfig, replicate: int) -> tuple[dict, np.ndarray, list]:
    """Simulate, reconstruct and score one replicate stream."""
    truth = true_flux(config)
    domains = RandomDomains(replicate)
    stream = load_or_simulate(truth, config.stream, replicate, config.stream_cache)
    start = time.perf_counter()
    workflow = WORKFLOWS[type(config.method)]
    result = workflow(config, stream, truth, domains)
    seconds = time.perf_counter() - start
    record = {
        "replicate": replicate,
        "photons": int(len(stream.positions)),
        "initial_photons": int((stream.periods == 0).sum()),
        "periods": int(stream.period_count),
        "seconds": seconds,
        "errors": {str(side): value for side, value in
                   error_pyramid(result.estimate, truth, config.evaluation.pyramid_min).items()},
        **result.statistics,
    }
    segments = mesh_segments(result.mesh) if result.mesh is not None else []
    return record, result.estimate.astype(np.float32), segments


def score_replicate(job: tuple[PhotonFluxExperimentConfig, int]) -> dict:
    """The record of one replicate, without its reconstruction."""
    config, replicate = job
    record, _, _ = run_replicate(config, replicate)
    return record


def run_jobs(jobs: list[tuple[PhotonFluxExperimentConfig, int]], workers: int) -> list[dict]:
    """Records of many (configuration, replicate) jobs in one worker pool, in job order."""
    context = multiprocessing.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=context, initializer=_initialize_worker) as pool:
        return list(pool.map(score_replicate, jobs, chunksize=1))


def run_replicates(config: PhotonFluxExperimentConfig) -> list[tuple[dict, np.ndarray, list]]:
    """Every replicate of the experiment, in seed order."""
    seeds = list(range(config.first_replicate, config.first_replicate + config.replicates))
    if config.workers == 1:
        _initialize_worker()
        return [run_replicate(config, seed) for seed in seeds]
    context = multiprocessing.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(config.workers, len(seeds)), mp_context=context,
            initializer=_initialize_worker) as pool:
        return list(pool.map(run_replicate, [config] * len(seeds), seeds))


def run_experiment(config: PhotonFluxExperimentConfig) -> RunContext:
    """Run every replicate and write the run directory."""
    run = RunContext.create(config.experiment_name, config.output_root)
    run.save_provenance(config)
    truth = true_flux(config)
    results = run_replicates(config)
    maps = ReplicateMaps(truth)
    records = []
    for record, estimate, _ in results:
        maps.add(estimate)
        records.append(record)
    sides = list(records[0]["errors"])
    summary = {f"error_{side}": summarize([r["errors"][side] for r in records]) for side in sides}
    for key in ("prequential", "seconds", "cells", "photons"):
        if key in records[0]:
            summary[key] = summarize([r[key] for r in records])
    summary.update(maps.decomposition())
    run.write_json("metrics.json", {"summary": summary, "replicates": records})
    saved = {f"reconstruction_{r['replicate']}": estimate
             for (r, estimate, _) in results[:config.evaluation.saved_reconstructions]}
    np.savez_compressed(run.output_dir / "maps.npz", truth=truth.astype(np.float32),
                        mean=maps.mean.astype(np.float32),
                        standard_deviation=maps.standard_deviation.astype(np.float32), **saved)
    first_record, first_estimate, first_segments = results[0]
    ViewPanels(truth, first_estimate, maps.mean, config.experiment_name,
               first_segments).save(run.output_dir / "views.png")
    headline = summary[f"error_{sides[0]}"]
    print(f"[{config.experiment_name}] relative squared error {headline['mean']:.4f} "
          f"+/- {headline['standard_error']:.4f} over {len(records)} replicates -> {run.output_dir}",
          flush=True)
    return run
