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
    """A workflow's reconstructions of one stream, by checkpoint, and by-products."""

    estimates: dict[int, np.ndarray]
    statistics: dict[str, float] = field(default_factory=dict)
    mesh: CornerMesh | None = None


def mesh_segments(mesh: CornerMesh) -> list[np.ndarray]:
    """Edges of a mesh as ``(2, 2)`` segments for plotting."""
    return [mesh.positions[[a, b]] for (a, b) in mesh.edge_owner if a < b or (b, a) not in mesh.edge_owner]


def _mesh_statistics(mesh: CornerMesh) -> dict[str, float]:
    return {"cells": float(mesh.cell_count), "corners": float(len(np.unique(np.concatenate(mesh.cells)))),
            "smallest_cell_area": float(mesh.areas().min())}


def run_initial_fit(config: PhotonFluxExperimentConfig, stream: PhotonStream,
                    truth: np.ndarray, domains: RandomDomains) -> WorkflowResult:
    """The initial Voronoi fit, which later photons do not change, at every checkpoint."""
    mesh = initial_voronoi_fit(stream.initial_photons, stream.elapsed(stream.initial_count))
    estimate = rasterize(mesh, config.stream.resolution, config.evaluation.supersample)
    return WorkflowResult({count: estimate for count in config.stream.checkpoints}, _mesh_statistics(mesh), mesh)


def run_mesh_gradient(config: PhotonFluxExperimentConfig, stream: PhotonStream,
                      truth: np.ndarray, domains: RandomDomains) -> WorkflowResult:
    outcome = fit_mesh(config.method, stream, config.stream.checkpoints, domains,
                       score=config.evaluation.prequential)
    estimates = {count: rasterize(mesh, config.stream.resolution, config.evaluation.supersample)
                 for count, mesh in outcome.snapshots.items()}
    statistics = _mesh_statistics(outcome.mesh)
    if config.evaluation.prequential:
        statistics["prequential"] = outcome.prequential
    statistics["smallest_cell_area_during_fit"] = float(min(outcome.readings["smallest_area"], default=np.nan))
    statistics["skipped_steps"] = outcome.readings["skipped_steps"][0]
    return WorkflowResult(estimates, statistics, outcome.mesh)


def run_ground_truth(config: PhotonFluxExperimentConfig, stream: PhotonStream,
                     truth: np.ndarray, domains: RandomDomains) -> WorkflowResult:
    """The initial mesh fitted to the true image; the same at every checkpoint."""
    mesh = fit_ground_truth(config.method, stream, truth, domains)
    estimate = rasterize(mesh, config.stream.resolution, config.evaluation.supersample)
    return WorkflowResult({count: estimate for count in config.stream.checkpoints}, _mesh_statistics(mesh), mesh)


def run_sampler(config: PhotonFluxExperimentConfig, stream: PhotonStream,
                truth: np.ndarray, domains: RandomDomains) -> WorkflowResult:
    """The chain on the whole stream; it scores the final checkpoint only."""
    estimate, statistics, mesh = sample_mesh(config.method, stream, config.stream.resolution,
                                             config.evaluation.supersample, domains)
    statistics.update(_mesh_statistics(mesh))
    return WorkflowResult({config.stream.final_count: estimate}, statistics, mesh)


def run_baseline(config: PhotonFluxExperimentConfig, stream: PhotonStream,
                 truth: np.ndarray, domains: RandomDomains) -> WorkflowResult:
    """The baseline from the photons received by each checkpoint."""
    baseline = config.method.baseline
    rng = domains.stream("baseline")
    estimates = {count: baseline_flux(baseline, stream.positions[:count], stream.elapsed(count),
                                      config.stream.resolution, config.evaluation.supersample, rng)
                 for count in config.stream.checkpoints}
    statistics = {}
    if config.evaluation.prequential:
        statistics["prequential"] = baseline_prequential(
            baseline, stream, config.stream.checkpoints, domains.stream("baseline-prequential"))
    return WorkflowResult(estimates, statistics)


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


def run_replicate(config: PhotonFluxExperimentConfig, replicate: int) -> tuple[dict, dict[int, np.ndarray], list]:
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
        "flux_estimate": stream.flux_estimate(len(stream.times)),
        "seconds": seconds,
        "errors": {str(count): {str(side): value for side, value in
                                error_pyramid(estimate, truth, config.evaluation.pyramid_min).items()}
                   for count, estimate in sorted(result.estimates.items())},
        **result.statistics,
    }
    segments = mesh_segments(result.mesh) if result.mesh is not None else []
    estimates = {count: estimate.astype(np.float32) for count, estimate in result.estimates.items()}
    return record, estimates, segments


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
    """Run every replicate and write the run directory.

    Errors are summarized at every checkpoint; maps, saved reconstructions and
    views are of the last checkpoint the workflow scores.
    """
    run = RunContext.create(config.experiment_name, config.output_root)
    run.save_provenance(config)
    truth = true_flux(config)
    results = run_replicates(config)
    records = [record for record, _, _ in results]
    final = max(results[0][1])
    maps = ReplicateMaps(truth)
    for _, estimates, _ in results:
        maps.add(estimates[final])
    summary: dict = {}
    for count in records[0]["errors"]:
        for side in records[0]["errors"][count]:
            summary[f"error_{count}_{side}"] = summarize([r["errors"][count][side] for r in records])
    for key in ("prequential", "seconds", "cells", "skipped_steps"):
        if key in records[0]:
            summary[key] = summarize([r[key] for r in records])
    summary.update(maps.decomposition())
    summary["maps_checkpoint"] = final
    run.write_json("metrics.json", {"summary": summary, "replicates": records})
    saved = {f"reconstruction_{record['replicate']}": estimates[final]
             for (record, estimates, _) in results[:config.evaluation.saved_reconstructions]}
    np.savez_compressed(run.output_dir / "maps.npz", truth=truth.astype(np.float32),
                        mean=maps.mean.astype(np.float32),
                        standard_deviation=maps.standard_deviation.astype(np.float32), **saved)
    _, first_estimates, first_segments = results[0]
    ViewPanels(truth, first_estimates[final], maps.mean, f"{config.experiment_name}, {final} photons",
               first_segments).save(run.output_dir / "views.png")
    headline = summary[f"error_{final}_{config.stream.resolution}"]
    print(f"[{config.experiment_name}] relative squared error at {final} photons {headline['mean']:.4f} "
          f"+/- {headline['standard_error']:.4f} over {len(records)} replicates -> {run.output_dir}",
          flush=True)
    return run
