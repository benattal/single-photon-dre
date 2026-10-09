"""Parameter selection by prequential score on the tuning images.

For each arm, every candidate in the arm's grid runs on the tuning images
with a few replicate streams; the candidate with the highest mean
prequential score (the Poisson log-likelihood of each batch under the
estimate fitted before it, summed over the stream) is selected. The true
image is not read for the choice. Arms without a grid keep their defaults.

Grids: the feature grid sweeps its rates and finest level, the Gaussian
mixture its rates and initial width, the feature mesh its rates; Adam mesh
arms sweep the position and color learning rates (colors only when corners
are fixed); momentum arms sweep their own rates; L-BFGS sweeps
its iterations per batch; the exact program sweeps its position rate; the
baselines sweep their smoothing constant. The sampler arms are not selected:
their prequential score would need a chain per batch.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.apps.photon_flux.config import (
    BaselineMethod, FeatureMeshMethod, GridFieldMethod, MeshGradientMethod, MixtureFieldMethod,
    PhotonFluxExperimentConfig)
from src.apps.photon_flux.experiment import run_jobs
from src.apps.photon_flux.presets import ARMS, TUNING_IMAGES, arm_config


POSITION_RATES = (0.003, 0.01, 0.03, 0.1)
COLOR_RATES = (0.01, 0.03, 0.1, 0.3)
MOMENTUM_RATES = (0.003, 0.01, 0.03, 0.1)
LBFGS_ITERATIONS = (1, 2, 5)
BASELINE_GRIDS = {
    "kde": ("bandwidth_scale", (0.08, 0.12, 0.18, 0.27, 0.4, 0.6, 0.9, 1.35, 2.0)),
    "abramson": ("bandwidth_scale", (0.08, 0.12, 0.18, 0.27, 0.4, 0.6, 0.9, 1.35, 2.0)),
    "progressive": ("progressive_initial_radius", (0.08, 0.12, 0.18, 0.27, 0.4, 0.6, 0.9, 1.35, 2.0)),
    "knn": ("neighbors_scale", (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4)),
    "kde-adaptive": ("neighbors_scale", (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)),
    "ppm": ("ppm_initial_radius", (0.01, 0.02, 0.04, 0.08, 0.16)),
    "rdp": ("rdp_penalty", (0.25, 0.5, 1.0, 2.0, 4.0)),
    "voronoi": ("cell_photons_scale", (0.1, 0.2, 0.4, 0.8, 1.6)),
    "dtfe": ("cell_photons_scale", (0.03, 0.06, 0.12, 0.25, 0.5)),
    "voronoi-resampled": ("cell_photons_scale", (0.015, 0.03, 0.06, 0.12, 0.25)),
}


def _rates(position_lr: float, color_lr: float):
    def transform(method):
        return replace(method, optimizer=replace(method.optimizer, position_lr=position_lr, color_lr=color_lr))
    return transform


Candidate = tuple[dict[str, Any], Callable[[Any], Any]]


FIELD_RATE_FACTORS = (0.5, 1.0, 2.0)
GRID_FINEST = ((128, 7), (256, 8))
MIXTURE_WIDTHS = (2.0, 4.0)


def _grid_candidate(factor: float, finest: int, levels: int) -> Callable[[Any], Any]:
    def transform(method):
        grid = method.grid
        return replace(method, grid=replace(grid, grid_lr=grid.grid_lr * factor, decoder_lr=grid.decoder_lr * factor,
                                            finest_resolution=finest, levels=levels))
    return transform


def _mixture_candidate(factor: float, width: float) -> Callable[[Any], Any]:
    def transform(method):
        mixture, grid = method.mixture, method.mixture.grid
        return replace(method, mixture=replace(
            mixture, initial_scale=width, center_lr=mixture.center_lr * factor, shape_lr=mixture.shape_lr * factor,
            magnitude_lr=mixture.magnitude_lr * factor,
            grid=replace(grid, grid_lr=grid.grid_lr * factor, decoder_lr=grid.decoder_lr * factor)))
    return transform


def _feature_candidate(factor: float) -> Callable[[Any], Any]:
    def transform(method):
        features = method.features
        return replace(method, optimizer=replace(method.optimizer, position_lr=method.optimizer.position_lr * factor),
                       features=replace(features, feature_lr=features.feature_lr * factor,
                                        decoder_lr=features.decoder_lr * factor))
    return transform


def candidates(arm: str) -> list[Candidate]:
    """The arm's grid: (description, method transform) pairs."""
    method, _ = ARMS[arm]
    if isinstance(method, GridFieldMethod):
        return [({"rates": factor, "finest_resolution": finest}, _grid_candidate(factor, finest, levels))
                for factor in FIELD_RATE_FACTORS for finest, levels in GRID_FINEST]
    if isinstance(method, MixtureFieldMethod):
        return [({"rates": factor, "initial_scale": width}, _mixture_candidate(factor, width))
                for factor in FIELD_RATE_FACTORS for width in MIXTURE_WIDTHS]
    if isinstance(method, FeatureMeshMethod):
        return [({"rates": factor}, _feature_candidate(factor)) for factor in FIELD_RATE_FACTORS]
    if isinstance(method, MeshGradientMethod):
        optimizer = method.optimizer
        if optimizer.steps == "lbfgs":
            return [({"lbfgs_iterations": n},
                     lambda m, n=n: replace(m, optimizer=replace(m.optimizer, lbfgs_iterations=n)))
                    for n in LBFGS_ITERATIONS]
        if optimizer.steps == "exact":
            if not optimizer.free_corners:
                return []
            return [({"position_lr": p}, _rates(p, optimizer.color_lr)) for p in POSITION_RATES]
        if optimizer.update_rule == "momentum":
            return [({"position_lr": p, "color_lr": c}, _rates(p, c))
                    for p in MOMENTUM_RATES for c in MOMENTUM_RATES]
        positions = POSITION_RATES if optimizer.free_corners else (optimizer.position_lr,)
        return [({"position_lr": p, "color_lr": c}, _rates(p, c)) for p in positions for c in COLOR_RATES]
    if isinstance(method, BaselineMethod) and method.baseline.name in BASELINE_GRIDS:
        field, values = BASELINE_GRIDS[method.baseline.name]
        return [({field: value}, lambda m, f=field, v=value: replace(m, baseline=replace(m.baseline, **{f: v})))
                for value in values]
    return []


def run_selection(arms: list[str], replicates: int, workers: int) -> list[dict]:
    """Every candidate of every arm on the tuning images, in one pool.

    Returns one entry per arm with each candidate's mean prequential score
    (and, for the record, its full-resolution error at the final checkpoint
    on the tuning images, which the choice does not use) and the selection.
    """
    keys, jobs = [], []
    for arm in arms:
        for index, (description, transform) in enumerate(candidates(arm)):
            for image in TUNING_IMAGES:
                base = arm_config(arm, image, workers=1)
                config: PhotonFluxExperimentConfig = replace(
                    base, method=transform(base.method),
                    evaluation=replace(base.evaluation, prequential=True, saved_reconstructions=0))
                for replicate in range(replicates):
                    keys.append((arm, index))
                    jobs.append((config, replicate))
    records = run_jobs(jobs, workers)
    results = []
    for arm in arms:
        rows = []
        for index, (description, _) in enumerate(candidates(arm)):
            chosen = [r for k, r in zip(keys, records) if k == (arm, index)]
            scores = np.array([r["prequential"] for r in chosen])
            final = max(chosen[0]["errors"], key=int)
            rows.append({"candidate": description, "mean_prequential": float(scores.mean()),
                         "prequential_standard_error": float(scores.std(ddof=1) / np.sqrt(len(scores))),
                         "tuning_error_final_512": float(np.mean([r["errors"][final]["512"] for r in chosen])),
                         "seconds": float(np.mean([r["seconds"] for r in chosen]))})
        finite = [row for row in rows if np.isfinite(row["mean_prequential"])]
        if finite:
            best = max(finite, key=lambda row: row["mean_prequential"])
            results.append({"arm": arm, "replicates": replicates, "images": list(TUNING_IMAGES),
                            "candidates": rows, "selected": best["candidate"]})
    return results


def write_selection(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
