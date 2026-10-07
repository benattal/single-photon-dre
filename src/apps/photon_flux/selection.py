"""Parameter selection by prequential score on the tuning images.

For each arm and expected count, every candidate in the arm's grid runs on
the tuning images with a few replicate streams; the candidate with the
highest mean prequential score (the Poisson log-likelihood of each period
under the estimate fitted before it, summed over the stream) is selected.
The true image is not read. Arms without a grid keep their defaults.

Grids: mesh gradient arms sweep the position and color learning rates
(colors only for ``colors-only``; L-BFGS has none); baselines sweep their
smoothing constant. The sampler arms are not selected: their prequential
score would need a chain per period.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.apps.photon_flux.config import BaselineMethod, MeshGradientMethod, PhotonFluxExperimentConfig
from src.apps.photon_flux.experiment import run_jobs
from src.apps.photon_flux.presets import ARMS, TUNING_IMAGES, arm_config


POSITION_RATES = (0.003, 0.01, 0.03, 0.1)
COLOR_RATES = (0.01, 0.03, 0.1, 0.3)
BASELINE_GRIDS = {
    "kde": ("bandwidth_scale", (0.08, 0.12, 0.18, 0.27, 0.4, 0.6, 0.9, 1.35, 2.0)),
    "abramson": ("bandwidth_scale", (0.08, 0.12, 0.18, 0.27, 0.4, 0.6, 0.9, 1.35, 2.0)),
    "progressive": ("progressive_initial_radius", (0.08, 0.12, 0.18, 0.27, 0.4, 0.6, 0.9, 1.35, 2.0)),
    "knn": ("neighbors_scale", (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4)),
    "voronoi-resampled": ("retention", (0.1, 0.2, 0.35, 0.5, 0.7)),
}


Candidate = tuple[dict[str, Any], Callable[[Any], Any]]


def candidates(arm: str) -> list[Candidate]:
    """The arm's grid: (description, method transform) pairs."""
    method, _ = ARMS[arm]
    if isinstance(method, MeshGradientMethod):
        if method.optimizer.steps == "lbfgs":
            return []
        positions = POSITION_RATES if method.optimizer.free_corners else (method.optimizer.position_lr,)
        grid = []
        for position_lr in positions:
            for color_lr in COLOR_RATES:
                def transform(m, p=position_lr, c=color_lr):
                    return replace(m, optimizer=replace(m.optimizer, position_lr=p, color_lr=c))
                grid.append(({"position_lr": position_lr, "color_lr": color_lr}, transform))
        return grid
    if isinstance(method, BaselineMethod) and method.baseline.name in BASELINE_GRIDS:
        field, values = BASELINE_GRIDS[method.baseline.name]
        return [({field: value}, lambda m, f=field, v=value: replace(m, baseline=replace(m.baseline, **{f: v})))
                for value in values]
    return []


def run_selection(arms: list[str], counts: list[int], replicates: int, workers: int) -> list[dict]:
    """Every candidate of every arm and count on the tuning images, in one pool.

    Returns one entry per arm and count with each candidate's mean prequential
    score (and, for the record, its full-resolution error on the tuning
    images, which the choice does not use) and the selected candidate.
    """
    keys, jobs = [], []
    for arm in arms:
        for count in counts:
            for index, (description, transform) in enumerate(candidates(arm)):
                for image in TUNING_IMAGES:
                    base = arm_config(arm, image, count, workers=1)
                    config: PhotonFluxExperimentConfig = replace(
                        base, method=transform(base.method),
                        evaluation=replace(base.evaluation, prequential=True, saved_reconstructions=0))
                    for replicate in range(replicates):
                        keys.append((arm, count, index))
                        jobs.append((config, replicate))
    records = run_jobs(jobs, workers)
    results = []
    for arm in arms:
        for count in counts:
            rows = []
            for index, (description, _) in enumerate(candidates(arm)):
                chosen = [r for k, r in zip(keys, records) if k == (arm, count, index)]
                scores = np.array([r["prequential"] for r in chosen])
                rows.append({"candidate": description, "mean_prequential": float(scores.mean()),
                             "prequential_standard_error": float(scores.std(ddof=1) / np.sqrt(len(scores))),
                             "tuning_error_512": float(np.mean([r["errors"]["512"] for r in chosen])),
                             "seconds": float(np.mean([r["seconds"] for r in chosen]))})
            if rows:
                best = max(rows, key=lambda row: row["mean_prequential"])
                results.append({"arm": arm, "count": count, "replicates": replicates,
                                "images": list(TUNING_IMAGES), "candidates": rows,
                                "selected": best["candidate"]})
    return results


def write_selection(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n")
