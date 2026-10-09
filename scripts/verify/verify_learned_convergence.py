"""Convergence control for the learned representations (feature mesh, feature grid).

Usage:

    python scripts/verify/verify_learned_convergence.py --output outputs/gates/learned-convergence \
        [--image test-bump --image kodim05] [--final-count 20000] [--seeds 1]

For each image, fits the capacity reference of each representation, the
representation fitted by least squares to the true image (pixel averages at
random pixel centers; the feature mesh from the stream's first 100 photons,
corners free), and then runs each listed configuration on one stream per
seed, scored at checkpoints from 100 photons to ``--final-count``, beside
baselines on the same streams. A consistent fit's error falls toward its
capacity reference as photons arrive; a rise, or a plateau above the
reference, localizes a problem. Real images are the test (user direction:
a synthetic image alone is not sufficient); the bump image is a sanity
check.
Writes ``<image>.json`` and ``<image>.png`` (error and mean flux against
photon count) under ``--output``. Needs a GPU and tiny-cuda-nn; runs one fit
at a time.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.apps.photon_flux.baselines import baseline_flux  # noqa: E402
from src.apps.photon_flux.config import FeatureMeshMethod, GridFieldMethod, MixtureFieldMethod, StreamConfig  # noqa: E402
from src.apps.photon_flux.evaluation import relative_squared_error  # noqa: E402
from src.apps.photon_flux.experiment import true_flux  # noqa: E402
from src.apps.photon_flux.features import FeatureField, fit_feature_mesh, rasterize_features  # noqa: E402
from src.apps.photon_flux.fitting import AdamState  # noqa: E402
from src.apps.photon_flux.field_fitting import rasterize_field  # noqa: E402
from src.apps.photon_flux.grid_field import GridField, fit_grid_field  # noqa: E402
from src.apps.photon_flux.mixture_field import fit_mixture_field  # noqa: E402
from src.apps.photon_flux.mesh import initial_voronoi_fit, limit_displacement, locate  # noqa: E402
from src.apps.photon_flux.photons import simulate_stream  # noqa: E402
from src.apps.photon_flux.presets import ARMS, arm_config  # noqa: E402
from src.core.training.schedules import LearningRateSchedule  # noqa: E402
from src.core.utils.randomness import RandomDomains  # noqa: E402

RESOLUTION = {"test-bump": 256}
# Label -> (arm, batch photons, decay exponent).
CONFIGURATIONS = {
    "grid DRE a=1, finest 128, kappa 1/2": ("grid-dre-a1-f128", 1, 0.5),
    "grid DRE a=1, kappa 1/2": ("grid-dre-a1", 1, 0.5),
    "grid DRE a=1, kappa 1": ("grid-dre-a1", 1, 1.0),
    "grid NCE nu=4, kappa 1/2": ("grid-nce-nu4", 1, 0.5),
    "feature mesh DRE a=1, kappa 1/2": ("feature-dre-a1", 10, 0.5),
    "feature mesh DRE a=1, kappa 1": ("feature-dre-a1", 10, 1.0),
    "feature mesh NCE nu=4, kappa 1/2": ("feature-nce-nu4", 10, 0.5),
    "Gaussian mixture DRE a=1, kappa 1/2": ("mixture-dre-a1", 1, 0.5),
    "Gaussian mixture NCE nu=16, kappa 1/2": ("mixture-nce-nu16", 1, 0.5),
}
# Baselines on the same streams, for comparison: label -> arm.
BASELINE_CONFIGURATIONS = {
    "KDE, cross-validated bandwidth": "kde-lscv",
    "fixed KDE (preset)": "kde",
    "adaptive KDE, k-NN widths": "kde-adaptive",
    "progressive KDE": "progressive",
    "per-pixel progressive photon map": "ppm",
    "resample-smoothed Voronoi": "voronoi-resampled",
}
# Capacity fits: Adam steps and random pixel centers per step. The feature
# mesh's mean value coordinates are computed on the host, so it uses fewer.
GRID_CAPACITY = (3000, 1 << 16)
MESH_CAPACITY = (1500, 1 << 14)


def checkpoints(final: int) -> tuple[int, ...]:
    marks = [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]
    return tuple(mark for mark in marks if mark < final) + (final,)


def _pixel_batch(rng: np.random.Generator, resolution: int, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pixels = rng.integers(resolution * resolution, size=count)
    rows, columns = np.divmod(pixels, resolution)
    return np.stack([(columns + 0.5) / resolution, (rows + 0.5) / resolution], axis=1), rows, columns


def grid_capacity(method: GridFieldMethod, truth: np.ndarray, seed: int) -> float:
    """The feature grid fitted to the true image by least squares; returns its error."""
    resolution = truth.shape[0]
    field = GridField(method.grid, seed)
    with torch.no_grad():
        field.log_scale.fill_(math.log(float(truth.mean())))
    optimizer = torch.optim.Adam(field.parameters(), lr=method.grid.grid_lr, betas=(0.9, 0.999), eps=1e-15)
    schedule = LearningRateSchedule(warmup_iters=0, peak_factor=1.0, min_factor=0.02)
    rng = np.random.default_rng(seed)
    scale = float((truth ** 2).mean())
    steps, pixels = GRID_CAPACITY
    for step in range(steps):
        points, rows, columns = _pixel_batch(rng, resolution, pixels)
        for group in optimizer.param_groups:
            group["lr"] = method.grid.grid_lr * schedule.factor(step, steps)
        optimizer.zero_grad(set_to_none=True)
        loss = ((field.values(points) - torch.as_tensor(truth[rows, columns])) ** 2).mean() / scale
        loss.backward()
        optimizer.step()
    return relative_squared_error(rasterize_field(field, field.state(), resolution, 1), truth)


def feature_capacity(method: FeatureMeshMethod, stream, truth: np.ndarray, seed: int) -> float:
    """The feature mesh (from the stream's first photons) fitted to the true image; returns its error."""
    resolution = truth.shape[0]
    mesh = initial_voronoi_fit(stream.initial_photons, stream.elapsed(stream.initial_count))
    field = FeatureField(method.features, mesh.corner_count, stream.flux_estimate(stream.initial_count), seed)
    rng = np.random.default_rng(seed)
    field.fit_initial(mesh, rng)
    rates = [method.features.feature_lr, method.features.decoder_lr]
    optimizer = torch.optim.Adam([{"params": [field.features], "lr": rates[0]},
                                  {"params": list(field.decoder.parameters()), "lr": rates[1]}])
    adam = AdamState.zeros(mesh.corner_count)
    spacing = 1.0 / math.sqrt(stream.initial_count)
    schedule = LearningRateSchedule(warmup_iters=0, peak_factor=1.0, min_factor=0.02)
    scale = float((truth ** 2).mean())
    padded = torch.as_tensor(mesh.padded)
    steps, pixels = MESH_CAPACITY
    for step in range(steps):
        points, rows, columns = _pixel_batch(rng, resolution, pixels)
        cells = locate(mesh, points)
        positions = torch.tensor(mesh.positions, requires_grad=True)
        factor = schedule.factor(step, steps)
        for group, rate in zip(optimizer.param_groups, rates):
            group["lr"] = rate * factor
        optimizer.zero_grad(set_to_none=True)
        values = field.values(positions, padded, torch.as_tensor(cells), torch.as_tensor(points))
        loss = ((values - torch.as_tensor(truth[rows, columns])) ** 2).mean() / scale
        loss.backward()
        optimizer.step()
        position_step, _ = adam.update(positions.grad.numpy() * mesh.free_mask * spacing, np.zeros(mesh.corner_count))
        displacement = -factor * 0.02 * spacing * position_step
        mesh.positions = mesh.positions + limit_displacement(mesh, displacement, method.mesh.step_fraction)
    return relative_squared_error(rasterize_features(field, field.state(mesh), resolution, 1), truth)


def run_configuration(arm: str, batch: int, exponent: float, image: str, stream, truth: np.ndarray,
                      marks: tuple[int, ...], seed: int) -> dict:
    method = ARMS[arm][0]
    resolution = truth.shape[0]
    if isinstance(method, (GridFieldMethod, MixtureFieldMethod)):
        fit = fit_grid_field if isinstance(method, GridFieldMethod) else fit_mixture_field
        method = replace(method, training=replace(method.training, batch_photons=batch, lr_decay_exponent=exponent))
        outcome, field = fit(method, stream, marks, RandomDomains(seed))
        images = {count: rasterize_field(field, state, resolution, 1) for count, state in outcome.snapshots.items()}
    else:
        method = replace(method, optimizer=replace(method.optimizer, batch_photons=batch, lr_decay_exponent=exponent))
        outcome, field, _ = fit_feature_mesh(method, stream, marks, RandomDomains(seed), score=False)
        images = {count: rasterize_features(field, state, resolution, 1) for count, state in outcome.snapshots.items()}
    counts = sorted(images)
    return {"counts": counts,
            "errors": [relative_squared_error(images[count], truth) for count in counts],
            "mean_ratio": [float(images[count].mean() / truth.mean()) for count in counts],
            "skipped_steps": outcome.readings["skipped_steps"][0]}


def run_baseline(arm: str, stream, truth: np.ndarray, marks: tuple[int, ...], seed: int) -> dict:
    config = ARMS[arm][0].baseline
    images = {count: baseline_flux(config, stream.positions[:count], stream.elapsed(count), truth.shape[0], 1,
                                   np.random.default_rng(seed)) for count in marks}
    return {"counts": list(marks), "errors": [relative_squared_error(images[c], truth) for c in marks],
            "mean_ratio": [float(images[c].mean() / truth.mean()) for c in marks], "skipped_steps": 0.0}


def plot(image: str, results: dict, capacities: dict, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.4), constrained_layout=True)
    colors = {"grid": ("#2a78d6", "#7b5bd6", "#3f9a5b"), "feature mesh": ("#d6702a", "#c04ba8", "#b8a020"),
              "Gaussian mixture": ("#0f7f93", "#00a3a3"),
              "baseline": ("#111111", "#555555", "#888888", "#aa4444", "#44aa99", "#9966cc")}
    used = {"grid": 0, "feature mesh": 0, "Gaussian mixture": 0, "baseline": 0}
    for label, runs in results.items():
        family = ("grid" if label.startswith("grid") else "feature mesh" if label.startswith("feature")
                  else "Gaussian mixture" if label.startswith("Gaussian") else "baseline")
        color = colors[family][used[family] % len(colors[family])]
        used[family] += 1
        style = "s:" if family == "baseline" else "o-"
        for index, run in enumerate(runs):
            axes[0].loglog(run["counts"], run["errors"], style, color=color, lw=1.6, ms=4,
                           alpha=1.0 if index == 0 else 0.5, label=label if index == 0 else None)
            axes[1].semilogx(run["counts"], run["mean_ratio"], style, color=color, lw=1.6, ms=4,
                             alpha=1.0 if index == 0 else 0.5)
    for (family, value), style in zip(capacities.items(), ("--", ":")):
        axes[0].axhline(value, color="black", ls=style, lw=1.2, label=f"{family} fitted to the true image: {value:.3f}")
    axes[0].set_xlabel("photons received")
    axes[0].set_ylabel("relative squared error against the true image")
    axes[0].set_title(f"{image}: error as photons arrive")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, which="both", alpha=0.25)
    axes[1].axhline(1.0, color="#999999", lw=1)
    axes[1].set_xlabel("photons received")
    axes[1].set_ylabel("mean flux / true mean")
    axes[1].set_title("flux level")
    figure.savefig(path, dpi=100)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True)
    parser.add_argument("--image", action="append")
    parser.add_argument("--final-count", type=int, default=20000)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--configuration", action="append",
                        help="labels from CONFIGURATIONS or BASELINE_CONFIGURATIONS (default all)")
    parser.add_argument("--merge", action="store_true",
                        help="keep configurations already in <image>.json and run only the missing ones")
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    marks = checkpoints(args.final_count)
    for image in args.image or ["test-bump", "kodim05"]:
        resolution = RESOLUTION.get(image, 512)
        config = arm_config("grid-dre-a1", image)
        config = replace(config, stream=replace(config.stream, resolution=resolution))
        truth = true_flux(config)
        streams = [simulate_stream(truth, StreamConfig(image=image, resolution=resolution, final_count=args.final_count,
                                                       checkpoints=marks), RandomDomains(seed))
                   for seed in range(args.seeds)]
        start = time.perf_counter()
        existing = output / f"{image}.json"
        if args.merge and existing.is_file():
            stored = json.loads(existing.read_text())
            capacities, results = stored["capacities"], stored["results"]
        else:
            capacities = {"feature grid": grid_capacity(ARMS["grid-dre-a1"][0], truth, 0),
                          "feature mesh": feature_capacity(ARMS["feature-dre-a1"][0], streams[0], truth, 0)}
            results = {}
        print(f"{image}: capacity references {capacities} ({time.perf_counter() - start:.0f} s)", flush=True)
        for label in args.configuration or [*CONFIGURATIONS, *BASELINE_CONFIGURATIONS]:
            if label in results and len(results[label]) == len(streams):
                continue
            results[label] = []
            for seed, stream in enumerate(streams):
                start = time.perf_counter()
                if label in BASELINE_CONFIGURATIONS:
                    run = run_baseline(BASELINE_CONFIGURATIONS[label], stream, truth, marks, seed)
                else:
                    arm, batch, exponent = CONFIGURATIONS[label]
                    run = run_configuration(arm, batch, exponent, image, stream, truth, marks, seed)
                results[label].append(run)
                print(f"{image} | {label} | seed {seed}: errors "
                      + ", ".join(f"{count}: {error:.3f}" for count, error in zip(run["counts"], run["errors"]))
                      + f"; mean flux at {run['counts'][-1]}: {run['mean_ratio'][-1]:.3f}"
                      + f" ({time.perf_counter() - start:.0f} s)", flush=True)
            (output / f"{image}.json").write_text(json.dumps({"capacities": capacities, "results": results}, indent=1))
            plot(image, results, capacities, output / f"{image}.png")
        print(f"wrote {output / (image + '.png')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
