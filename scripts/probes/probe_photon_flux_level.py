"""Where the total-flux drift of one-photon steps comes from.

Usage:

    python scripts/probes/probe_photon_flux_level.py --image test-constant --image kodim05 \
        [--replicate 0] [--output docs/pages/photon-flux/probes]

Runs the base arm (maximum likelihood, one-photon batches, one step each) on
one stream under several update rules, one after another in this process.
After every batch it records the field's integral as a fraction of the true
image's integral; at the final count it records each corner's log-color
change against its photon support, the sum over the photons received after
the initial mesh of the corner's mean value coordinate. Maximum likelihood's
stationarity condition makes the field's integral equal the photon mass, so
an update rule whose expected step is the expected gradient holds the flux
level, and one that departs from it shows where. Writes
``<image>-flux-level.png`` and prints one line per rule.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.apps.photon_flux.evaluation import relative_squared_error  # noqa: E402
from src.apps.photon_flux.experiment import true_flux  # noqa: E402
from src.apps.photon_flux.fitting import MeshFitter  # noqa: E402
from src.apps.photon_flux.mesh import field_integral, locate, mean_value_weights, rasterize  # noqa: E402
from src.apps.photon_flux.photons import load_or_simulate  # noqa: E402
from src.apps.photon_flux.presets import arm_config  # noqa: E402
from src.core.utils.randomness import RandomDomains  # noqa: E402

# Rule name -> (arm whose optimizer it starts from, optimizer fields replaced).
RULES = {
    "Adam (0.9, 0.99)": ("base", {}),
    "Adam (0.9, 0.999)": ("base", {"adam_betas": (0.9, 0.999)}),
    "Adam (0.9, 0.9999)": ("base", {"adam_betas": (0.9, 0.9999)}),
    "Adam, epsilon 1e-2": ("base", {"adam_epsilon": 1e-2}),
    "Adam, colors only": ("base", {"free_corners": False}),
    "momentum SGD": ("momentum", {}),
}
COLORS = ("#2a78d6", "#7b5bd6", "#c04ba8", "#d6702a", "#3f9a5b", "#5c5c5c")


def corner_support(fitter: MeshFitter, photons: np.ndarray) -> np.ndarray:
    """Sum over ``photons`` of each corner's mean value coordinate in the current mesh."""
    mesh = fitter.mesh
    cells = locate(mesh, photons)
    with torch.no_grad():
        weights, corners = mean_value_weights(torch.as_tensor(mesh.positions), torch.as_tensor(mesh.padded),
                                              torch.as_tensor(cells), torch.as_tensor(photons))
    return np.bincount(corners.numpy().ravel(), weights.numpy().ravel(), minlength=mesh.corner_count)


def run_rule(arm: str, fields: dict, image: str, replicate: int) -> dict:
    config = arm_config(arm, image)
    method = replace(config.method, optimizer=replace(config.method.optimizer, **fields))
    truth = true_flux(config)
    stream = load_or_simulate(truth, config.stream, replicate, config.stream_cache)
    final = config.stream.final_count
    fitter = MeshFitter(method, stream, (final,), RandomDomains(replicate), score=False)
    initial_log_colors = fitter.mesh.log_colors.copy()
    counts, levels = [fitter.received], []
    with torch.no_grad():
        levels.append(float(field_integral(fitter.mesh, torch.as_tensor(fitter.mesh.positions),
                                           torch.as_tensor(fitter.mesh.log_colors), fitter.rule)))
    for batch in stream.batches(method.optimizer.batch_photons, (final,)):
        fitter.receive(batch)
        with torch.no_grad():
            levels.append(float(field_integral(fitter.mesh, torch.as_tensor(fitter.mesh.positions),
                                               torch.as_tensor(fitter.mesh.log_colors), fitter.rule)))
        counts.append(batch.stop)
    if fitter.mesh.corner_count != len(initial_log_colors):
        raise RuntimeError("the probe needs a fixed corner set; this arm changes the topology")
    estimate = rasterize(fitter.mesh, config.stream.resolution, 1)
    return {
        "counts": np.array(counts),
        "levels": np.array(levels) / float(truth.mean()),
        "photon_mass": np.array([stream.flux_estimate(count) for count in counts]) / float(truth.mean()),
        "support": corner_support(fitter, stream.positions[stream.initial_count:final]),
        "change": fitter.mesh.log_colors - initial_log_colors,
        "error": relative_squared_error(estimate, truth),
        "skipped": fitter.skipped_steps,
    }


def figure_for(image: str, results: dict[str, dict], path: Path) -> None:
    figure = plt.figure(figsize=(15, 8.2), constrained_layout=True)
    grid = figure.add_gridspec(2, len(results))
    trajectory = figure.add_subplot(grid[0, :])
    first = next(iter(results.values()))
    trajectory.plot(first["counts"], first["photon_mass"], color="black", lw=1, ls="--",
                    label="photon mass (flux estimate from photons so far)")
    for (name, result), color in zip(results.items(), COLORS):
        trajectory.plot(result["counts"], result["levels"], color=color, lw=2,
                        label=f"{name}: error {result['error']:.3f}")
    trajectory.axhline(1.0, color="#999999", lw=1)
    trajectory.set_xlabel("photons received")
    trajectory.set_ylabel("field integral / true integral")
    trajectory.set_title(f"{image}: total flux of the maximum-likelihood mesh under one-photon steps")
    trajectory.legend(fontsize=8, ncol=2)
    lowest = min(result["change"].min() for result in results.values())
    highest = max(result["change"].max() for result in results.values())
    for column, ((name, result), color) in enumerate(zip(results.items(), COLORS)):
        axis = figure.add_subplot(grid[1, column])
        axis.scatter(result["support"], result["change"], s=8, color=color, linewidths=0, alpha=0.7)
        axis.axhline(0.0, color="#999999", lw=1)
        axis.set_xscale("symlog", linthresh=0.1)
        axis.set_ylim(lowest - 0.1, highest + 0.1)
        axis.set_xlabel("corner photon support")
        if column == 0:
            axis.set_ylabel("log-color change, 100 → final")
        axis.set_title(name, fontsize=9)
    figure.savefig(path, dpi=90)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", action="append", required=True)
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--output", default="docs/pages/photon-flux/probes")
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for image in args.image:
        results = {}
        for name, (arm, fields) in RULES.items():
            result = run_rule(arm, fields, image, args.replicate)
            results[name] = result
            low = result["support"] < 0.5
            print(f"{image} | {name}: final level {result['levels'][-1]:.3f} "
                  f"(photon mass {result['photon_mass'][-1]:.3f}), error {result['error']:.3f}, "
                  f"median log-color change {np.median(result['change'][low]):+.2f} on {low.sum()} corners "
                  f"with support < 0.5, {np.median(result['change'][~low]):+.2f} on the other "
                  f"{(~low).sum()}; skipped {result['skipped']}", flush=True)
        path = output / f"{image}-flux-level.png"
        figure_for(image, results, path)
        print(f"wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
