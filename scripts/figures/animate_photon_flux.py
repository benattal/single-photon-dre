"""Animate the evolution of a reconstruction over one photon stream.

Usage:

    python scripts/figures/animate_photon_flux.py --arm base --arm kde --image kodim05 \
        [--replicate 0] [--every 10] [--output docs/pages/photon-flux/animations]

For each arm (any optimization-based mesh arm, feature-mesh arm or kernel baseline, with the
constants in ``SELECTED``), runs one replicate stream with checkpoints every
``--every`` photons from the initial count to 500 and writes
``<image>-<arm>.gif``. Each frame shows the true image, the reconstruction
(with the mesh and the photons received so far), and the full-resolution
relative squared error so far; the error panel's title also gives the
reconstruction's mean flux as a fraction of the true mean. Mesh arms use
their fitter's snapshots; the checkpoints cut batches, so batch boundaries
can differ slightly from a run without frames. Baselines are re-estimated
from the photons received. Arms that do not change with the photons (the
initial fit and the mesh fitted to the true image) get no animation.

The arms run one after another in one process. After the last arm,
``<image>-gallery.png`` shows every arm's reconstruction at the final count
beside the true image, on one display scale.
"""

from __future__ import annotations

import argparse
import io
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from PIL import Image  # noqa: E402

from src.apps.photon_flux.baselines import baseline_flux  # noqa: E402
from src.apps.photon_flux.config import (  # noqa: E402
    BaselineMethod, FeatureMeshMethod, GridFieldMethod, MeshGradientMethod, MixtureFieldMethod)
from src.apps.photon_flux.evaluation import relative_squared_error  # noqa: E402
from src.apps.photon_flux.experiment import WORKFLOWS, mesh_segments, true_flux  # noqa: E402
from src.apps.photon_flux.fitting import fit_mesh  # noqa: E402
from src.apps.photon_flux.mesh import rasterize  # noqa: E402
from src.apps.photon_flux.photons import load_or_simulate  # noqa: E402
from src.apps.photon_flux.presets import arm_config  # noqa: E402
from src.core.utils.randomness import RandomDomains  # noqa: E402


# Cells smaller than this fraction of the unit square are reported as collapsed.
COLLAPSED_AREA = 1e-3


def frames_for(arm: str, image: str, replicate: int, every: int):
    """(count, reconstruction, mesh or None) for each frame, and the true image."""
    config = arm_config(arm, image)
    counts = tuple(range(config.stream.initial_count, config.stream.final_count + 1, every))
    if counts[-1] != config.stream.final_count:
        counts += (config.stream.final_count,)
    config = replace(config, stream=replace(config.stream, checkpoints=counts))
    truth = true_flux(config)
    stream = load_or_simulate(truth, config.stream, replicate, config.stream_cache)
    resolution = config.stream.resolution
    if isinstance(config.method, MeshGradientMethod):
        outcome = fit_mesh(config.method, stream, counts, RandomDomains(replicate), score=False)
        frames = [(count, rasterize(mesh, resolution, 1), mesh)
                  for count, mesh in sorted(outcome.snapshots.items())]
    elif isinstance(config.method, FeatureMeshMethod):
        from src.apps.photon_flux.features import fit_feature_mesh, rasterize_features

        outcome, field, initial_fit_error = fit_feature_mesh(config.method, stream, counts, RandomDomains(replicate),
                                                             score=False)
        print(f"{image} {arm}: initial-fit relative error {initial_fit_error:.2e}", flush=True)
        frames = [(count, rasterize_features(field, state, resolution, 1), state.mesh)
                  for count, state in sorted(outcome.snapshots.items())]
    elif isinstance(config.method, (GridFieldMethod, MixtureFieldMethod)):
        from src.apps.photon_flux.field_fitting import rasterize_field
        from src.apps.photon_flux.grid_field import fit_grid_field
        from src.apps.photon_flux.mixture_field import fit_mixture_field

        fit = fit_grid_field if isinstance(config.method, GridFieldMethod) else fit_mixture_field
        outcome, field = fit(config.method, stream, counts, RandomDomains(replicate))
        frames = [(count, rasterize_field(field, state, resolution, 1), None)
                  for count, state in sorted(outcome.snapshots.items())]
    elif isinstance(config.method, BaselineMethod):
        rng = RandomDomains(replicate).stream("baseline")
        frames = [(count, baseline_flux(config.method.baseline, stream.positions[:count], stream.elapsed(count),
                                        resolution, config.evaluation.supersample, rng), None)
                  for count in counts]
    else:
        final = replace(config, stream=replace(config.stream, checkpoints=(config.stream.final_count,)))
        result = WORKFLOWS[type(config.method)](final, stream, truth, RandomDomains(replicate))
        frames = [(count, estimate, result.mesh) for count, estimate in result.estimates.items()]
    return frames, truth, stream


def draw_mesh(axis, mesh) -> str:
    """Draw a mesh's edges; returns its cell count and collapsed-cell count as text."""
    if mesh is None:
        return ""
    axis.add_collection(LineCollection(mesh_segments(mesh), colors="tab:orange", linewidths=0.9))
    collapsed = int((mesh.areas() < COLLAPSED_AREA).sum())
    return f", {mesh.cell_count} cells ({collapsed} collapsed)"


def mean_ratio(estimate: np.ndarray, truth: np.ndarray) -> float:
    """The reconstruction's mean flux as a fraction of the true mean."""
    return float(estimate.mean() / truth.mean())


def render(arm: str, image: str, frames, truth: np.ndarray, stream, path: Path) -> None:
    scale = float(np.percentile(truth, 99.5))
    counts = [count for count, _, _ in frames]
    errors = [relative_squared_error(estimate, truth) for _, estimate, _ in frames]
    pictures = []
    for index, (count, estimate, mesh) in enumerate(frames):
        figure, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
        axes[0].imshow(truth, cmap="gray", vmin=0, vmax=scale, extent=(0, 1, 1, 0))
        axes[0].set_title(f"{image}: true image")
        axes[1].imshow(estimate, cmap="gray", vmin=0, vmax=scale, extent=(0, 1, 1, 0))
        cells = draw_mesh(axes[1], mesh)
        received = stream.positions[:count]
        axes[1].scatter(received[:, 0], received[:, 1], s=3, c="tab:cyan", linewidths=0)
        axes[1].set_xlim(0, 1)
        axes[1].set_ylim(1, 0)
        axes[1].set_title(f"{arm}: {count} photons{cells}", fontsize=10)
        axes[2].plot(counts[:index + 1], errors[:index + 1], color="#2a78d6", lw=2)
        axes[2].set_xlim(counts[0], counts[-1])
        axes[2].set_ylim(0, max(errors) * 1.05)
        axes[2].set_xlabel("photons received")
        axes[2].set_ylabel("relative squared error, 512²")
        axes[2].set_title(f"error {errors[index]:.3f}, mean flux {mean_ratio(estimate, truth):.2f}× true")
        for axis in axes[:2]:
            axis.set_xticks([])
            axis.set_yticks([])
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=110)
        plt.close(figure)
        buffer.seek(0)
        pictures.append(Image.open(buffer).convert("P", palette=Image.ADAPTIVE))
    durations = [120] * (len(pictures) - 1) + [1500]
    pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=durations, loop=0)


def gallery(image: str, finals: list[tuple[str, int, np.ndarray, object]], truth: np.ndarray, path: Path) -> None:
    """The true image and every arm's final reconstruction, with mesh edges, on one display scale."""
    scale = float(np.percentile(truth, 99.5))
    columns = min(5, len(finals) + 1)
    rows = -(-(len(finals) + 1) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(3.1 * columns, 3.35 * rows), constrained_layout=True,
                                squeeze=False)
    panels = [(f"{image}: true image", truth, None, "")]
    panels += [(f"{arm}, {count} photons", estimate, mesh,
                f"\nerror {relative_squared_error(estimate, truth):.3f}, mean {mean_ratio(estimate, truth):.2f}×")
               for arm, count, estimate, mesh in finals]
    for axis, (title, picture, mesh, readings) in zip(axes.flat, panels):
        axis.imshow(picture, cmap="gray", vmin=0, vmax=scale, extent=(0, 1, 1, 0))
        cells = draw_mesh(axis, mesh)
        axis.set_xlim(0, 1)
        axis.set_ylim(1, 0)
        axis.set_title(title + cells + readings, fontsize=9)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    for axis in list(axes.flat)[len(panels):]:
        axis.set_axis_off()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", action="append", required=True)
    parser.add_argument("--image", action="append", required=True)
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--output", default="docs/pages/photon-flux/animations")
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for image in args.image:
        finals = []
        for arm in args.arm:
            frames, truth, stream = frames_for(arm, image, args.replicate, args.every)
            count, estimate, mesh = frames[-1]
            finals.append((arm, count, estimate, mesh))
            print(f"{image} {arm}: error {relative_squared_error(estimate, truth):.3f}, "
                  f"mean flux {mean_ratio(estimate, truth):.3f} x true", flush=True)
            if len(frames) > 1:
                path = output / f"{image}-{arm}.gif"
                render(arm, image, frames, truth, stream, path)
                print(f"wrote {path}", flush=True)
        if len(finals) > 1:
            path = output / f"{image}-gallery.png"
            gallery(image, finals, truth, path)
            print(f"wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
