"""Convergence strip: reconstructions as the photon count grows, beside the true image.

Usage:

    python scripts/figures/convergence_strip_photon_flux.py --image kodim05 \
        [--counts 500 5000 50000 500000] [--seed 0] \
        [--field "grid-dre-a1:4=Hash grid" --field "prior-dre-a1-r512:16=Deep image prior"] \
        [--output docs/pages/photon-flux/convergence] [--render-only]

One stream of ``max(counts)`` photons; each method's reconstruction at
every count. Each ``--field ARM:BATCH[=LABEL]`` (a feature grid, Gaussian
mixture or deep prior arm) runs one pass over the stream in batches of
``BATCH`` photons, snapshotted at the counts; the cross-validated KDE is
re-estimated from the photons received. Writes ``<image>-frames.npz``
(the true image and every reconstruction; never committed),
``<image>-strip.png`` (full frames, no overlays), ``<image>-crops.png`` (a
128-pixel crop of each), ``<image>-curve.png`` (error against photon count
with the best fixed-KDE floor of the image) and ``<image>-strip.json``.
``--render-only`` redraws the figures from a saved ``<image>-frames.npz``.
Needs a GPU (and tiny-cuda-nn for the grid and mixture) unless rendering
only.
"""

from __future__ import annotations

import argparse
import json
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
from scipy.ndimage import gaussian_filter  # noqa: E402

from src.apps.photon_flux.baselines import baseline_flux  # noqa: E402
from src.apps.photon_flux.config import StreamConfig  # noqa: E402
from src.apps.photon_flux.evaluation import relative_squared_error  # noqa: E402
from src.apps.photon_flux.experiment import FIELD_FITS, true_flux  # noqa: E402
from src.apps.photon_flux.field_fitting import rasterize_field  # noqa: E402
from src.apps.photon_flux.photons import simulate_stream  # noqa: E402
from src.apps.photon_flux.presets import ARMS, arm_config  # noqa: E402
from src.core.utils.randomness import RandomDomains  # noqa: E402

BASELINES = {"KDE, cross-validated bandwidth": "kde-lscv"}
CROP = (slice(96, 224), slice(160, 288))


def kde_floor(truth: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Expected error of the best fixed-bandwidth Gaussian KDE at each count (blur bias plus variance)."""
    resolution = truth.shape[0]
    sigmas = np.geomspace(0.3, 120, 48)
    rho = truth.mean() ** 2 / (truth ** 2).mean()
    bias = np.array([((gaussian_filter(truth, s, mode="reflect") - truth) ** 2).sum() / (truth ** 2).sum()
                     for s in sigmas])
    variance = rho / (4 * np.pi * counts[:, None] * (sigmas[None, :] / resolution) ** 2)
    return (bias[None, :] + variance).min(axis=1)


def parse_field(text: str) -> tuple[str, int, str]:
    """``ARM:BATCH[=LABEL]`` to (arm, batch photons, label)."""
    spec, _, label = text.partition("=")
    arm, _, batch = spec.partition(":")
    batch = int(batch or 1)
    return arm, batch, label or f"{arm} ({batch} photon{'s' if batch > 1 else ''} per step)"


def fit_frames(image: str, counts: tuple[int, ...], seed: int, fields: list[tuple[str, int, str]]
               ) -> tuple[np.ndarray, dict[str, dict[int, np.ndarray]]]:
    """The true image and each method's reconstruction at every count, on one stream."""
    truth = true_flux(arm_config("kde", image))
    stream = simulate_stream(truth, StreamConfig(image=image, resolution=truth.shape[0], final_count=counts[-1],
                                                 checkpoints=counts), RandomDomains(seed))
    frames: dict[str, dict[int, np.ndarray]] = {}
    for label, arm in BASELINES.items():
        start = time.perf_counter()
        config = ARMS[arm][0].baseline
        frames[label] = {count: baseline_flux(config, stream.positions[:count], stream.elapsed(count),
                                              truth.shape[0], 1, np.random.default_rng(seed)) for count in counts}
        report(image, label, frames[label], truth, counts, start)
    for arm, batch, label in fields:
        start = time.perf_counter()
        method = ARMS[arm][0]
        method = replace(method, training=replace(method.training, batch_photons=batch))
        outcome, field = FIELD_FITS[type(method)](method, stream, counts, RandomDomains(seed))
        frames[label] = {count: rasterize_field(field, outcome.snapshots[count], truth.shape[0], 1) for count in counts}
        report(image, label, frames[label], truth, counts, start)
    return truth, frames


def report(image: str, label: str, by_count: dict[int, np.ndarray], truth: np.ndarray, counts: tuple[int, ...],
           start: float) -> None:
    print(f"{image} | {label}: " + ", ".join(f"{c}: {relative_squared_error(by_count[c], truth):.3f}" for c in counts)
          + f" ({time.perf_counter() - start:.0f} s)", flush=True)


def render(image: str, truth: np.ndarray, frames: dict[str, dict[int, np.ndarray]], counts: tuple[int, ...],
           output: Path) -> None:
    """The strip, crop and curve figures and the error JSON of one image."""
    errors = {label: [relative_squared_error(frames[label][c], truth) for c in counts] for label in frames}
    (output / f"{image}-strip.json").write_text(json.dumps({"counts": counts, "errors": errors}, indent=1))
    scale = float(np.percentile(truth, 99.5))
    for name, window in (("strip", (slice(None), slice(None))), ("crops", CROP)):
        rows, columns = len(frames), len(counts) + 1
        figure, axes = plt.subplots(rows, columns, figsize=(2.9 * columns, 3.05 * rows), constrained_layout=True,
                                    squeeze=False)
        for row, (label, by_count) in enumerate(frames.items()):
            axes[row, 0].imshow(truth[window], cmap="gray", vmin=0, vmax=scale)
            axes[row, 0].set_title("true image" if row == 0 else "", fontsize=10)
            axes[row, 0].set_ylabel(label, fontsize=11)
            for column, count in enumerate(counts, start=1):
                axes[row, column].imshow(by_count[count][window], cmap="gray", vmin=0, vmax=scale)
                axes[row, column].set_title(f"{count:,} photons, error {errors[label][column - 1]:.3f}", fontsize=9)
        for axis in axes.flat:
            axis.set_xticks([])
            axis.set_yticks([])
        what = "full frame" if name == "strip" else "128-pixel crop (rows 96-224, columns 160-288)"
        figure.suptitle(f"{image}: reconstructions as photons arrive ({what}; one display scale, no overlays)",
                        fontsize=11)
        figure.savefig(output / f"{image}-{name}.png", dpi=90)
        plt.close(figure)
    grid = np.geomspace(counts[0] / 2, counts[-1] * 2, 60)
    figure, axis = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    axis.loglog(grid, kde_floor(truth, grid), color="#999999", lw=2, label="best possible fixed KDE (expected)")
    for (label, values), color in zip(errors.items(), ("#111111", "#2a78d6", "#d0632a", "#3f9a5b")):
        axis.loglog(counts, values, "o-", color=color, lw=2, label=label)
    axis.set_xlabel("photons")
    axis.set_ylabel("relative squared error against the true image")
    axis.set_title(f"{image}: error as photons arrive (one stream)")
    axis.grid(True, which="both", alpha=0.3)
    axis.legend(fontsize=8)
    figure.savefig(output / f"{image}-curve.png", dpi=100)
    plt.close(figure)
    print(f"wrote {output}/{image}-strip.png, -crops.png, -curve.png", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", action="append", required=True)
    parser.add_argument("--counts", type=int, nargs="+", default=[500, 5000, 50000, 500000])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--field", action="append", default=None, help="ARM:BATCH[=LABEL], repeatable")
    parser.add_argument("--output", default="docs/pages/photon-flux/convergence")
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    counts = tuple(sorted(args.counts))
    fields = [parse_field(text) for text in (args.field or ["grid-dre-a1:4"])]
    for image in args.image:
        stored = output / f"{image}-frames.npz"
        if args.render_only:
            with np.load(stored) as saved:
                labels = [str(label) for label in saved["labels"]]
                truth = saved["truth"]
                frames = {label: {count: saved[f"frame_{index}_{count}"] for count in counts}
                          for index, label in enumerate(labels)}
        else:
            truth, frames = fit_frames(image, counts, args.seed, fields)
            np.savez_compressed(stored, truth=truth, labels=np.array(list(frames)), counts=np.array(counts),
                                **{f"frame_{index}_{count}": by_count[count]
                                   for index, by_count in enumerate(frames.values()) for count in counts})
        render(image, truth, frames, counts, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
