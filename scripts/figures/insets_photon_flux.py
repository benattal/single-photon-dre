"""Final reconstructions with zoomed insets, on several streams, beside the true image.

Usage:

    python scripts/figures/insets_photon_flux.py --image kodim05 [--count 500] [--seeds 0 1 2] \
        [--arm grid-dre-a1-f128 --arm kde-lscv ...] [--kde-oracle 0.0933] \
        [--output docs/pages/photon-flux/oracle]

For each listed seed (cached 500-photon streams), every arm's reconstruction
at ``--count`` photons is shown full frame and as a 128-pixel crop, on one
display scale with no overlays; only the true image marks the crop. A fixed
KDE at ``--kde-oracle`` (the bandwidth constant the oracle study found best)
is added when given. Writes ``<image>-insets.png``. Needs a GPU for learned
arms.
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
from matplotlib.patches import Rectangle  # noqa: E402

from src.apps.photon_flux.baselines import baseline_flux  # noqa: E402
from src.apps.photon_flux.config import BaselineConfig, BaselineMethod  # noqa: E402
from src.apps.photon_flux.evaluation import relative_squared_error  # noqa: E402
from src.apps.photon_flux.experiment import WORKFLOWS, true_flux  # noqa: E402
from src.apps.photon_flux.photons import load_or_simulate  # noqa: E402
from src.apps.photon_flux.presets import arm_config  # noqa: E402
from src.core.utils.randomness import RandomDomains  # noqa: E402

CROP = (slice(96, 224), slice(160, 288))


def reconstruct(arm: str, image: str, stream, truth: np.ndarray, count: int, seed: int) -> np.ndarray:
    config = arm_config(arm, image)
    if isinstance(config.method, BaselineMethod):
        return baseline_flux(config.method.baseline, stream.positions[:count], stream.elapsed(count), truth.shape[0],
                             1, np.random.default_rng(seed))
    config = replace(config, stream=replace(config.stream, checkpoints=(count,)))
    return WORKFLOWS[type(config.method)](config, stream, truth, RandomDomains(seed)).estimates[count]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", required=True)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--arm", action="append")
    parser.add_argument("--kde-oracle", type=float)
    parser.add_argument("--output", default="docs/pages/photon-flux/oracle")
    args = parser.parse_args()
    torch.set_num_threads(4)
    arms = args.arm or ["grid-dre-a1-f128", "grid-nce-nu16-f128", "kde-lscv"]
    config = arm_config("kde", args.image)
    truth = true_flux(config)
    scale = float(np.percentile(truth, 99.5))
    columns = len(arms) + 1 + (1 if args.kde_oracle else 0)
    figure, axes = plt.subplots(2 * len(args.seeds), columns, figsize=(2.8 * columns, 5.8 * len(args.seeds)),
                                constrained_layout=True, squeeze=False)
    for index, seed in enumerate(args.seeds):
        stream = load_or_simulate(truth, config.stream, seed, config.stream_cache)
        panels = [(arm, reconstruct(arm, args.image, stream, truth, args.count, seed)) for arm in arms]
        if args.kde_oracle:
            oracle = BaselineConfig(name="kde", bandwidth_scale=args.kde_oracle)
            panels.append((f"KDE, oracle h0 {args.kde_oracle:g}",
                           baseline_flux(oracle, stream.positions[:args.count], stream.elapsed(args.count),
                                         truth.shape[0], 1, np.random.default_rng(seed))))
        row = 2 * index
        axes[row, 0].imshow(truth, cmap="gray", vmin=0, vmax=scale)
        axes[row, 0].add_patch(Rectangle((CROP[1].start, CROP[0].start), 128, 128, fill=False, color="tab:orange",
                                         lw=1.2))
        axes[row, 0].set_title(f"true image (stream {seed})", fontsize=9)
        axes[row + 1, 0].imshow(truth[CROP], cmap="gray", vmin=0, vmax=scale)
        axes[row + 1, 0].set_title("true image, crop", fontsize=9)
        for column, (name, estimate) in enumerate(panels, start=1):
            error = relative_squared_error(estimate, truth)
            axes[row, column].imshow(estimate, cmap="gray", vmin=0, vmax=scale)
            axes[row, column].set_title(f"{name}\nerror {error:.3f}", fontsize=8)
            axes[row + 1, column].imshow(estimate[CROP], cmap="gray", vmin=0, vmax=scale)
            axes[row + 1, column].set_title(f"{name}, crop", fontsize=8)
            print(f"{args.image} stream {seed} | {name}: error {error:.3f}", flush=True)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle(f"{args.image}: reconstructions after {args.count} photons, full frame and 128-pixel crop "
                    "(one display scale, no overlays on the reconstructions)", fontsize=10)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / f"{args.image}-insets.png", dpi=85)
    print(f"wrote {output / (args.image + '-insets.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
