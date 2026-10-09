"""Oracle-tuned baselines beside the learned representations, on real images.

Usage:

    python scripts/probes/probe_baseline_oracle.py --image kodim05 --image kodim23 \
        [--seeds 8] [--output docs/pages/photon-flux/oracle]

Every baseline family's smoothing constant is swept over a wide grid and
scored against the true image at 100, 300 and 500 photons on the same
``--seeds`` cached 500-photon streams; the best constant per count is the
oracle (it uses the true image, so it bounds what any selection rule could
reach). The learned arms run at their preset settings on the same streams.
Writes, per image:

- ``<image>.json``: errors by family, constant, count and seed;
- ``<image>-sweep.png``: mean error at 500 photons against each family's
  constant, with the learned arms' means as horizontal lines;
- ``<image>-final.png``: the true image and every method's 500-photon
  reconstruction on seed 0 (oracle constants for the baselines), on one
  display scale, with no overlays, and the signed difference to the truth.

Needs a GPU and tiny-cuda-nn for the learned arms. Runs one estimate at a time.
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

from src.apps.photon_flux.baselines import baseline_flux  # noqa: E402
from src.apps.photon_flux.config import BaselineConfig  # noqa: E402
from src.apps.photon_flux.evaluation import relative_squared_error  # noqa: E402
from src.apps.photon_flux.experiment import WORKFLOWS, true_flux  # noqa: E402
from src.apps.photon_flux.photons import load_or_simulate  # noqa: E402
from src.apps.photon_flux.presets import arm_config  # noqa: E402
from src.core.utils.randomness import RandomDomains  # noqa: E402

COUNTS = (100, 300, 500)
# Family -> (baseline config without the swept field, swept field, grid).
FAMILIES = {
    "kde": (BaselineConfig(name="kde"), "bandwidth_scale", np.geomspace(0.01, 0.6, 12)),
    "abramson, alpha 1/2": (BaselineConfig(name="abramson"), "bandwidth_scale", np.geomspace(0.01, 0.6, 12)),
    "abramson, alpha 1": (BaselineConfig(name="abramson", adaptive_sensitivity=1.0), "bandwidth_scale",
                          np.geomspace(0.01, 0.6, 12)),
    "kde-adaptive": (BaselineConfig(name="kde-adaptive"), "neighbors_scale", np.geomspace(0.01, 2.0, 12)),
    "knn": (BaselineConfig(name="knn"), "neighbors_scale", np.geomspace(0.02, 4.0, 12)),
    "progressive": (BaselineConfig(name="progressive"), "progressive_initial_radius", np.geomspace(0.01, 1.0, 12)),
    "ppm": (BaselineConfig(name="ppm"), "ppm_initial_radius", np.geomspace(0.01, 0.3, 10)),
    "rdp": (BaselineConfig(name="rdp", rdp_shifts=8), "rdp_penalty", np.geomspace(0.01, 3.0, 10)),
    "dtfe": (BaselineConfig(name="dtfe", cell_photons_exponent=2.0 / 3.0), "cell_photons_scale",
             np.geomspace(0.02, 1.0, 8)),
    "voronoi-resampled": (BaselineConfig(name="voronoi-resampled", cell_photons_exponent=2.0 / 3.0),
                          "cell_photons_scale", np.geomspace(0.005, 0.2, 8)),
}
DATA_DRIVEN = {"kde-lscv": BaselineConfig(name="kde-lscv")}
LEARNED_ARMS = ("grid-dre-a1", "grid-nce-nu16", "mixture-dre-a1", "mixture-nce-nu16", "feature-dre-a2", "dre-a2")
LEARNED_COLORS = ("#c04ba8", "#7b5bd6", "#2a78d6", "#3f9a5b", "#d6702a", "#5c5c5c")


def baseline_errors(config: BaselineConfig, streams, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Errors ``(seeds, counts)`` and the seed-0 reconstruction at the last count."""
    errors, final = np.zeros((len(streams), len(COUNTS))), None
    for seed, stream in enumerate(streams):
        for column, count in enumerate(COUNTS):
            estimate = baseline_flux(config, stream.positions[:count], stream.elapsed(count), truth.shape[0], 1,
                                     np.random.default_rng(seed))
            errors[seed, column] = relative_squared_error(estimate, truth)
            if seed == 0 and count == COUNTS[-1]:
                final = estimate
    return errors, final


def learned_errors(arm: str, image: str, streams, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    config = arm_config(arm, image)
    config = replace(config, stream=replace(config.stream, checkpoints=tuple(c for c in COUNTS
                                                                              if c >= config.stream.initial_count)))
    errors, final = np.zeros((len(streams), len(COUNTS))), None
    for seed, stream in enumerate(streams):
        result = WORKFLOWS[type(config.method)](config, stream, truth, RandomDomains(seed))
        for column, count in enumerate(COUNTS):
            errors[seed, column] = relative_squared_error(result.estimates[count], truth)
        if seed == 0:
            final = result.estimates[COUNTS[-1]]
    return errors, final


def final_figure(image: str, truth: np.ndarray, finals: dict[str, tuple[np.ndarray, float]], path: Path) -> None:
    scale = float(np.percentile(truth, 99.5))
    panels = [("true image", truth, None)] + [(f"{name}\nerror {error:.3f}", estimate, estimate - truth)
                                              for name, (estimate, error) in finals.items()]
    columns = 6
    rows = -(-len(panels) // columns)
    figure, axes = plt.subplots(2 * rows, columns, figsize=(2.9 * columns, 5.9 * rows), constrained_layout=True,
                                squeeze=False)
    limit = scale * 0.5
    for index, (title, picture, difference) in enumerate(panels):
        row, column = 2 * (index // columns), index % columns
        axes[row, column].imshow(picture, cmap="gray", vmin=0, vmax=scale)
        axes[row, column].set_title(title, fontsize=8)
        if difference is not None:
            axes[row + 1, column].imshow(difference, cmap="RdBu_r", vmin=-limit, vmax=limit)
            axes[row + 1, column].set_title("estimate - truth", fontsize=8)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
        if not axis.images:
            axis.set_axis_off()
    figure.suptitle(f"{image}: reconstructions after 500 photons (seed 0; baselines at their oracle constants); "
                    "difference panels on a diverging scale of +-half the display maximum", fontsize=10)
    figure.savefig(path, dpi=90)
    plt.close(figure)


def sweep_figure(image: str, sweeps: dict, data_driven: dict, learned: dict, path: Path) -> None:
    names = list(sweeps)
    columns = 5
    rows = -(-len(names) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 3.0 * rows), constrained_layout=True,
                                squeeze=False, sharey=True)
    for axis, name in zip(axes.flat, names):
        values, errors = sweeps[name]["values"], np.array(sweeps[name]["mean"])[:, -1]
        axis.semilogx(values, errors, "o-", color="#3f9a5b", lw=2, ms=4, label=name)
        best = int(np.argmin(errors))
        axis.plot(values[best], errors[best], "o", color="black", ms=7)
        for (arm, entry), color in zip(learned.items(), LEARNED_COLORS):
            axis.axhline(entry["mean"][-1], color=color, lw=1, ls="--")
        for label, entry in data_driven.items():
            axis.axhline(entry["mean"][-1], color="#b8a020", lw=1.2, ls=":")
        axis.set_title(f"{name}: best {errors[best]:.3f}", fontsize=9)
        axis.set_xlabel(sweeps[name]["field"], fontsize=8)
    for axis in list(axes.flat)[len(names):]:
        axis.set_axis_off()
    handles = [plt.Line2D([], [], color=color, ls="--", label=f"{arm}: {entry['mean'][-1]:.3f}")
               for (arm, entry), color in zip(learned.items(), LEARNED_COLORS)]
    handles += [plt.Line2D([], [], color="#b8a020", ls=":", label=f"{label}: {entry['mean'][-1]:.3f}")
                for label, entry in data_driven.items()]
    figure.legend(handles=handles, loc="lower right", fontsize=8)
    axes[0, 0].set_ylabel("error at 500 photons, mean of seeds")
    figure.suptitle(f"{image}: baseline constants swept against the true image (oracle), learned arms dashed")
    figure.savefig(path, dpi=90)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", action="append", required=True)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--output", default="docs/pages/photon-flux/oracle")
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for image in args.image:
        config = arm_config("kde", image)
        truth = true_flux(config)
        streams = [load_or_simulate(truth, config.stream, seed, config.stream_cache) for seed in range(args.seeds)]
        sweeps, data_driven, learned, finals = {}, {}, {}, {}
        stored = output / f"{image}.json"

        def save() -> None:
            stored.write_text(json.dumps({"counts": COUNTS, "sweeps": sweeps, "data_driven": data_driven,
                                          "learned": learned}, indent=1))

        for name, (base, field, values) in FAMILIES.items():
            start = time.perf_counter()
            means, per_seed, best_final, best_error = [], [], None, np.inf
            for value in values:
                errors, final = baseline_errors(replace(base, **{field: float(value)}), streams, truth)
                means.append(errors.mean(axis=0).tolist())
                per_seed.append(errors.tolist())
                if errors[:, -1].mean() < best_error:
                    best_error, best_final = errors[:, -1].mean(), final
            sweeps[name] = {"field": field, "values": values.tolist(), "mean": means, "per_seed": per_seed}
            finals[f"{name} (oracle)"] = (best_final, relative_squared_error(best_final, truth))
            best = int(np.argmin(np.array(means)[:, -1]))
            print(f"{image} | {name}: best {field} {values[best]:.4g}, errors at {COUNTS}: "
                  + ", ".join(f"{e:.3f}" for e in means[best]) + f" ({time.perf_counter() - start:.0f} s)", flush=True)
            save()
        for name, config_ in DATA_DRIVEN.items():
            errors, final = baseline_errors(config_, streams, truth)
            data_driven[name] = {"mean": errors.mean(axis=0).tolist(), "per_seed": errors.tolist()}
            finals[name] = (final, relative_squared_error(final, truth))
            print(f"{image} | {name}: errors at {COUNTS}: " + ", ".join(f"{e:.3f}" for e in errors.mean(axis=0)),
                  flush=True)
            save()
        for arm in LEARNED_ARMS:
            start = time.perf_counter()
            errors, final = learned_errors(arm, image, streams, truth)
            learned[arm] = {"mean": errors.mean(axis=0).tolist(), "per_seed": errors.tolist(),
                            "standard_error": (errors.std(axis=0, ddof=1) / np.sqrt(len(streams))).tolist()}
            finals[arm] = (final, relative_squared_error(final, truth))
            print(f"{image} | {arm}: errors at {COUNTS}: " + ", ".join(f"{e:.3f}" for e in errors.mean(axis=0))
                  + f" ({time.perf_counter() - start:.0f} s)", flush=True)
            save()
        sweep_figure(image, sweeps, data_driven, learned, output / f"{image}-sweep.png")
        final_figure(image, truth, finals, output / f"{image}-final.png")
        print(f"wrote {output / (image + '-final.png')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
