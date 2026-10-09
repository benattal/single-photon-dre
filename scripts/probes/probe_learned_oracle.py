"""Oracle-tuned feature grid: its settings swept against the true image, on real images.

Usage:

    python scripts/probes/probe_learned_oracle.py --image kodim05 [--seeds 8] \
        [--output docs/pages/photon-flux/oracle]

The counterpart of ``probe_baseline_oracle.py`` for the learned arms (user
direction: "remember that DRE can be tuned as well"). Around the preset
grid arm (DRE a = 1, one photon per Adam step), one setting at a time is
varied: the rates of the grid and decoder together, reference samples per
step, the finest grid level (levels chosen to keep a per-level scale near
1.5 from 16), EMA, and the decay horizon; NCE nu = 16 runs at the preset and
with 1024 references. Each configuration is scored at 100, 300 and 500
photons on the same cached streams as the baseline oracle. Writes
``<image>-learned.json`` and ``<image>-learned.png`` (error at 500 photons
per configuration, with the oracle baselines' best errors if
``<image>.json`` from the baseline oracle exists). Needs a GPU and
tiny-cuda-nn; runs one fit at a time.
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

from src.apps.photon_flux.config import GridFieldMethod  # noqa: E402
from src.apps.photon_flux.evaluation import relative_squared_error  # noqa: E402
from src.apps.photon_flux.experiment import true_flux  # noqa: E402
from src.apps.photon_flux.field_fitting import rasterize_field  # noqa: E402
from src.apps.photon_flux.grid_field import fit_grid_field  # noqa: E402
from src.apps.photon_flux.photons import load_or_simulate  # noqa: E402
from src.apps.photon_flux.presets import ARMS, arm_config  # noqa: E402
from src.core.utils.randomness import RandomDomains  # noqa: E402

COUNTS = (100, 300, 500)


def _rates(method: GridFieldMethod, factor: float) -> GridFieldMethod:
    return replace(method, grid=replace(method.grid, grid_lr=method.grid.grid_lr * factor,
                                        decoder_lr=method.grid.decoder_lr * factor))


def _finest(method: GridFieldMethod, finest: int) -> GridFieldMethod:
    levels = 1 + max(1, round(math.log(finest / method.grid.base_resolution) / math.log(1.5)))
    return replace(method, grid=replace(method.grid, finest_resolution=finest, levels=levels))


def _references(method: GridFieldMethod, count: int) -> GridFieldMethod:
    return replace(method, objective=replace(method.objective, minimum_reference_samples=count))


def _training(method: GridFieldMethod, **fields) -> GridFieldMethod:
    return replace(method, training=replace(method.training, **fields))


def configurations() -> dict[str, GridFieldMethod]:
    dre, nce = ARMS["grid-dre-a1"][0], ARMS["grid-nce-nu16"][0]
    sweep = {"DRE a=1, preset": dre}
    sweep.update({f"DRE, rates x{factor:g}": _rates(dre, factor) for factor in (0.25, 0.5, 2.0, 4.0)})
    sweep.update({f"DRE, {count} references": _references(dre, count) for count in (256, 1024, 4096)})
    sweep.update({f"DRE, finest level {finest}": _finest(dre, finest) for finest in (64, 128, 512)})
    sweep.update({f"DRE, EMA {decay:g}": _training(dre, ema_decay=decay) for decay in (0.9, 0.99)})
    sweep.update({f"DRE, decay horizon {horizon:g}": _training(dre, lr_decay_batches=horizon) for horizon in (10.0, 200.0)})
    sweep["NCE nu=16, preset"] = nce
    sweep["NCE nu=16, 1024 references"] = _references(nce, 1024)
    return sweep


def errors_for(method: GridFieldMethod, streams, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    errors, final = np.zeros((len(streams), len(COUNTS))), None
    for seed, stream in enumerate(streams):
        outcome, field = fit_grid_field(method, stream, COUNTS, RandomDomains(seed))
        for column, count in enumerate(COUNTS):
            image = rasterize_field(field, outcome.snapshots[count], truth.shape[0], 1)
            errors[seed, column] = relative_squared_error(image, truth)
            if seed == 0 and count == COUNTS[-1]:
                final = image
    return errors, final


def figure(image: str, results: dict, baselines: dict | None, path: Path) -> None:
    labels = list(results)
    means = np.array([results[label]["mean"][-1] for label in labels])
    errors = np.array([results[label]["standard_error"][-1] for label in labels])
    figure_, axis = plt.subplots(figsize=(11, 0.32 * len(labels) + 2.2), constrained_layout=True)
    positions = np.arange(len(labels))[::-1]
    axis.barh(positions, means, xerr=errors, color="#2a78d6", height=0.6)
    axis.set_yticks(positions)
    axis.set_yticklabels(labels, fontsize=8)
    if baselines:
        for (name, value), color in zip(baselines.items(), ("#111111", "#d6702a", "#3f9a5b", "#c04ba8")):
            axis.axvline(value, color=color, ls="--", lw=1.2, label=f"{name}: {value:.3f}")
        axis.legend(fontsize=8, loc="lower right")
    axis.set_xlim(min(means.min(), *(baselines or {0: means.min()}).values()) * 0.9, means.max() * 1.05)
    axis.set_xlabel("relative squared error at 500 photons (mean over seeds, standard error bars)")
    axis.set_title(f"{image}: feature grid settings swept against the true image")
    figure_.savefig(path, dpi=100)
    plt.close(figure_)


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
        results, finals = {}, {}
        for label, method in configurations().items():
            start = time.perf_counter()
            errors, final = errors_for(method, streams, truth)
            results[label] = {"mean": errors.mean(axis=0).tolist(), "per_seed": errors.tolist(),
                              "standard_error": (errors.std(axis=0, ddof=1) / math.sqrt(len(streams))).tolist()}
            np.save(output / f"{image}-learned-{label.replace(' ', '_').replace(',', '').replace('=', '')}.npy",
                    final.astype(np.float32))
            print(f"{image} | {label}: errors at {COUNTS}: "
                  + ", ".join(f"{e:.3f}" for e in errors.mean(axis=0))
                  + f" ({time.perf_counter() - start:.0f} s)", flush=True)
            (output / f"{image}-learned.json").write_text(json.dumps({"counts": COUNTS, "results": results}, indent=1))
        baselines = None
        stored = output / f"{image}.json"
        if stored.is_file():
            data = json.loads(stored.read_text())
            baselines = {f"best oracle {name}": min(np.array(entry["mean"])[:, -1])
                         for name, entry in data["sweeps"].items() if name in ("kde", "kde-adaptive", "ppm")}
            baselines.update({name: entry["mean"][-1] for name, entry in data.get("data_driven", {}).items()})
        figure(image, results, baselines, output / f"{image}-learned.png")
        print(f"wrote {output / (image + '-learned.png')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
