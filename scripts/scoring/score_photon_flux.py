"""Score the main comparison: errors per arm and count, paired differences, photon efficiency.

Usage:

    python scripts/scoring/score_photon_flux.py --grid outputs/grid \
        [--consistency outputs/consistency] [--reference base] --output outputs/grid/summary.json

For every arm and expected count it reports the relative squared error at
each pyramid level, averaged over the evaluation images (each image's mean
over its replicates); the mean paired difference against ``--reference``
over the streams both arms share, with a standard error clustered by image;
the bias and variance split; and, at an expected count of 500, the photon
efficiency: the count at which the fixed-KDE consistency curve of the same
image reaches the arm's error (log-log interpolation), divided by 500.
Also prints a Markdown table of the full-resolution and 64-side errors.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])

import numpy as np  # noqa: E402

LEVELS = ("512", "256", "128", "64", "32", "16")


def load_runs(root: Path) -> dict[tuple[str, str, int], dict]:
    """The newest metrics of every (arm, image, count) under a grid root."""
    runs: dict[tuple[str, str, int], tuple[str, dict]] = {}
    for metrics_path in sorted(root.glob("*/flux-*/metrics.json")):
        run = metrics_path.parent.name
        name = run.rsplit("_", 2)[0]
        _, image, count, arm = name.split("-", 3)
        key = (arm, image, int(count[1:]))
        if key not in runs or run > runs[key][0]:
            runs[key] = (run, json.loads(metrics_path.read_text()))
    return {key: value[1] for key, value in runs.items()}


def load_consistency(root: Path | None) -> dict[str, list[tuple[float, float]]]:
    """Per image, (photon count, mean relative squared error) of the fixed-KDE curve."""
    curves: dict[str, list[tuple[float, float]]] = defaultdict(list)
    if root is None:
        return curves
    for metrics_path in sorted(root.glob("*/flux-*/metrics.json")):
        name = metrics_path.parent.name.rsplit("_", 2)[0]
        _, image, count, _ = name.split("-", 3)
        summary = json.loads(metrics_path.read_text())["summary"]
        curves[image].append((float(count[1:]), summary["error_512"]["mean"]))
    return {image: sorted(points) for image, points in curves.items()}


def photons_to_reach(curve: list[tuple[float, float]], error: float) -> float:
    counts = np.array([c for c, _ in curve])
    errors = np.array([e for _, e in curve])
    if error >= errors[0]:
        return float(counts[0]) * (errors[0] / error)
    if error <= errors[-1]:
        return math.inf
    k = int(np.flatnonzero(errors <= error)[0])
    t = (math.log(errors[k - 1]) - math.log(error)) / (math.log(errors[k - 1]) - math.log(errors[k]))
    return float(math.exp(math.log(counts[k - 1]) + t * (math.log(counts[k]) - math.log(counts[k - 1]))))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grid", required=True)
    parser.add_argument("--consistency")
    parser.add_argument("--reference", default="base")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    runs = load_runs(Path(args.grid))
    curves = load_consistency(Path(args.consistency) if args.consistency else None)
    arms = sorted({arm for arm, _, _ in runs})
    counts = sorted({count for _, _, count in runs})
    summary = {}
    for arm in arms:
        for count in counts:
            images = sorted(image for a, image, c in runs if a == arm and c == count)
            if not images:
                continue
            entry: dict = {"images": len(images)}
            for level in LEVELS:
                per_image = [np.mean([r["errors"][level] for r in runs[(arm, image, count)]["replicates"]])
                             for image in images]
                entry[f"error_{level}"] = {"mean": float(np.mean(per_image)),
                                           "standard_error": float(np.std(per_image, ddof=1) / math.sqrt(len(per_image)))
                                           if len(per_image) > 1 else float("nan")}
            entry["replicates"] = int(np.mean([len(runs[(arm, image, count)]["replicates"]) for image in images]))
            for key in ("relative_squared_bias", "relative_variance"):
                entry[key] = float(np.mean([runs[(arm, image, count)]["summary"][key] for image in images]))
            differences = []
            for image in images:
                reference = runs.get((args.reference, image, count))
                if reference is None:
                    continue
                by_seed = {r["replicate"]: r["errors"]["512"] for r in reference["replicates"]}
                paired = [r["errors"]["512"] - by_seed[r["replicate"]]
                          for r in runs[(arm, image, count)]["replicates"] if r["replicate"] in by_seed]
                if paired:
                    differences.append(np.mean(paired))
            if len(differences) > 1:
                entry["paired_difference_512"] = {
                    "mean": float(np.mean(differences)),
                    "standard_error": float(np.std(differences, ddof=1) / math.sqrt(len(differences)))}
            if count == 500 and curves:
                ratios = [photons_to_reach(curves[image], entry_error) / 500.0
                          for image in images if image in curves
                          for entry_error in [np.mean([r["errors"]["512"] for r in runs[(arm, image, count)]["replicates"]])]]
                finite = [r for r in ratios if math.isfinite(r)]
                entry["photon_efficiency"] = {"median": float(np.median(ratios)) if ratios else float("nan"),
                                              "beyond_curve": len(ratios) - len(finite)}
            summary[f"{arm}/n{count}"] = entry
    Path(args.output).write_text(json.dumps(summary, indent=2) + "\n")
    print("| arm | n | error 512 | error 64 | paired vs " + args.reference + " | bias^2 | variance | efficiency |")
    print("|---|---|---|---|---|---|---|---|")
    for key, entry in summary.items():
        arm, count = key.split("/n")
        paired = entry.get("paired_difference_512")
        efficiency = entry.get("photon_efficiency", {}).get("median", float("nan"))
        print(f"| {arm} | {count} | {entry['error_512']['mean']:.4f} ± {entry['error_512']['standard_error']:.4f} "
              f"| {entry['error_64']['mean']:.4f} | "
              + (f"{paired['mean']:+.4f} ± {paired['standard_error']:.4f}" if paired else "")
              + f" | {entry['relative_squared_bias']:.4f} | {entry['relative_variance']:.4f} | {efficiency:.2f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
