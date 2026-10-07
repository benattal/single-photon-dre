"""Score the main comparison: errors per arm and count, paired differences, photon efficiency.

Usage:

    python scripts/scoring/score_photon_flux.py --grid outputs/grid \
        [--reference base] --output outputs/grid/summary.json

For every arm and expected count it reports the relative squared error at
each pyramid level, averaged over the evaluation images (each image's mean
over its replicates); the mean paired difference against ``--reference``
over the streams both arms share, with a standard error clustered by image;
the bias and variance split; and, at an expected count of 500, the photon
efficiency: the count at which the fixed KDE on the same image reaches the
arm's error, interpolated log-log on its curve over 100, 200 and 500
photons (``<100`` or ``>500`` outside it), divided by 500.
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


def load_runs(root: Path) -> dict[tuple[str, str], dict]:
    """The newest metrics of every (arm, image) under a grid root."""
    runs: dict[tuple[str, str], tuple[str, dict]] = {}
    for metrics_path in sorted(root.glob("*/flux-*/metrics.json")):
        run = metrics_path.parent.name
        _, image, arm = run.rsplit("_", 2)[0].split("-", 2)
        key = (arm, image)
        if key not in runs or run > runs[key][0]:
            runs[key] = (run, json.loads(metrics_path.read_text()))
    return {key: value[1] for key, value in runs.items()}


def image_error(metrics: dict, count: int, level: str) -> float | None:
    """Mean over replicates of one image's error at a checkpoint and pyramid level."""
    values = [r["errors"][str(count)][level] for r in metrics["replicates"] if str(count) in r["errors"]]
    return float(np.mean(values)) if values else None


def kde_curves(runs: dict[tuple[str, str], dict]) -> dict[str, list[tuple[float, float]]]:
    """Per image, (photon count, mean full-resolution error) of the fixed KDE arm."""
    curves = {}
    for (arm, image), metrics in runs.items():
        if arm == "kde":
            counts = sorted(int(c) for c in metrics["replicates"][0]["errors"])
            curves[image] = [(float(c), image_error(metrics, c, "512")) for c in counts]
    return curves


def photons_to_reach(curve: list[tuple[float, float]], error: float) -> float:
    """Interpolated count; 0 below the curve's first count, inf beyond its last."""
    counts = np.array([c for c, _ in curve])
    errors = np.array([e for _, e in curve])
    if error >= errors[0]:
        return 0.0
    if error <= errors.min():
        return math.inf
    k = int(np.flatnonzero(errors <= error)[0])
    t = (math.log(errors[k - 1]) - math.log(error)) / (math.log(errors[k - 1]) - math.log(errors[k]))
    return float(math.exp(math.log(counts[k - 1]) + t * (math.log(counts[k]) - math.log(counts[k - 1]))))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grid", required=True)
    parser.add_argument("--reference", default="base")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    runs = load_runs(Path(args.grid))
    curves = kde_curves(runs)
    arms = sorted({arm for arm, _ in runs})
    counts = sorted({int(c) for metrics in runs.values() for c in metrics["replicates"][0]["errors"]})
    summary = {}
    for arm in arms:
        images = sorted(image for a, image in runs if a == arm)
        for count in counts:
            present = [image for image in images if image_error(runs[(arm, image)], count, "512") is not None]
            if not present:
                continue
            entry: dict = {"images": len(present)}
            for level in LEVELS:
                per_image = [image_error(runs[(arm, image)], count, level) for image in present]
                entry[f"error_{level}"] = {
                    "mean": float(np.mean(per_image)),
                    "standard_error": float(np.std(per_image, ddof=1) / math.sqrt(len(per_image)))
                    if len(per_image) > 1 else float("nan")}
            entry["replicates"] = int(np.mean([len(runs[(arm, image)]["replicates"]) for image in present]))
            if count == max(counts):
                for key in ("relative_squared_bias", "relative_variance"):
                    entry[key] = float(np.mean([runs[(arm, image)]["summary"][key] for image in present]))
            differences = []
            for image in present:
                reference = runs.get((args.reference, image))
                if reference is None:
                    continue
                by_seed = {r["replicate"]: r["errors"][str(count)]["512"] for r in reference["replicates"]
                           if str(count) in r["errors"]}
                paired = [r["errors"][str(count)]["512"] - by_seed[r["replicate"]]
                          for r in runs[(arm, image)]["replicates"]
                          if r["replicate"] in by_seed and str(count) in r["errors"]]
                if paired:
                    differences.append(np.mean(paired))
            if len(differences) > 1:
                entry["paired_difference_512"] = {
                    "mean": float(np.mean(differences)),
                    "standard_error": float(np.std(differences, ddof=1) / math.sqrt(len(differences)))}
            if count == max(counts) and curves:
                ratios = [photons_to_reach(curves[image], image_error(runs[(arm, image)], count, "512")) / count
                          for image in present if image in curves]
                entry["photon_efficiency"] = {
                    "median": float(np.median(ratios)) if ratios else float("nan"),
                    "images_below_first": int(sum(r == 0.0 for r in ratios)),
                    "images_above_last": int(sum(not math.isfinite(r) for r in ratios))}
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
              + f" | {entry.get('relative_squared_bias', float('nan')):.4f} | {entry.get('relative_variance', float('nan')):.4f} | {efficiency:.2f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
