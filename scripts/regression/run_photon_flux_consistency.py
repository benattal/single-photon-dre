"""Fixed-KDE consistency curves on the evaluation images (for photon efficiency).

Usage:

    python scripts/regression/run_photon_flux_consistency.py --output-root outputs/consistency \
        --bandwidth-scale H0 [--count 100 --count 300 ...] [--replicates 8] [--workers 24]

For every evaluation image and photon count, runs the fixed KDE with the
given constant ``h0`` (the bandwidth ``h0 * N ** (-1/6)`` shrinks with the
count, so one constant serves the whole curve). Long streams use few,
long periods, which the KDE does not see. Writes one run directory per
image and count under ``<output-root>/kde/``.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])

from src.apps.photon_flux.config import BaselineConfig, BaselineMethod  # noqa: E402
from src.apps.photon_flux.experiment import run_experiment  # noqa: E402
from src.apps.photon_flux.presets import EVALUATION_IMAGES, arm_config  # noqa: E402

COUNTS = (100, 200, 500, 1_000, 3_000, 10_000, 30_000, 100_000)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--bandwidth-scale", type=float, required=True)
    parser.add_argument("--count", action="append", type=int)
    parser.add_argument("--image", action="append")
    parser.add_argument("--replicates", type=int, default=8)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    root = Path(args.output_root) / "kde"
    for count in args.count or list(COUNTS):
        for image in args.image or list(EVALUATION_IMAGES):
            name = f"flux-{image}-n{count}-kde"
            if any((run / "metrics.json").is_file() for run in root.glob(f"{name}_*")):
                continue
            config = arm_config("kde", image, count, replicates=args.replicates, workers=args.workers,
                                output_root=str(root))
            config = replace(
                config, experiment_name=name,
                stream=replace(config.stream, period_center_count=max(4.0, count / 40.0)),
                method=BaselineMethod(BaselineConfig(name="kde", bandwidth_scale=args.bandwidth_scale)),
                evaluation=replace(config.evaluation, saved_reconstructions=0))
            run_experiment(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
