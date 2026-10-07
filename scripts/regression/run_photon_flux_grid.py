"""Run the main comparison: arms x evaluation images x expected counts.

Usage:

    python scripts/regression/run_photon_flux_grid.py --output-root outputs/grid \
        [--arm base --arm kde ...] [--image kodim02 ...] [--count 500 ...] \
        [--replicates 64] [--reduced-replicates 16] [--workers 24]

Each experiment is the preset ``flux-<image>-n<count>-<arm>`` (with the
constants in ``SELECTED``) and writes its run directory under
``<output-root>/<arm>/``. An experiment whose ``metrics.json`` already exists
there is skipped, so an interrupted grid resumes. The sampler and
ground-truth arms, which cost about a minute per replicate, run
``--reduced-replicates`` replicates (the first seeds of the others).
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])

from src.apps.photon_flux.config import GroundTruthMethod, MeshSamplerMethod  # noqa: E402
from src.apps.photon_flux.experiment import run_experiment  # noqa: E402
from src.apps.photon_flux.presets import ARMS, COUNTS, EVALUATION_IMAGES, PHOTON_FLUX_PRESETS  # noqa: E402

REDUCED_ARM_TYPES = (MeshSamplerMethod, GroundTruthMethod)


def completed(root: Path, name: str) -> bool:
    return any((run / "metrics.json").is_file() for run in root.glob(f"{name}_*"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--arm", action="append")
    parser.add_argument("--image", action="append")
    parser.add_argument("--count", action="append", type=int)
    parser.add_argument("--replicates", type=int, default=64)
    parser.add_argument("--reduced-replicates", type=int, default=16)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    for arm in args.arm or list(ARMS):
        for count in args.count or list(COUNTS):
            for image in args.image or list(EVALUATION_IMAGES):
                name = f"flux-{image}-n{count}-{arm}"
                root = Path(args.output_root) / arm
                if completed(root, name):
                    continue
                _, config = PHOTON_FLUX_PRESETS[name]
                reduced = isinstance(config.method, REDUCED_ARM_TYPES)
                config = replace(config, output_root=str(root), workers=args.workers,
                                 replicates=args.reduced_replicates if reduced else args.replicates)
                start = time.perf_counter()
                run_experiment(config)
                print(f"  ({time.perf_counter() - start:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
