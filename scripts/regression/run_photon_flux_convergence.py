"""Convergence as the photon count grows (plan todo 14).

Usage:

    python scripts/regression/run_photon_flux_convergence.py --output-root outputs/convergence \
        [--arm base --arm kde ...] [--image kodim02 ...] [--final-count 100000] \
        [--batch-photons 100] [--replicates 4] [--workers 28]

Each replicate is one stream of ``--final-count`` photons scored at 100,
300, 1000, 3000, ... up to the final count. Mesh arms take batches of
``--batch-photons`` photons (so the stream has a few hundred to a thousand
steps); baselines are re-estimated at every checkpoint. The comparison
itself stays at 100 to 500 photons (the main grid); this run only checks
that every method's error keeps falling as photons arrive, toward the
ground-truth solution of its mesh for fixed meshes and toward zero for the
kernel estimates and the corner-growing arm.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])

from src.apps.photon_flux.config import MeshGradientMethod  # noqa: E402
from src.apps.photon_flux.experiment import run_experiment  # noqa: E402
from src.apps.photon_flux.presets import arm_config  # noqa: E402

ARMS = ("base", "dre-a1", "dre-a2", "nce-nu4", "nce-nu64", "colors-only", "divide-merge",
        "kde", "knn", "abramson", "progressive", "voronoi", "dtfe", "voronoi-resampled", "ground-truth")
IMAGES = ("kodim03", "kodim08", "kodim15", "kodim23")


def checkpoints(final: int) -> tuple[int, ...]:
    counts, value = [100], 300
    while value < final:
        counts.append(value)
        value = value * 10 // 3 if str(value).startswith("3") else value * 3
    return tuple(counts + [final])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--arm", action="append")
    parser.add_argument("--image", action="append")
    parser.add_argument("--final-count", type=int, default=100_000)
    parser.add_argument("--batch-photons", type=int, default=100)
    parser.add_argument("--replicates", type=int, default=4)
    parser.add_argument("--workers", type=int, default=28)
    args = parser.parse_args()
    marks = checkpoints(args.final_count)
    for arm in args.arm or list(ARMS):
        for image in args.image or list(IMAGES):
            root = Path(args.output_root) / arm
            name = f"flux-{image}-{arm}"
            if any((run / "metrics.json").is_file() for run in root.glob(f"{name}_*")):
                continue
            config = arm_config(arm, image, replicates=args.replicates, workers=args.workers,
                                output_root=str(root))
            config = replace(config, stream=replace(config.stream, final_count=args.final_count, checkpoints=marks),
                             evaluation=replace(config.evaluation, saved_reconstructions=0))
            if isinstance(config.method, MeshGradientMethod):
                config = replace(config, method=replace(
                    config.method, optimizer=replace(config.method.optimizer, batch_photons=args.batch_photons)))
            run_experiment(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
