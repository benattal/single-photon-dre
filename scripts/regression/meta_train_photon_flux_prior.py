"""Meta-learn the deep prior's initialization (Reptile) on DIV2K photographs.

Usage:

    python scripts/regression/meta_train_photon_flux_prior.py --output outputs/prior-meta/<name> \
        [--iterations 1000] [--photons 500] [--meta-rate 0.1] [--images 800]

Loads the DIV2K training photographs (``python scripts/install/download_div2k.py``)
as linear luminance at half resolution, then runs ``deep_prior.meta_train``
with the ``prior-dre-a1`` method (unbiased weighting, one photon per step).
Validation scores the online fit from each saved initialization on the
tuning images only (``TUNING_IMAGES``, the first ``--validation-streams``
cached streams each) at 100, 300 and 500 photons. Writes
``initialization-<iteration>.pt``, ``initialization.pt`` and ``log.json``
under ``--output``. Needs a GPU.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])
ROOT = Path(__file__.rsplit("/scripts/", 1)[0]).resolve()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.apps.photon_flux.config import DeepPriorMethod, PriorMetaConfig  # noqa: E402
from src.apps.photon_flux.data import load_training_luminance  # noqa: E402
from src.apps.photon_flux.deep_prior import fit_deep_prior, meta_train  # noqa: E402
from src.apps.photon_flux.evaluation import relative_squared_error  # noqa: E402
from src.apps.photon_flux.experiment import true_flux  # noqa: E402
from src.apps.photon_flux.field_fitting import rasterize_field  # noqa: E402
from src.apps.photon_flux.photons import load_or_simulate  # noqa: E402
from src.apps.photon_flux.presets import ARMS, TUNING_IMAGES, arm_config  # noqa: E402
from src.core.utils.randomness import RandomDomains  # noqa: E402

COUNTS = (100, 300, 500)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True)
    parser.add_argument("--images", type=int, default=800)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--photons", type=int, default=500)
    parser.add_argument("--meta-rate", type=float, default=0.1)
    parser.add_argument("--validation-every", type=int, default=100)
    parser.add_argument("--validation-streams", type=int, default=2)
    parser.add_argument("--arm", default="prior-dre-a1")
    parser.add_argument("--redraw-input", action="store_true",
                        help="a fresh network input for every inner fit (PriorMetaConfig.redraw_input)")
    args = parser.parse_args()
    torch.set_num_threads(4)
    method = ARMS[args.arm][0]
    assert isinstance(method, DeepPriorMethod)
    meta = PriorMetaConfig(method=method, iterations=args.iterations, photons=args.photons, meta_rate=args.meta_rate,
                           validation_every=args.validation_every, validation_streams=args.validation_streams,
                           redraw_input=args.redraw_input)
    folder = ROOT / "data" / "resources" / "div2k" / "DIV2K_train_HR"
    started = time.perf_counter()
    photographs = [load_training_luminance(path, meta.reduction) for path in sorted(folder.glob("*.png"))[:args.images]]
    photographs = [image for image in photographs if min(image.shape) >= meta.crop]
    print(f"{len(photographs)} photographs loaded in {time.perf_counter() - started:.0f} s", flush=True)

    tuning = {}
    for image in TUNING_IMAGES:
        config = arm_config(args.arm, image)
        truth = true_flux(config)
        tuning[image] = (config, truth, [load_or_simulate(truth, config.stream, seed, config.stream_cache)
                                         for seed in range(meta.validation_streams)])

    def validate(candidate: DeepPriorMethod) -> dict[str, float]:
        scores = {}
        for image, (config, truth, streams) in tuning.items():
            errors = []
            for seed, stream in enumerate(streams):
                outcome, field = fit_deep_prior(candidate, stream, COUNTS, RandomDomains(seed))
                errors.append([relative_squared_error(
                    rasterize_field(field, outcome.snapshots[count], config.stream.resolution,
                                    config.evaluation.supersample), truth) for count in COUNTS])
            for count, error in zip(COUNTS, np.mean(errors, axis=0)):
                scores[f"{image}@{count}"] = float(error)
        return scores

    meta_train(meta, photographs, args.output, validate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
