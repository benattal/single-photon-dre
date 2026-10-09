"""Capacity reference of the deep prior: the network fitted to the true image by least squares.

Usage:

    python scripts/probes/probe_prior_capacity.py --image kodim05 --image kodim23 [--arm prior-dre-a1-r512] \
        [--output docs/pages/photon-flux/convergence-prior]

Two fits per image, from the arm's random initialization, with the exact
target (the relative squared error of the full output image against the
true image, upsampled to the evaluation resolution as the field is read):

- ``generous``: 3000 Adam steps at the arm's network rate with a cosine
  decay, the representation's capacity;
- ``online schedule``: the convergence strip's step count (500,000 photons
  in batches of ``--batch``) and its rate decay ``(1 + b / lr_decay_batches)
  ** -lr_decay_exponent``, the same optimizer path with the noise removed.

If the online-schedule fit reaches far below the strip's error at 500,000
photons, photon noise (not the schedule or the capacity) limits the strip;
if it stalls near that error, the schedule does. Writes
``<image>-capacity.json`` and prints the error every tenth of each fit.
Needs a GPU.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as functional  # noqa: E402

from src.apps.photon_flux.config import DeepPriorMethod  # noqa: E402
from src.apps.photon_flux.deep_prior import DeepPriorField  # noqa: E402
from src.apps.photon_flux.evaluation import relative_squared_error  # noqa: E402
from src.apps.photon_flux.experiment import true_flux  # noqa: E402
from src.apps.photon_flux.field_fitting import rasterize_field  # noqa: E402
from src.apps.photon_flux.presets import ARMS, arm_config  # noqa: E402


def fit(method: DeepPriorMethod, truth: np.ndarray, steps: int, rate: callable, label: str) -> list[tuple[int, float]]:
    """Least squares of the output image against ``truth``; returns (step, error) readings."""
    field = DeepPriorField(method.prior, seed=0)
    target = torch.as_tensor(truth, dtype=torch.float32, device=field.device)
    with torch.no_grad():
        field.log_scale.fill_(math.log(float(truth.mean())))
    optimizer = torch.optim.Adam(field.parameter_groups(), betas=method.training.adam_betas,
                                 eps=method.training.adam_epsilon)
    base = [group["lr"] for group in optimizer.param_groups]
    readings, started = [], time.perf_counter()
    for step in range(steps + 1):
        if step % max(1, steps // 10) == 0 or step == steps:
            error = relative_squared_error(rasterize_field(field, field.state(), truth.shape[0], 1), truth)
            readings.append((step, error))
            print(f"  {label} step {step}: {error:.4f} ({time.perf_counter() - started:.0f} s)", flush=True)
        if step == steps:
            break
        for group, lr in zip(optimizer.param_groups, base):
            group["lr"] = lr * rate(step)
        optimizer.zero_grad(set_to_none=True)
        output = functional.interpolate(field.image(), size=truth.shape, mode="bilinear", align_corners=False)[0, 0]
        flux = torch.exp(field.log_scale) * functional.softplus(output) / math.log(2.0)
        loss = ((flux - target) ** 2).mean() / (target ** 2).mean()
        loss.backward()
        optimizer.step()
    return readings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", action="append", required=True)
    parser.add_argument("--arm", default="prior-dre-a1-r512")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--photons", type=int, default=500_000)
    parser.add_argument("--output", default="docs/pages/photon-flux/convergence-prior")
    args = parser.parse_args()
    method = ARMS[args.arm][0]
    if method.prior.output_activation != "softplus":
        raise ValueError("the probe decodes the softplus output")
    training = method.training
    online = args.photons // args.batch
    for image in args.image:
        truth = true_flux(arm_config("kde", image))
        print(f"{image}:", flush=True)
        results = {
            "generous": fit(method, truth, 3000, lambda step: 0.5 * (1.0 + math.cos(math.pi * step / 3000)), "generous"),
            "online schedule": fit(method, truth, online,
                                   lambda step: (1.0 + step / training.lr_decay_batches) ** -training.lr_decay_exponent,
                                   "online schedule"),
        }
        Path(args.output).mkdir(parents=True, exist_ok=True)
        (Path(args.output) / f"{image}-capacity.json").write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
