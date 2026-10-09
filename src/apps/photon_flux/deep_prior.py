"""The deep image prior: a convolutional generator from a fixed random input to the flux image.

An encoder-decoder with skip connections (Ulyanov, Vedaldi and Lempitsky's
"skip" architecture, reduced) maps a fixed random input tensor ``z`` of
``input_channels x resolution x resolution`` to one output channel ``o``.
The field at a point ``x`` of the unit square is the bilinear interpolation
of ``o`` at ``x``, decoded to the flux with a learned log-scale ``b`` as the
other fields (``exp(b + o)`` or ``exp(b) softplus(o) / log 2``). The
network's architecture is the prior: convolutions and upsampling produce
smooth, image-like outputs before they can fit individual photons. The
objectives see the field through point evaluations; maximum likelihood also
integrates it on the fitter's quadrature grid. It is fitted online from the
first photon by ``field_fitting.FieldFitter``.

Normalization layers compute their statistics from the single image at
every forward pass and keep no running statistics, so the output depends
only on the weights and the fixed input.

The initialization is random (the ``prior`` domain draws the input and the
weights) or meta-learned: ``meta_train`` runs Reptile over online fits on
training photographs (never the evaluation images) and writes the weights
and the fixed input, stamped with the architecture, for
``DeepPriorConfig.initialization``. The log-scale is not meta-learned; every
stream sets it from its own second photon.

Devices: the network, input and log-scale live on the GPU in float32;
values return to the host in float64. Convolutions run in full float32:
constructing a field turns off cuDNN's TF32 mode for the process (PyTorch
enables it by default on Ampere GPUs, which keeps 10 mantissa bits), the
convolutional counterpart of the fp32 tiny-cuda-nn build. Random domain:
``prior`` (the input tensor and the network's initial weights).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as functional

import json
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

from src.apps.photon_flux.config import DeepPriorConfig, DeepPriorMethod, PriorMetaConfig, StreamConfig
from src.apps.photon_flux.data import random_flux_crop
from src.apps.photon_flux.field_fitting import FieldFitter, FieldOutcome, log_flux
from src.apps.photon_flux.photons import PhotonStream, simulate_stream
from src.core.utils.randomness import RandomDomains

# The configuration fields a stored initialization must match.
ARCHITECTURE = ("resolution", "input_channels", "channels", "levels", "skip_channels", "input_scale")
INITIALIZATION_FORMAT = 1


def _block(inputs: int, outputs: int, kernel: int, stride: int = 1) -> torch.nn.Sequential:
    return torch.nn.Sequential(
        torch.nn.Conv2d(inputs, outputs, kernel, stride=stride, padding=kernel // 2, padding_mode="reflect"),
        torch.nn.BatchNorm2d(outputs, track_running_stats=False),
        torch.nn.LeakyReLU(0.2))


class SkipNetwork(torch.nn.Module):
    """Encoder-decoder with skip connections: ``levels`` halvings and bilinear upsamplings."""

    def __init__(self, config: DeepPriorConfig) -> None:
        super().__init__()
        width, skip = config.channels, config.skip_channels
        sources = [config.input_channels] + [width] * (config.levels - 1)
        self.down = torch.nn.ModuleList(
            torch.nn.Sequential(_block(source, width, 3, stride=2), _block(width, width, 3)) for source in sources)
        self.skip = torch.nn.ModuleList(_block(source, skip, 1) for source in sources)
        self.up = torch.nn.ModuleList(
            torch.nn.Sequential(torch.nn.BatchNorm2d(width + skip, track_running_stats=False),
                                _block(width + skip, width, 3), _block(width, width, 1))
            for _ in sources)
        self.out = torch.nn.Conv2d(width, 1, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        skips, hidden = [], inputs
        for down, skip in zip(self.down, self.skip):
            skips.append(skip(hidden))
            hidden = down(hidden)
        for level in reversed(range(len(self.up))):
            hidden = functional.interpolate(hidden, size=skips[level].shape[-2:], mode="bilinear", align_corners=False)
            hidden = self.up[level](torch.cat([hidden, skips[level]], dim=1))
        return self.out(hidden)


class DeepPriorField:
    """A deep image prior decoded to the flux, with a learned log-scale."""

    def __init__(self, config: DeepPriorConfig, seed: int, device: str = "cuda") -> None:
        self.config, self.device = config, torch.device(device)
        torch.backends.cudnn.allow_tf32 = False
        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            torch.manual_seed(seed)
            self.network = SkipNetwork(config).to(self.device)
            self.input = config.input_scale * torch.rand(
                1, config.input_channels, config.resolution, config.resolution, device=self.device)
        if config.initialization:
            self.load_initialization(config.initialization)
        self.network.train()
        self.log_scale = torch.zeros((), device=self.device, requires_grad=True)

    def parameters(self) -> list[torch.Tensor]:
        return [*self.network.parameters(), self.log_scale]

    def parameter_groups(self) -> list[dict]:
        return [{"params": list(self.network.parameters()), "lr": self.config.network_lr},
                {"params": [self.log_scale], "lr": self.config.scale_lr}]

    def image(self) -> torch.Tensor:
        """The network output ``o``, ``(1, 1, resolution, resolution)``, rows along y."""
        return self.network(self.input)

    def log_values(self, points: np.ndarray) -> torch.Tensor:
        """Log-flux at ``(P, 2)`` points of the unit square, host float64."""
        grid = (2.0 * torch.as_tensor(points, dtype=torch.float32, device=self.device) - 1.0).reshape(1, -1, 1, 2)
        output = functional.grid_sample(self.image(), grid, mode="bilinear", padding_mode="border",
                                        align_corners=False)[0, 0, :, 0]
        return log_flux(output, self.log_scale, self.config.output_activation)

    def values(self, points: np.ndarray) -> torch.Tensor:
        return torch.exp(self.log_values(points))

    def state(self) -> list[torch.Tensor]:
        return [parameter.detach().clone() for parameter in self.parameters()]

    def load(self, state: list[torch.Tensor]) -> None:
        with torch.no_grad():
            for parameter, value in zip(self.parameters(), state):
                parameter.copy_(value)

    def load_initialization(self, path: str) -> None:
        """Replace the network weights and the fixed input with a stored initialization.

        Raises ``ValueError`` when the file's format or stamped architecture
        differs from this field's configuration.
        """
        stored = torch.load(path, map_location=self.device, weights_only=True)
        architecture = {name: getattr(self.config, name) for name in ARCHITECTURE}
        if stored.get("format") != INITIALIZATION_FORMAT or stored.get("architecture") != architecture:
            raise ValueError(f"{path} stores architecture {stored.get('architecture')}, not {architecture}")
        self.network.load_state_dict(stored["network"])
        with torch.no_grad():
            self.input.copy_(stored["input"])

    def save_initialization(self, path: str | Path, provenance: dict) -> None:
        """Write the network weights and the fixed input, stamped with the architecture."""
        torch.save({"format": INITIALIZATION_FORMAT,
                    "architecture": {name: getattr(self.config, name) for name in ARCHITECTURE},
                    "network": self.network.state_dict(), "input": self.input, "provenance": provenance}, path)


def fit_deep_prior(method: DeepPriorMethod, stream: PhotonStream, checkpoints: tuple[int, ...],
                   domains: RandomDomains, score: bool = False) -> tuple[FieldOutcome, DeepPriorField]:
    """Run the deep-prior workflow on one stream; returns the outcome and the field."""
    field = DeepPriorField(method.prior, int(domains.stream("prior").integers(2 ** 31)))
    fitter = FieldFitter(method.objective, method.training, field, stream, checkpoints, domains, score)
    return fitter.run(), field


def meta_train(meta: PriorMetaConfig, photographs: list[np.ndarray], output: str | Path,
               validate: Callable[[DeepPriorMethod], dict[str, float]]) -> list[dict]:
    """Reptile over online fits: returns the validation log; writes initializations under ``output``.

    Each iteration draws a photograph, a random crop and a stream of
    ``meta.photons`` photons (the photograph, the crop and the stream's
    seed come from domain ``meta`` of ``meta.seed``; the stream and its
    fit's references from the drawn seed's domains), runs ``FieldFitter``
    from the current initialization with
    ``meta.method`` (unbiased weighting, the method's own objective and
    rates), and moves the initialization's network weights toward the
    fitted weights by ``meta.meta_rate * (1 - iteration / iterations)``. The
    stored input is the first draw; with ``meta.redraw_input`` every inner
    fit runs on a fresh input (seeded from domain ``meta``). Every ``meta.validation_every``
    iterations (and before the first) the current initialization is saved
    as ``initialization-<iteration>.pt`` and ``validate`` scores it with a
    method whose ``initialization`` names that file (it should use only
    tuning images); ``initialization.pt`` is the last one.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = RandomDomains(meta.seed).stream("meta")
    field = DeepPriorField(meta.method.prior, int(rng.integers(2 ** 31)))
    initial = [parameter.detach().clone() for parameter in field.network.parameters()]
    stored_input = field.input.clone()
    resolution = meta.method.prior.resolution
    stream_config = StreamConfig(image="training", resolution=resolution, final_count=meta.photons,
                                 checkpoints=(meta.photons,))
    provenance = {"meta": json.loads(json.dumps(asdict(meta))), "photographs": len(photographs)}
    log, started = [], time.perf_counter()
    for iteration in range(meta.iterations + 1):
        if iteration % meta.validation_every == 0 or iteration == meta.iterations:
            with torch.no_grad():
                for parameter, value in zip(field.network.parameters(), initial):
                    parameter.copy_(value)
                field.input.copy_(stored_input)
            path = output / f"initialization-{iteration}.pt"
            field.save_initialization(path, {**provenance, "iteration": iteration})
            scores = validate(replace(meta.method, prior=replace(meta.method.prior, initialization=str(path))))
            log.append({"iteration": iteration, "seconds": time.perf_counter() - started, **scores})
            print(json.dumps(log[-1]), flush=True)
            (output / "log.json").write_text(json.dumps(log, indent=2) + "\n")
        if iteration == meta.iterations:
            break
        photograph = photographs[int(rng.integers(len(photographs)))]
        flux = random_flux_crop(photograph, meta.crop, resolution, rng)
        domains = RandomDomains(int(rng.integers(2 ** 31)))
        stream = simulate_stream(flux, stream_config, domains)
        with torch.no_grad():
            for parameter, value in zip(field.network.parameters(), initial):
                parameter.copy_(value)
            field.log_scale.zero_()
            if meta.redraw_input:
                generator = torch.Generator(device=field.device).manual_seed(int(rng.integers(2 ** 31)))
                field.input.copy_(meta.method.prior.input_scale * torch.rand(
                    field.input.shape, generator=generator, device=field.device))
        FieldFitter(meta.method.objective, meta.method.training, field, stream, (meta.photons,), domains).run()
        rate = meta.meta_rate * (1.0 - iteration / meta.iterations)
        with torch.no_grad():
            for value, parameter in zip(initial, field.network.parameters()):
                value.lerp_(parameter.detach(), rate)
    (output / "initialization.pt").write_bytes((output / f"initialization-{meta.iterations}.pt").read_bytes())
    return log
