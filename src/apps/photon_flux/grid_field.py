"""The feature grid: multiresolution grid features over the square, decoded to the flux.

The flux at a point ``x`` of the unit square is

    F(x) = exp(b + g(enc(x))),

``enc`` a tiny-cuda-nn multiresolution grid encoding (hash or dense, bilinear
within each level), ``g`` a tiny-cuda-nn MLP without biases (fp32
CutlassMLP, LeakyReLU, as the reference repository's 2D caches), and ``b`` a
learned log-scale. The grid starts near zero, so the initial field is the
constant ``exp(b)``. It is fitted from the first photon by
``field_fitting.FieldFitter``.

Devices: the grid, decoder and log-scale live on the GPU in float32; field
values return to the host in float64 for the objective. Random domain:
``grid`` (the tiny-cuda-nn seed).
"""

from __future__ import annotations

import numpy as np
import torch

from src.apps.photon_flux.config import GridConfig, GridFieldMethod
from src.apps.photon_flux.field_fitting import FieldFitter, FieldOutcome, log_flux
from src.apps.photon_flux.photons import PhotonStream
from src.core.utils.randomness import RandomDomains


class GridField:
    """A tiny-cuda-nn grid encoding and MLP decoding to the log-flux, with a learned log-scale."""

    def __init__(self, config: GridConfig, seed: int, device: str = "cuda") -> None:
        import tinycudann as tcnn

        self.config, self.device = config, torch.device(device)
        self.encoding = tcnn.Encoding(
            n_input_dims=2, seed=seed,
            encoding_config={"otype": config.encoding, "n_levels": config.levels,
                             "n_features_per_level": config.features_per_level,
                             "log2_hashmap_size": config.log2_hashmap_size,
                             "base_resolution": config.base_resolution,
                             "per_level_scale": config.per_level_scale, "interpolation": "Linear"})
        self.decoder = tcnn.Network(
            n_input_dims=self.encoding.n_output_dims, n_output_dims=1, seed=seed + 1,
            network_config={"otype": "CutlassMLP", "activation": "LeakyReLU", "output_activation": "None",
                            "n_neurons": config.hidden_width, "n_hidden_layers": config.hidden_layers})
        for module in (self.encoding, self.decoder):
            for parameter in module.parameters():
                parameter.data = parameter.data.float()
            module.to(self.device)
        self.log_scale = torch.zeros((), device=self.device, requires_grad=True)

    def parameters(self) -> list[torch.Tensor]:
        return [self.encoding.params, self.decoder.params, self.log_scale]

    def parameter_groups(self) -> list[dict]:
        return [{"params": [self.encoding.params], "lr": self.config.grid_lr},
                {"params": [self.decoder.params], "lr": self.config.decoder_lr},
                {"params": [self.log_scale], "lr": self.config.scale_lr}]

    def log_values(self, points: np.ndarray) -> torch.Tensor:
        """Log-flux at ``(P, 2)`` points of the unit square, host float64."""
        inputs = torch.as_tensor(points, dtype=torch.float32, device=self.device)
        return log_flux(self.decoder(self.encoding(inputs)).float()[:, 0], self.log_scale,
                        self.config.output_activation)

    def values(self, points: np.ndarray) -> torch.Tensor:
        return torch.exp(self.log_values(points))

    def state(self) -> list[torch.Tensor]:
        return [parameter.detach().clone() for parameter in self.parameters()]

    def load(self, state: list[torch.Tensor]) -> None:
        with torch.no_grad():
            for parameter, value in zip(self.parameters(), state):
                parameter.copy_(value)


def fit_grid_field(method: GridFieldMethod, stream: PhotonStream, checkpoints: tuple[int, ...],
                   domains: RandomDomains, score: bool = False) -> tuple[FieldOutcome, GridField]:
    """Run the feature-grid workflow on one stream; returns the outcome and the field."""
    field = GridField(method.grid, int(domains.stream("grid").integers(2 ** 31)))
    fitter = FieldFitter(method.objective, method.training, field, stream, checkpoints, domains, score)
    return fitter.run(), field
