"""The Gaussian feature mixture: unstructured Gaussians with hash-grid features, decoded to the flux.

Each Gaussian ``j`` has a center ``mu_j`` (initially on a regular grid of
``grid_side x grid_side`` cell centers), a covariance ``L_j L_j^T`` with
``L_j = [[s0, 0], [rho s1, s1]]`` (log standard deviations and a
dimensionless shear; initially isotropic, ``initial_scale`` grid spacings)
and a log-magnitude ``log m_j``. Its feature is grounded in an underlying
tiny-cuda-nn hash grid ``h`` queried at its center (user direction). At a
point ``x`` the ``neighbors`` nearest centers (FAISS, exact) contribute

    s(x) = sum_j m_j exp(-|L_j^-1 (x - mu_j)|^2 / 2) h(mu_j),

an unnormalized sum, and the MLP head (no biases, fp32 CutlassMLP) comes
after that accumulation:

    F(x) = exp(b + g(s(x))).

The hash grid starts near zero, so the initial field is close to the
constant ``exp(b)``. The neighbor indices are recomputed from the current
centers at every evaluation and are not differentiated; the Gaussian
weights are, in the centers, shapes and magnitudes, and the features are,
in the hash grid's parameters and (through the encoding's input gradient)
the centers. Centers are clamped to the unit square where the grid is
queried. It is fitted from the first photon by ``field_fitting.FieldFitter``.

Devices: all parameters live on the GPU in float32; neighbor search runs
on the host (FAISS); values return to the host in float64. Random domain:
``mixture`` (the tiny-cuda-nn seeds).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from src.apps.photon_flux.config import MixtureConfig, MixtureFieldMethod
from src.apps.photon_flux.field_fitting import FieldFitter, FieldOutcome, log_flux
from src.apps.photon_flux.neighbors import exact_knn
from src.apps.photon_flux.photons import PhotonStream
from src.core.utils.randomness import RandomDomains


class MixtureField:
    """Gaussians with centers, shapes, magnitudes and hash-grid features, summed over nearest centers and decoded."""

    def __init__(self, config: MixtureConfig, seed: int, device: str = "cuda") -> None:
        import tinycudann as tcnn

        self.config, self.device = config, torch.device(device)
        grid = config.grid
        side = config.grid_side
        self.spacing = 1.0 / side
        coordinates = (np.arange(side) + 0.5) * self.spacing
        x, y = np.meshgrid(coordinates, coordinates)
        count = side * side

        def parameter(value: torch.Tensor) -> torch.Tensor:
            return value.to(self.device, torch.float32).requires_grad_(True)

        self.centers = parameter(torch.as_tensor(np.stack([x.ravel(), y.ravel()], axis=1)))
        self.log_deviations = parameter(torch.full((count, 2), math.log(config.initial_scale * self.spacing)))
        self.shear = parameter(torch.zeros(count))
        self.log_magnitudes = parameter(torch.zeros(count))
        self.encoding = tcnn.Encoding(
            n_input_dims=2, seed=seed,
            encoding_config={"otype": grid.encoding, "n_levels": grid.levels,
                             "n_features_per_level": grid.features_per_level,
                             "log2_hashmap_size": grid.log2_hashmap_size, "base_resolution": grid.base_resolution,
                             "per_level_scale": grid.per_level_scale, "interpolation": "Linear"})
        self.decoder = tcnn.Network(
            n_input_dims=self.encoding.n_output_dims, n_output_dims=1, seed=seed + 1,
            network_config={"otype": "CutlassMLP", "activation": "LeakyReLU", "output_activation": "None",
                            "n_neurons": grid.hidden_width, "n_hidden_layers": grid.hidden_layers})
        for module in (self.encoding, self.decoder):
            for weights in module.parameters():
                weights.data = weights.data.float()
            module.to(self.device)
        self.log_scale = torch.zeros((), device=self.device, requires_grad=True)

    def parameters(self) -> list[torch.Tensor]:
        return [self.centers, self.log_deviations, self.shear, self.log_magnitudes, self.encoding.params,
                self.decoder.params, self.log_scale]

    def parameter_groups(self) -> list[dict]:
        config, grid = self.config, self.config.grid
        return [{"params": [self.centers], "lr": config.center_lr * self.spacing},
                {"params": [self.log_deviations, self.shear], "lr": config.shape_lr},
                {"params": [self.log_magnitudes], "lr": config.magnitude_lr},
                {"params": [self.encoding.params], "lr": grid.grid_lr},
                {"params": [self.decoder.params], "lr": grid.decoder_lr},
                {"params": [self.log_scale], "lr": grid.scale_lr}]

    def features(self) -> torch.Tensor:
        """Every Gaussian's feature, the hash grid at its (clamped) center, ``(count, width)``."""
        return self.encoding(self.centers.clamp(0.0, 1.0)).float()

    def mixture(self, points: np.ndarray) -> torch.Tensor:
        """The unnormalized feature sum ``s(x)`` at ``(P, 2)`` points, ``(P, width)`` on the device."""
        indices, _ = exact_knn(self.centers.detach().double().cpu().numpy(), points, self.config.neighbors)
        indices = torch.as_tensor(indices, device=self.device)
        offsets = torch.as_tensor(points, dtype=torch.float32, device=self.device)[:, None, :] - self.centers[indices]
        deviations = torch.exp(self.log_deviations[indices])
        first = offsets[..., 0] / deviations[..., 0]
        second = offsets[..., 1] / deviations[..., 1] - self.shear[indices] * first
        weights = torch.exp(self.log_magnitudes[indices] - 0.5 * (first ** 2 + second ** 2))
        return (weights[..., None] * self.features()[indices]).sum(dim=1)

    def log_values(self, points: np.ndarray) -> torch.Tensor:
        """Log-flux at ``(P, 2)`` points of the unit square, host float64."""
        return log_flux(self.decoder(self.mixture(points)).float()[:, 0], self.log_scale,
                        self.config.grid.output_activation)

    def values(self, points: np.ndarray) -> torch.Tensor:
        return torch.exp(self.log_values(points))

    def state(self) -> list[torch.Tensor]:
        return [parameter.detach().clone() for parameter in self.parameters()]

    def load(self, state: list[torch.Tensor]) -> None:
        with torch.no_grad():
            for parameter, value in zip(self.parameters(), state):
                parameter.copy_(value)


def fit_mixture_field(method: MixtureFieldMethod, stream: PhotonStream, checkpoints: tuple[int, ...],
                      domains: RandomDomains, score: bool = False) -> tuple[FieldOutcome, MixtureField]:
    """Run the Gaussian-mixture workflow on one stream; returns the outcome and the field."""
    field = MixtureField(method.mixture, int(domains.stream("mixture").integers(2 ** 31)))
    fitter = FieldFitter(method.objective, method.training, field, stream, checkpoints, domains, score)
    return fitter.run(), field
