"""The feature mesh: learned corner features decoded to the flux by a small network.

The corner mesh is the same as the color mesh's: the initial Voronoi fit's
cells, their corners free to move under the displacement limit. Where the
color mesh stores one log-color per corner and interpolates colors, the
feature mesh stores a feature vector ``z_j`` per corner, interpolates it with
the same mean value coordinates ``phi_j(x)`` of the point's cell, and decodes
it with a tiny-cuda-nn MLP ``g``:

    F(x) = W0 * exp(g(sum_j phi_j(x) z_j)),

``W0`` being the flux estimate of the initial photons (count over their
exposure), so ``g`` works near zero. The objectives see ``F`` only through
point evaluations (and MLE through the same quadrature), so the fitter's
batches, weights, references and position steps are unchanged; the features
and decoder weights take Adam steps of their own.

Before the stream, the features and decoder are fitted by least squares on
the log-flux to the initial Voronoi fit, on a fixed grid of cell centers, so
the representation starts from the same first photons as the color mesh.

Devices: corner positions and mean value coordinates stay on the host in
float64 (the geometry and the displacement limit own them); features and the
decoder live on the GPU in float32 (the fp32 tiny-cuda-nn build); field
values return to the host in float64 for the objective. Random domain:
``features`` (initial features and the decoder seed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from src.apps.photon_flux.config import FeatureConfig, FeatureMeshMethod
from src.apps.photon_flux.fitting import FitOutcome, MeshFitter, Weighting
from src.apps.photon_flux.mesh import (
    CornerMesh, field_values, locate, mean_value_weights, quadrature_nodes, sample_grid)
from src.apps.photon_flux.photons import PhotonStream
from src.core.utils.randomness import RandomDomains

# Points per decoder evaluation when rasterizing (bounds GPU memory).
RASTER_CHUNK = 1 << 18


@dataclass
class FeatureState:
    """A recorded feature mesh: corner geometry, features and decoder weights."""

    mesh: CornerMesh
    features: torch.Tensor
    decoder: torch.Tensor


class FeatureField:
    """Corner features interpolated by mean value coordinates and decoded to the flux.

    Owns the features (``corners x width``) and the decoder on ``device``,
    and their Adam optimizer. ``values`` is differentiable in the host corner
    positions, the features and the decoder weights.
    """

    def __init__(self, config: FeatureConfig, corners: int, scale: float, seed: int,
                 device: str = "cuda") -> None:
        import tinycudann as tcnn

        self.config, self.device = config, torch.device(device)
        self.log_scale = math.log(scale)
        self.decoder = tcnn.Network(
            n_input_dims=config.width, n_output_dims=1, seed=seed,
            network_config={"otype": "CutlassMLP", "activation": "ReLU", "output_activation": "None",
                            "n_neurons": config.hidden_width, "n_hidden_layers": config.hidden_layers})
        for parameter in self.decoder.parameters():
            parameter.data = parameter.data.float()
        self.decoder.to(self.device)
        self.features = torch.zeros((corners, config.width), device=self.device, requires_grad=True)

    def parameters(self) -> list[torch.Tensor]:
        return [self.features, *self.decoder.parameters()]

    def log_values(self, positions: torch.Tensor, padded: torch.Tensor, cells: torch.Tensor,
                   points: torch.Tensor) -> torch.Tensor:
        """Log-flux at ``points`` in ``cells``, host float64, shape ``(P,)``."""
        weights, corners = mean_value_weights(positions, padded, cells, points)
        return self.decode(weights, corners)

    def decode(self, weights: torch.Tensor, corners: torch.Tensor) -> torch.Tensor:
        """Log-flux from host mean value coordinates ``(P, D)`` and their corner indices."""
        coordinates = weights.to(self.device, torch.float32)
        interpolated = (coordinates[..., None] * self.features[corners.to(self.device)]).sum(dim=1)
        output = self.decoder(interpolated).float()[:, 0]
        return output.to("cpu", torch.float64) + self.log_scale

    def values(self, positions: torch.Tensor, padded: torch.Tensor, cells: torch.Tensor,
               points: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_values(positions, padded, cells, points))

    def state(self, mesh: CornerMesh) -> FeatureState:
        return FeatureState(mesh.copy(), self.features.detach().clone(),
                            self.decoder.params.detach().clone())

    def load(self, state: FeatureState) -> None:
        with torch.no_grad():
            self.features.copy_(state.features)
            self.decoder.params.copy_(state.decoder)

    def fit_initial(self, mesh: CornerMesh, rng: np.random.Generator) -> float:
        """Least squares on the log-flux to the color mesh ``mesh``; returns the final relative error.

        The first feature channel starts at each corner's log-color over the
        scale and the others at small random values; positions are fixed, so
        the mean value coordinates of the grid points are computed once.
        """
        config = self.config
        with torch.no_grad():
            initial = rng.normal(0.0, 0.01, size=(mesh.corner_count, config.width))
            initial[:, 0] = mesh.log_colors - self.log_scale
            self.features.copy_(torch.as_tensor(initial, dtype=torch.float32))
        points = sample_grid(config.initial_fit_grid, 1)
        cells = locate(mesh, points)
        positions, padded = torch.as_tensor(mesh.positions), torch.as_tensor(mesh.padded)
        with torch.no_grad():
            weights, corners = mean_value_weights(positions, padded, torch.as_tensor(cells), torch.as_tensor(points))
            target = torch.log(field_values(positions, torch.as_tensor(mesh.log_colors), padded,
                                            torch.as_tensor(cells), torch.as_tensor(points)))
        target_device = target.to(self.device, torch.float32)
        coordinates = weights.to(self.device, torch.float32)
        corners_device = corners.to(self.device)
        optimizer = torch.optim.Adam(self.parameters(), lr=config.initial_fit_lr)
        for _ in range(config.initial_fit_steps):
            optimizer.zero_grad(set_to_none=True)
            interpolated = (coordinates[..., None] * self.features[corners_device]).sum(dim=1)
            output = self.decoder(interpolated).float()[:, 0] + self.log_scale
            loss = ((output - target_device) ** 2).mean()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            fitted = torch.exp(self.decode(weights, corners))
            reference = torch.exp(target)
            return float(((fitted - reference) ** 2).sum() / (reference ** 2).sum())


class FeatureMeshFitter(MeshFitter):
    """The fitting lifecycle of ``MeshFitter`` with the feature field in place of corner colors.

    Inherits the batches, weights, references, prequential score, position
    update and displacement limit; replaces the field evaluation, the
    parameter step and the recorded state.
    """

    def __init__(self, method: FeatureMeshMethod, stream: PhotonStream, checkpoints: tuple[int, ...],
                 domains: RandomDomains, score: bool = True) -> None:
        super().__init__(method, stream, checkpoints, domains, score)
        rng = domains.stream("features")
        self.field = FeatureField(method.features, self.mesh.corner_count,
                                  stream.flux_estimate(self.initial_count), int(rng.integers(2 ** 31)))
        self.initial_fit_error = self.field.fit_initial(self.mesh, rng)
        self.parameter_optimizer = torch.optim.Adam(
            [{"params": [self.field.features], "lr": method.features.feature_lr},
             {"params": list(self.field.decoder.parameters()), "lr": method.features.decoder_lr}],
            betas=method.optimizer.adam_betas, eps=method.optimizer.adam_epsilon)
        self.base_rates = [group["lr"] for group in self.parameter_optimizer.param_groups]

    def field_at(self, mesh: CornerMesh, positions: torch.Tensor, log_colors: torch.Tensor | None,
                 cells: np.ndarray, points: np.ndarray) -> torch.Tensor:
        return self.field.values(positions, torch.as_tensor(mesh.padded), torch.as_tensor(cells),
                                 torch.as_tensor(points))

    def field_total(self, mesh: CornerMesh, positions: torch.Tensor,
                    log_colors: torch.Tensor | None) -> torch.Tensor:
        nodes, weights, node_cells = quadrature_nodes(mesh, positions, self.rule)
        return (weights * self.field.values(positions, torch.as_tensor(mesh.padded), node_cells, nodes)).sum()

    def step(self, photons: np.ndarray, cells: np.ndarray, weighting: Weighting,
             photon_reference: np.ndarray, rate_scale: float, colors: bool = True) -> None:
        """One Adam step of the corner positions (as the color mesh) and of the features and decoder.

        Gradients of the features and decoder are divided by the flux
        estimate before the step, as the position gradients are, so Adam's
        epsilon does not depend on the image's brightness.
        """
        reference = self.draw_reference(self.mesh, len(photons))
        positions = torch.tensor(self.mesh.positions, requires_grad=True)
        self.parameter_optimizer.zero_grad(set_to_none=True)
        value = self.loss(self.mesh, positions, None, photons, cells, weighting, photon_reference, reference)
        value.backward()
        position_gradient = positions.grad.numpy() * self.mesh.free_mask
        if not self.optimizer.free_corners:
            position_gradient = np.zeros_like(position_gradient)
        parameter_gradients = [parameter.grad for parameter in self.field.parameters() if parameter.grad is not None]
        if not (np.isfinite(float(value.detach())) and np.isfinite(position_gradient).all()
                and all(bool(torch.isfinite(gradient).all()) for gradient in parameter_gradients)):
            self.skipped_steps += 1
            return
        scale = 1.0 / self.flux_estimate()
        position_step, _ = self.update_rule.update(position_gradient * self.spacing,
                                                   np.zeros(self.mesh.corner_count), scale)
        displacement = -rate_scale * self.optimizer.position_lr * self.spacing * position_step
        self._apply(displacement, np.zeros(self.mesh.corner_count))
        for gradient in parameter_gradients:
            gradient.mul_(scale)
        for group, rate in zip(self.parameter_optimizer.param_groups, self.base_rates):
            group["lr"] = rate * rate_scale
        self.parameter_optimizer.step()

    def snapshot(self) -> FeatureState:
        return self.field.state(self.mesh)


def fit_feature_mesh(method: FeatureMeshMethod, stream: PhotonStream, checkpoints: tuple[int, ...],
                     domains: RandomDomains, score: bool = True) -> tuple[FitOutcome, FeatureField, float]:
    """Run the feature-mesh workflow on one stream; returns the outcome, the field and the initial-fit error."""
    fitter = FeatureMeshFitter(method, stream, checkpoints, domains, score)
    return fitter.run(), fitter.field, fitter.initial_fit_error


def rasterize_features(field: FeatureField, state: FeatureState, resolution: int, supersample: int) -> np.ndarray:
    """Pixel averages of a recorded feature mesh (loads ``state`` into ``field``)."""
    field.load(state)
    mesh = state.mesh
    points = sample_grid(resolution, supersample)
    cells = locate(mesh, points)
    positions, padded = torch.as_tensor(mesh.positions), torch.as_tensor(mesh.padded)
    values = []
    with torch.no_grad():
        for start in range(0, len(points), RASTER_CHUNK):
            stop = start + RASTER_CHUNK
            values.append(field.values(positions, padded, torch.as_tensor(cells[start:stop]),
                                       torch.as_tensor(points[start:stop])).numpy())
    image = np.concatenate(values).reshape(resolution, supersample, resolution, supersample)
    return image.mean(axis=(1, 3))
