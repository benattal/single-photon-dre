"""Fitting objectives: maximum likelihood, the power family, and NCE.

Every objective is an estimate, from weighted photons, of a functional whose
minimizer is the true flux ``L``. Photons enter only as point evaluations of
the field with their weights; each weight is one over the exposure the
photon is pooled with, so ``sum_i w_i g(x_i)`` estimates ``int g L``.

- ``mle``: ``int F - sum_i w_i log F(x_i)``, the negative Poisson
  log-likelihood per unit exposure, with ``int F`` by quadrature.
- ``power`` (density ratio estimation): with ``s = F / r`` for a known
  reference density ``r`` and the power generator ``a``,
  ``mean_j Psi(s(z_j)) - sum_i w_i phi'(s(x_i))``, ``z_j ~ r``.
- ``nce``: the logistic generator with noise ratio ``nu``, the reference
  scaled to the photon mass ``W = sum_i w_i``, ``s = F / (W r)``:
  ``W mean_j Psi(s(z_j)) - sum_i w_i phi'(s(x_i))``.

Density ratio estimation and NCE need no integral of the field; their
reference terms are sample averages. See the concept's objectives section.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import erf

from src.apps.photon_flux.config import ObjectiveConfig


class UniformReference:
    """The uniform density on the unit square."""

    def density(self, points: np.ndarray) -> np.ndarray:
        return np.ones(len(points))

    def sample(self, count: int, rng: np.random.Generator) -> np.ndarray:
        return rng.random((count, 2))


class PilotReference:
    """A Gaussian kernel density of the initial photons, truncated to the square.

    Scott's bandwidth ``sigma * M ** (-1/6)``; each kernel is renormalized to
    unit mass inside the square, so the density integrates to one and is
    sampled exactly by choosing a kernel and rejecting draws outside.
    """

    def __init__(self, photons: np.ndarray) -> None:
        self.centers = np.asarray(photons, np.float64)
        spread = float(np.sqrt(self.centers.var(axis=0).mean()))
        self.bandwidth = max(spread, 1e-3) * len(self.centers) ** (-1.0 / 6.0)
        scale = 1.0 / (self.bandwidth * math.sqrt(2.0))
        inside = 0.5 * (erf((1.0 - self.centers) * scale) - erf(-self.centers * scale))
        self.masses = inside.prod(axis=1)

    def density(self, points: np.ndarray) -> np.ndarray:
        squared = ((points[:, None, :] - self.centers[None, :, :]) ** 2).sum(-1)
        kernels = np.exp(-0.5 * squared / self.bandwidth ** 2) / (2.0 * math.pi * self.bandwidth ** 2)
        return (kernels / self.masses).mean(axis=1)

    def sample(self, count: int, rng: np.random.Generator) -> np.ndarray:
        accepted: list[np.ndarray] = []
        total = 0
        while total < count:
            draw = max(2 * (count - total), 16)
            chosen = self.centers[rng.integers(len(self.centers), size=draw)]
            points = chosen + self.bandwidth * rng.standard_normal((draw, 2))
            points = points[((points >= 0.0) & (points <= 1.0)).all(axis=1)]
            accepted.append(points)
            total += len(points)
        return np.concatenate(accepted)[:count]


REFERENCE_FACTORIES = {
    "uniform": lambda photons: UniformReference(),
    "pilot": PilotReference,
}


@dataclass
class ObjectiveTerms:
    """Field evaluations and weights one objective evaluation needs.

    Attributes:
        photon_field: ``(P,)`` field at the photons.
        photon_weights: ``(P,)`` photon weights (one over exposure).
        photon_reference: ``(P,)`` reference density at the photons, for the
            ratio objectives.
        reference_field: ``(R,)`` field at reference samples, for the ratio
            objectives.
        integral: Quadrature integral of the field, for ``mle``.
        photon_mass: NCE's reference scale ``c``: the reference density is
            ``r = nu * c * q``. It must be fixed for the evaluation (it may
            depend on earlier photons, never on this batch); any positive
            value keeps the fixed point ``F = L`` and changes only the
            conditioning.
        exposure: The factor on the reference (or integral) term. With
            photon weights ``W / k`` it is one; with unit photon weights it is
            the batch's duration, so that ``sum_i phi'(s(x_i))`` and the
            reference term estimate the same flux measure over the batch's
            interval and every Bregman gradient is unbiased (concept:
            unbiased weighting).
    """

    photon_field: torch.Tensor
    photon_weights: torch.Tensor
    photon_reference: torch.Tensor | None = None
    reference_field: torch.Tensor | None = None
    reference_density: torch.Tensor | None = None
    integral: torch.Tensor | None = None
    photon_mass: float = 1.0
    exposure: float = 1.0


class MaximumLikelihood:
    """Negative Poisson log-likelihood per unit exposure, integral by quadrature."""

    needs_quadrature = True
    needs_reference = False

    def loss(self, terms: ObjectiveTerms) -> torch.Tensor:
        return terms.exposure * terms.integral - (terms.photon_weights * torch.log(terms.photon_field)).sum()


class PowerRatio:
    """Density ratio estimation with the power generator ``a``."""

    needs_quadrature = False
    needs_reference = True

    def __init__(self, a: float) -> None:
        self.a = a

    def reference_term(self, s: torch.Tensor) -> torch.Tensor:
        if abs(self.a - 1.0) < 1e-12:
            return s - 1.0
        return (torch.exp(self.a * torch.log(s)) - 1.0) / self.a

    def photon_derivative(self, s: torch.Tensor) -> torch.Tensor:
        if abs(self.a - 1.0) < 1e-12:
            return torch.log(s)
        return (torch.exp((self.a - 1.0) * torch.log(s)) - 1.0) / (self.a - 1.0)

    def loss(self, terms: ObjectiveTerms) -> torch.Tensor:
        s_reference = terms.reference_field / terms.reference_density
        s_photon = terms.photon_field / terms.photon_reference
        return (terms.exposure * self.reference_term(s_reference).mean()
                - (terms.photon_weights * self.photon_derivative(s_photon)).sum())


class NoiseContrastive:
    """Logistic NCE with noise ratio ``nu``; the reference scaled to the photon mass."""

    needs_quadrature = False
    needs_reference = True

    def __init__(self, nu: float) -> None:
        self.nu = nu

    def loss(self, terms: ObjectiveTerms) -> torch.Tensor:
        mass = terms.photon_mass
        s_reference = terms.reference_field / (mass * terms.reference_density)
        s_photon = terms.photon_field / (mass * terms.photon_reference)
        reference = self.nu * torch.log1p(s_reference / self.nu)
        photon = torch.log(s_photon) - torch.log1p(s_photon / self.nu)
        return terms.exposure * mass * reference.mean() - (terms.photon_weights * photon).sum()


def build_objective(config: ObjectiveConfig):
    """The objective named by ``config`` (resolved once, before fitting)."""
    factories = {
        "mle": lambda: MaximumLikelihood(),
        "power": lambda: PowerRatio(config.power_a),
        "nce": lambda: NoiseContrastive(config.nce_ratio),
    }
    return factories[config.name]()


def reference_sample_count(config: ObjectiveConfig, photon_count: int) -> int:
    """Reference samples of one evaluation over ``photon_count`` photons."""
    per_photon = config.nce_ratio if config.name == "nce" else config.reference_samples_per_photon
    return max(config.minimum_reference_samples, int(math.ceil(per_photon * photon_count)))
