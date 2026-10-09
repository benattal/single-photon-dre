"""Exposure weighting gives unbiased Bregman steps from the second photon; n / t_n weighting does not."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.apps.photon_flux.config import ObjectiveConfig
from src.apps.photon_flux.objectives import ObjectiveTerms, build_objective

FLUX = 50.0          # true flux of a constant image, photons per unit area per unit time
COLOR = 30.0         # the constant field's value, away from the optimum
NCE_SCALE = 10.0     # NCE's reference scale, fixed for the step (any positive value)
STREAMS = 200_000


def _parts(config: ObjectiveConfig) -> tuple[float, float]:
    """``(A, B)``: d/d log c of the reference term (exposure 1) and of the photon term (weight 1)."""
    objective = build_objective(config)

    def gradient(exposure: float, weight: float) -> float:
        log_color = torch.tensor(np.log(COLOR), dtype=torch.float64, requires_grad=True)
        field = torch.exp(log_color)
        terms = ObjectiveTerms(photon_field=field.reshape(1), photon_weights=torch.tensor([weight], dtype=torch.float64),
                               photon_reference=torch.ones(1, dtype=torch.float64),
                               reference_field=field.repeat(64), reference_density=torch.ones(64, dtype=torch.float64),
                               photon_mass=NCE_SCALE, exposure=exposure)
        objective.loss(terms).backward()
        return float(log_color.grad)

    return gradient(1.0, 0.0), gradient(0.0, 1.0)


@pytest.mark.parametrize("config", [ObjectiveConfig(name="power", power_a=1.0), ObjectiveConfig(name="power", power_a=2.0),
                                    ObjectiveConfig(name="nce", nce_ratio=4.0)])
def test_one_photon_steps_are_unbiased_with_exposure_weighting(config: ObjectiveConfig) -> None:
    reference_part, photon_part = _parts(config)
    population = reference_part / FLUX + photon_part      # E over one photon's step of the population gradient
    rng = np.random.default_rng(0)
    arrivals = np.cumsum(rng.exponential(1.0 / FLUX, size=(STREAMS, 6)), axis=1)
    for photon in (2, 3, 5):
        exposure = arrivals[:, photon - 1] - arrivals[:, photon - 2]
        steps = exposure * reference_part + photon_part
        error = steps.std() / np.sqrt(STREAMS)
        assert abs(steps.mean() - population) < 4.0 * error, (photon, steps.mean(), population)


def test_earlier_flux_weighting_is_biased_at_small_counts() -> None:
    reference_part, photon_part = _parts(ObjectiveConfig(name="power", power_a=1.0))
    rng = np.random.default_rng(1)
    arrivals = np.cumsum(rng.exponential(1.0 / FLUX, size=(STREAMS, 6)), axis=1)
    # Photon 4 is weighted W = 3 / t_3 (the earlier photons' count over their time); E[W] = 1.5 FLUX.
    weight = 3.0 / arrivals[:, 2]
    steps = reference_part + weight * photon_part
    population = reference_part + FLUX * photon_part
    error = steps.std() / np.sqrt(STREAMS)
    assert abs(steps.mean() - population) > 10.0 * error
