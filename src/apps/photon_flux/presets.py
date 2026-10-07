"""Named experiment presets of the photon-flux application.

The registry is data. A preset is ``flux-<image>-<arm>``: one true image and
one arm; each run scores its reconstruction at every checkpoint (100, 200,
300, 400 and 500 photons by default). An arm is a method plus the stream
fields it changes; every mesh arm differs from ``base`` along one axis.
``base`` is the setting the user named first: one gradient step per batch of
one photon. ``SELECTED`` holds the constants chosen on the tuning images by
prequential score (the tracker records the evidence); an arm without an
entry uses its defaults. No code branches on a preset name.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from src.apps.photon_flux.config import (
    BaselineConfig, BaselineMethod, EvaluationConfig, GroundTruthMethod, InitialFitMethod,
    MeshGradientMethod, MeshSamplerMethod, ObjectiveConfig, PhotonFluxExperimentConfig,
    SamplerConfig, StreamConfig, TopologyConfig)
from src.apps.photon_flux.data import KODAK_IMAGES


TUNING_IMAGES = ("kodim01", "kodim24")
EVALUATION_IMAGES = tuple(image for image in KODAK_IMAGES if image not in TUNING_IMAGES)

BASE = MeshGradientMethod()


def _objective(**fields: Any) -> MeshGradientMethod:
    return replace(BASE, objective=ObjectiveConfig(**fields))


def _optimizer(**fields: Any) -> MeshGradientMethod:
    return replace(BASE, optimizer=replace(BASE.optimizer, **fields))


def _topology(**fields: Any) -> MeshGradientMethod:
    return replace(BASE, topology=TopologyConfig(**fields))


# Arm name -> (method, stream field overrides).
ARMS: dict[str, tuple[Any, dict[str, Any]]] = {
    "base": (BASE, {}),
    "initial-fit": (InitialFitMethod(), {}),
    "ground-truth": (GroundTruthMethod(), {}),
    "colors-only": (_optimizer(free_corners=False), {}),
    # The initial count is a free parameter with minimum 100.
    "initial-m150": (BASE, {"initial_count": 150, "checkpoints": (150, 200, 300, 400, 500)}),
    "initial-m200": (BASE, {"initial_count": 200, "checkpoints": (200, 300, 400, 500)}),
    "dre-a1": (_objective(name="power", power_a=1.0), {}),
    "dre-a1.5": (_objective(name="power", power_a=1.5), {}),
    "dre-a2": (_objective(name="power", power_a=2.0), {}),
    "nce-nu1": (_objective(name="nce", nce_ratio=1.0), {}),
    "nce-nu4": (_objective(name="nce", nce_ratio=4.0), {}),
    "nce-nu16": (_objective(name="nce", nce_ratio=16.0), {}),
    "nce-nu64": (_objective(name="nce", nce_ratio=64.0), {}),
    "dre-a1-pilot": (_objective(name="power", power_a=1.0, reference="pilot"), {}),
    "nce-nu4-pilot": (_objective(name="nce", nce_ratio=4.0, reference="pilot"), {}),
    "batch-4": (_optimizer(batch_photons=4), {}),
    "batch-16": (_optimizer(batch_photons=16), {}),
    "batch-1x4": (_optimizer(steps="batch-multiple", multiple_steps=4), {}),
    "batch-4x4": (_optimizer(batch_photons=4, steps="batch-multiple", multiple_steps=4), {}),
    "multiple-k4": (_optimizer(batch_photons=4, steps="multiple", multiple_steps=4), {}),
    "multiple-k16": (_optimizer(batch_photons=4, steps="multiple", multiple_steps=16), {}),
    "lbfgs": (_optimizer(batch_photons=4, steps="lbfgs"), {}),
    "exact": (_optimizer(batch_photons=4, steps="exact"), {}),
    "exact-colors": (_optimizer(batch_photons=4, steps="exact", free_corners=False), {}),
    "momentum": (_optimizer(update_rule="momentum", position_lr=0.01, color_lr=0.01), {}),
    "exchange-length": (_topology(exchange_rule="length"), {}),
    "exchange-objective": (_topology(exchange_rule="objective"), {}),
    "divide-merge": (_topology(divisions=True, merges=True), {}),
    "hmc-mle-mean": (MeshSamplerMethod(SamplerConfig(objective="mle", estimate="posterior-mean")), {}),
    "hmc-mle-anneal": (MeshSamplerMethod(SamplerConfig(objective="mle", estimate="anneal")), {}),
    "hmc-nce-mean": (MeshSamplerMethod(SamplerConfig(objective="nce", estimate="posterior-mean")), {}),
    "kde": (BaselineMethod(BaselineConfig(name="kde")), {}),
    "knn": (BaselineMethod(BaselineConfig(name="knn")), {}),
    "abramson": (BaselineMethod(BaselineConfig(name="abramson")), {}),
    "progressive": (BaselineMethod(BaselineConfig(name="progressive")), {}),
    "voronoi": (BaselineMethod(BaselineConfig(name="voronoi")), {}),
    "dtfe": (BaselineMethod(BaselineConfig(name="dtfe")), {}),
    "voronoi-resampled": (BaselineMethod(BaselineConfig(name="voronoi-resampled")), {}),
}

# Piecewise-constant estimates need supersampling for their pixel averages:
# one sample per pixel changes the raw Voronoi estimate's error by 4% against
# 4 x 4, and the smooth mesh field's by 7e-7. Arm -> samples per pixel side.
SUPERSAMPLE = {"voronoi": 4, "voronoi-resampled": 2}

# Arm -> a function of the method returning the selected method. Filled from
# the tuning runs; see docs/tracking/sparse-photon-flux.md.
SELECTED: dict[str, Any] = {}


def arm_config(arm: str, image: str, **experiment: Any) -> PhotonFluxExperimentConfig:
    """The complete configuration of one arm on one image."""
    method, stream_fields = ARMS[arm]
    selection = SELECTED.get(arm)
    if selection is not None:
        method = selection(method)
    stream = StreamConfig(image=image, **stream_fields)
    evaluation = EvaluationConfig(supersample=SUPERSAMPLE.get(arm, 1))
    return PhotonFluxExperimentConfig(
        experiment_name=f"flux-{image}-{arm}", stream=stream, method=method,
        evaluation=evaluation, **experiment)


PHOTON_FLUX_PRESETS: dict[str, tuple[str, PhotonFluxExperimentConfig]] = {}


def _register(name: str, description: str, config: PhotonFluxExperimentConfig) -> None:
    if name in PHOTON_FLUX_PRESETS:
        raise ValueError(f"preset {name!r} registered twice")
    PHOTON_FLUX_PRESETS[name] = (description, replace(config, experiment_name=name))


for _image in KODAK_IMAGES:
    for _arm in ARMS:
        _config = arm_config(_arm, _image)
        _register(_config.experiment_name, f"Arm {_arm} on {_image}.", _config)

_register("flux-smoke", "Smoke test: two replicates of the base arm on the bump test image.",
          replace(arm_config("base", "test-bump"), replicates=2, workers=1))
