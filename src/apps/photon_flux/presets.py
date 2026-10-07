"""Named experiment presets of the photon-flux application.

The registry is data. A preset is ``flux-<image>-n<count>-<arm>``: one true
image, one expected photon count, and one arm. An arm is a method plus the
stream fields it changes; every arm differs from ``base`` along one axis of
the plan's experiment protocol. ``SELECTED`` holds the constants chosen on
the tuning images by prequential score (the tracker records the evidence);
an arm without an entry uses its defaults. No code branches on a preset
name.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from src.apps.photon_flux.config import (
    BaselineConfig, BaselineMethod, EvaluationConfig, GroundTruthMethod, InitialFitMethod,
    MeshGradientMethod, MeshSamplerMethod, ObjectiveConfig, OptimizerConfig,
    PhotonFluxExperimentConfig, SamplerConfig, StreamConfig, TopologyConfig)
from src.apps.photon_flux.data import KODAK_IMAGES


TUNING_IMAGES = ("kodim01", "kodim24")
EVALUATION_IMAGES = tuple(image for image in KODAK_IMAGES if image not in TUNING_IMAGES)
COUNTS = (100, 200, 500)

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
    # The best the mesh can represent at other initial cell counts (capacity).
    "ground-truth-m2": (GroundTruthMethod(), {"initial_count_scale": 2.0}),
    "ground-truth-m8": (GroundTruthMethod(), {"initial_count_scale": 8.0}),
    "ground-truth-m16": (GroundTruthMethod(), {"initial_count_scale": 16.0}),
    "colors-only": (_optimizer(free_corners=False), {}),
    "cells-m2": (BASE, {"initial_count_scale": 2.0}),
    "cells-m8": (BASE, {"initial_count_scale": 8.0}),
    "dre-a1": (_objective(name="power", power_a=1.0), {}),
    "dre-a1.5": (_objective(name="power", power_a=1.5), {}),
    "dre-a2": (_objective(name="power", power_a=2.0), {}),
    "nce-nu1": (_objective(name="nce", nce_ratio=1.0), {}),
    "nce-nu4": (_objective(name="nce", nce_ratio=4.0), {}),
    "nce-nu16": (_objective(name="nce", nce_ratio=16.0), {}),
    "nce-nu64": (_objective(name="nce", nce_ratio=64.0), {}),
    "dre-a1-pilot": (_objective(name="power", power_a=1.0, reference="pilot"), {}),
    "nce-nu4-pilot": (_objective(name="nce", nce_ratio=4.0, reference="pilot"), {}),
    "multiple-k4": (_optimizer(steps="multiple", multiple_steps=4), {}),
    "multiple-k16": (_optimizer(steps="multiple", multiple_steps=16), {}),
    "lbfgs": (_optimizer(steps="lbfgs"), {}),
    "equal-periods": (BASE, {"period_duration_spread": 1.0}),
    "periods-c1": (BASE, {"period_center_count": 1.0}),
    "periods-c16": (BASE, {"period_center_count": 16.0}),
    "exchange-length": (_topology(exchange_rule="length"), {}),
    "exchange-objective": (_topology(exchange_rule="objective"), {}),
    # Starts from M0^(3/2) = 8 cells and grows to M0 N^(1/3) by divisions.
    "divide-merge": (_topology(divisions=True, merges=True),
                     {"initial_count_scale": 8.0, "initial_count_power": 0.0}),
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

# Arm -> expected count -> a function of the method returning the selected
# method. Filled from the tuning runs; see docs/tracking/sparse-photon-flux.md.
SELECTED: dict[str, dict[int, Any]] = {}


def arm_config(arm: str, image: str, count: int, **experiment: Any) -> PhotonFluxExperimentConfig:
    """The complete configuration of one arm on one image and count."""
    method, stream_fields = ARMS[arm]
    selection = SELECTED.get(arm, {}).get(count)
    if selection is not None:
        method = selection(method)
    stream = StreamConfig(image=image, expected_count=float(count), **stream_fields)
    evaluation = EvaluationConfig(supersample=SUPERSAMPLE.get(arm, 1))
    return PhotonFluxExperimentConfig(
        experiment_name=f"flux-{image}-n{count}-{arm}", stream=stream, method=method,
        evaluation=evaluation, **experiment)


PHOTON_FLUX_PRESETS: dict[str, tuple[str, PhotonFluxExperimentConfig]] = {}


def _register(name: str, description: str, config: PhotonFluxExperimentConfig) -> None:
    if name in PHOTON_FLUX_PRESETS:
        raise ValueError(f"preset {name!r} registered twice")
    PHOTON_FLUX_PRESETS[name] = (description, replace(config, experiment_name=name))


for _image in KODAK_IMAGES:
    for _count in COUNTS:
        for _arm in ARMS:
            _config = arm_config(_arm, _image, _count)
            _register(_config.experiment_name,
                      f"Arm {_arm} on {_image} with {_count} expected photons.", _config)

_register("flux-smoke", "Smoke test: two replicates of the base arm on the bump test image.",
          replace(arm_config("base", "test-bump", 100), replicates=2, workers=1))
