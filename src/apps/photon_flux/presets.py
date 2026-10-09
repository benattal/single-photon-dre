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
    DeepPriorConfig, DeepPriorMethod, FeatureMeshMethod, FieldTrainingConfig, GridConfig, GridFieldMethod, MeshGradientMethod,
    MeshSamplerMethod,
    MixtureFieldMethod, SelectedFieldMethod,
    ObjectiveConfig,
    PhotonFluxExperimentConfig,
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


# The feature mesh: the base arm's corners, batches and position steps, with
# learned corner features decoded by a tiny-cuda-nn MLP (concept: the feature mesh).
FEATURE_BASE = FeatureMeshMethod()


def _feature_objective(**fields: Any) -> FeatureMeshMethod:
    return replace(FEATURE_BASE, objective=ObjectiveConfig(**fields))


# The feature grid: multiresolution grid features over the square decoded
# by a tiny-cuda-nn MLP, fitted from the first photon (concept: the feature grid). DRE is
# its base objective: it needs no integral of the field.
GRID_BASE = GridFieldMethod(objective=ObjectiveConfig(name="power", power_a=1.0))


def _grid_objective(**fields: Any) -> GridFieldMethod:
    return replace(GRID_BASE, objective=ObjectiveConfig(**fields))


# The Gaussian feature mixture: Gaussians with learned centers, covariances,
# magnitudes and features, summed over the nearest centers and decoded by a
# tiny-cuda-nn MLP, fitted from the first photon (concept: the Gaussian
# feature mixture).
MIXTURE_BASE = MixtureFieldMethod(objective=ObjectiveConfig(name="power", power_a=1.0))


def _mixture_objective(**fields: Any) -> MixtureFieldMethod:
    return replace(MIXTURE_BASE, objective=ObjectiveConfig(**fields))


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
    "dre-a1-ref1024": (_objective(name="power", power_a=1.0, minimum_reference_samples=1024), {}),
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
    # The earlier, biased weighting, kept only as the A/B record.
    "base-earlier-flux": (_optimizer(weighting="earlier-flux"), {}),
    "softplus": (_optimizer(color_parameterization="softplus"), {}),
    "exchange-length": (_topology(exchange_rule="length"), {}),
    "exchange-objective": (_topology(exchange_rule="objective"), {}),
    "divide-merge": (_topology(divisions=True, merges=True), {}),
    "hmc-mle-mean": (MeshSamplerMethod(SamplerConfig(objective="mle", estimate="posterior-mean")), {}),
    "hmc-mle-anneal": (MeshSamplerMethod(SamplerConfig(objective="mle", estimate="anneal")), {}),
    "hmc-nce-mean": (MeshSamplerMethod(SamplerConfig(objective="nce", estimate="posterior-mean")), {}),
    "feature-mle": (FEATURE_BASE, {}),
    "feature-dre-a1": (_feature_objective(name="power", power_a=1.0), {}),
    "feature-dre-a2": (_feature_objective(name="power", power_a=2.0), {}),
    "feature-nce-nu4": (_feature_objective(name="nce", nce_ratio=4.0), {}),
    "feature-nce-nu16": (_feature_objective(name="nce", nce_ratio=16.0), {}),
    "feature-dre-a1-ref1024": (_feature_objective(name="power", power_a=1.0, minimum_reference_samples=1024), {}),
    "feature-nce-nu16-ref1024": (_feature_objective(name="nce", nce_ratio=16.0, minimum_reference_samples=1024), {}),
    "grid-dre-a1": (GRID_BASE, {}),
    "grid-dre-a2": (_grid_objective(name="power", power_a=2.0), {}),
    "grid-nce-nu4": (_grid_objective(name="nce", nce_ratio=4.0), {}),
    "grid-nce-nu16": (_grid_objective(name="nce", nce_ratio=16.0), {}),
    "grid-dre-a1-ref256": (_grid_objective(name="power", power_a=1.0, minimum_reference_samples=256), {}),
    "grid-dre-a1-ref1024": (_grid_objective(name="power", power_a=1.0, minimum_reference_samples=1024), {}),
    "grid-nce-nu16-ref256": (_grid_objective(name="nce", nce_ratio=16.0, minimum_reference_samples=256), {}),
    "grid-nce-nu16-ref1024": (_grid_objective(name="nce", nce_ratio=16.0, minimum_reference_samples=1024), {}),
    "grid-dre-a1-full": (replace(GRID_BASE, grid=GridConfig(levels=10, finest_resolution=512)), {}),
    # Finest level 128 (7 levels, per-level scale about 1.41 from 16): the best
    # grid setting on 8 kodim05 streams at 500 photons (an evaluation image;
    # to be confirmed on the tuning images).
    "grid-dre-a1-f128": (replace(GRID_BASE, grid=GridConfig(levels=7, finest_resolution=128)), {}),
    "grid-nce-nu16-f128": (replace(_grid_objective(name="nce", nce_ratio=16.0),
                                   grid=GridConfig(levels=7, finest_resolution=128)), {}),
    "grid-nce-nu4-f128": (replace(_grid_objective(name="nce", nce_ratio=4.0),
                                  grid=GridConfig(levels=7, finest_resolution=128)), {}),
    # The earlier, biased weighting (photons at W / k with W = n / t_n), kept
    # only as the A/B record against the default unbiased weighting.
    "grid-dre-a1-f128-earlier-flux": (replace(GRID_BASE, grid=GridConfig(levels=7, finest_resolution=128),
                                              training=FieldTrainingConfig(weighting="earlier-flux")), {}),
    "grid-nce-nu16-f128-earlier-flux": (replace(_grid_objective(name="nce", nce_ratio=16.0),
                                                grid=GridConfig(levels=7, finest_resolution=128),
                                                training=FieldTrainingConfig(weighting="earlier-flux")), {}),
    "mixture-dre-a1": (MIXTURE_BASE, {}),
    "mixture-dre-a2": (_mixture_objective(name="power", power_a=2.0), {}),
    "mixture-nce-nu4": (_mixture_objective(name="nce", nce_ratio=4.0), {}),
    "mixture-nce-nu16": (_mixture_objective(name="nce", nce_ratio=16.0), {}),
    # Softplus output (user suggestion): linear rather than exponential growth
    # of the flux in the decoder's output, against runaway regions.
    "mixture-dre-a1-softplus": (replace(MIXTURE_BASE, mixture=replace(
        MIXTURE_BASE.mixture, grid=GridConfig(output_activation="softplus"))), {}),
    "grid-dre-a1-softplus": (replace(GRID_BASE, grid=GridConfig(output_activation="softplus")), {}),
    "mixture-nce-nu16-softplus": (replace(_mixture_objective(name="nce", nce_ratio=16.0), mixture=replace(
        MIXTURE_BASE.mixture, grid=GridConfig(output_activation="softplus"))), {}),
    # Tuned on 8 kodim05 streams at 500 photons under unbiased weighting (an
    # evaluation image; to confirm on the tuning images): softplus output,
    # initial width 2 spacings, every rate halved.
    "mixture-dre-a1-tuned": (replace(MIXTURE_BASE, mixture=replace(
        MIXTURE_BASE.mixture, initial_scale=2.0, center_lr=0.025, shape_lr=0.005, magnitude_lr=0.005,
        grid=GridConfig(output_activation="softplus", grid_lr=2.5e-3, decoder_lr=2.5e-3))), {}),
    "mixture-nce-nu16-tuned": (replace(_mixture_objective(name="nce", nce_ratio=16.0), mixture=replace(
        MIXTURE_BASE.mixture, initial_scale=2.0, center_lr=0.025, shape_lr=0.005, magnitude_lr=0.005,
        grid=GridConfig(output_activation="softplus", grid_lr=2.5e-3, decoder_lr=2.5e-3))), {}),
    # Per-stream scale selection by prequential score (user direction,
    # 2026-10-08). Grid candidates: finest levels 32, 64, 128, 256 (softplus,
    # ramped EMA 0.99, a 256-point quadrature for the score).
    "grid-selected": (SelectedFieldMethod(candidates=tuple(
        replace(GRID_BASE, grid=GridConfig(output_activation="softplus", finest_resolution=side, levels=levels,
                                           base_resolution=min(16, side)),
                training=FieldTrainingConfig(ema_decay=0.99, quadrature_grid=256))
        for side, levels in ((32, 3), (64, 5), (128, 7), (256, 8)))), {}),
    "mixture-selected": (SelectedFieldMethod(candidates=tuple(
        replace(MIXTURE_BASE, mixture=replace(
            MIXTURE_BASE.mixture, grid_side=side, initial_scale=width, center_lr=0.025, shape_lr=0.005,
            magnitude_lr=0.005, grid=GridConfig(output_activation="softplus", grid_lr=2.5e-3, decoder_lr=2.5e-3)),
            # A 128-point quadrature (4 pixels) integrates Gaussians of 16 pixels and wider for the score.
            training=FieldTrainingConfig(quadrature_grid=128))
        for side, width in ((32, 4.0), (32, 2.0), (64, 2.0)))), {}),
    # The deep image prior fitted online from the first photon (concept: the
    # deep image prior), random initialization.
    "prior-dre-a1": (DeepPriorMethod(objective=ObjectiveConfig(name="power", power_a=1.0)), {}),
    "prior-nce-nu16": (DeepPriorMethod(objective=ObjectiveConfig(name="nce", nce_ratio=16.0)), {}),
    "prior-mle": (DeepPriorMethod(objective=ObjectiveConfig(name="mle"),
                                  training=FieldTrainingConfig(quadrature_grid=256)), {}),
    # At the evaluation resolution (one more level keeps the coarse levels'
    # relative scale), for convergence to large counts.
    "prior-dre-a1-r512": (DeepPriorMethod(objective=ObjectiveConfig(name="power", power_a=1.0),
                                          prior=DeepPriorConfig(resolution=512, levels=5)), {}),
    "feature-dre-a1-tuned": (replace(FEATURE_BASE, objective=ObjectiveConfig(name="power", power_a=1.0),
                                     optimizer=replace(FEATURE_BASE.optimizer,
                                                       position_lr=FEATURE_BASE.optimizer.position_lr / 2)), {}),
    "mixture-dre-a1-earlier-flux": (replace(MIXTURE_BASE, training=FieldTrainingConfig(weighting="earlier-flux")), {}),
    "mixture-nce-nu16-earlier-flux": (replace(_mixture_objective(name="nce", nce_ratio=16.0),
                                              training=FieldTrainingConfig(weighting="earlier-flux")), {}),
    "kde": (BaselineMethod(BaselineConfig(name="kde")), {}),
    "knn": (BaselineMethod(BaselineConfig(name="knn")), {}),
    "abramson": (BaselineMethod(BaselineConfig(name="abramson")), {}),
    "kde-adaptive": (BaselineMethod(BaselineConfig(name="kde-adaptive", neighbors_scale=0.3)), {}),
    # Wider ranges of adaptive kernel sizes (user direction): Abramson's
    # bandwidths with sensitivity 3/4 and 1 instead of the square-root law.
    "abramson-a0.75": (BaselineMethod(BaselineConfig(name="abramson", adaptive_sensitivity=0.75)), {}),
    "abramson-a1": (BaselineMethod(BaselineConfig(name="abramson", adaptive_sensitivity=1.0)), {}),
    "kde-lscv": (BaselineMethod(BaselineConfig(name="kde-lscv")), {}),
    "ppm": (BaselineMethod(BaselineConfig(name="ppm")), {}),
    "rdp": (BaselineMethod(BaselineConfig(name="rdp")), {}),
    # A much smaller initial kernel, still consistent (h = h0 N^(-1/6)): three
    # pixels of the 512 grid at 100 photons, 2.3 at 500 (user direction).
    "kde-small": (BaselineMethod(BaselineConfig(name="kde", bandwidth_scale=3.0 / 512.0 * 100.0 ** (1.0 / 6.0))), {}),
    "progressive": (BaselineMethod(BaselineConfig(name="progressive")), {}),
    # The Voronoi family's photons per cell grow as N ** gamma: the histogram
    # rate 1/2 for piecewise-constant cells, the second-order rate 2/3 for the
    # linear DTFE and the resample average.
    "voronoi": (BaselineMethod(BaselineConfig(name="voronoi", cell_photons_scale=0.3,
                                              cell_photons_exponent=0.5)), {}),
    "dtfe": (BaselineMethod(BaselineConfig(name="dtfe", cell_photons_scale=0.1,
                                           cell_photons_exponent=2.0 / 3.0)), {}),
    "voronoi-resampled": (BaselineMethod(BaselineConfig(name="voronoi-resampled", cell_photons_scale=0.05,
                                                        cell_photons_exponent=2.0 / 3.0,
                                                        resample_coverage=16.0)), {}),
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
