"""Photon-flux presets resolve to complete, independent configurations."""

from __future__ import annotations

from dataclasses import asdict, replace

import pytest

from src.apps.photon_flux.config import MeshGradientMethod, ObjectiveConfig, OptimizerConfig, StreamConfig
from src.apps.photon_flux.presets import ARMS, EVALUATION_IMAGES, PHOTON_FLUX_PRESETS, TUNING_IMAGES

# Arms whose stream fields change together: the initial count moves the first
# checkpoint with it.
INITIAL_COUNT_ARMS = {"initial-m150", "initial-m200"}


def test_registry_key_owns_the_experiment_name() -> None:
    for name, (description, config) in PHOTON_FLUX_PRESETS.items():
        assert config.experiment_name == name
        assert description


def test_every_arm_and_image_is_registered() -> None:
    for image in (*TUNING_IMAGES, *EVALUATION_IMAGES):
        for arm in ARMS:
            assert f"flux-{image}-{arm}" in PHOTON_FLUX_PRESETS
    assert not set(TUNING_IMAGES) & set(EVALUATION_IMAGES)
    assert len(TUNING_IMAGES) + len(EVALUATION_IMAGES) == 24


def test_mesh_arms_differ_from_base_along_one_axis() -> None:
    base_method, _ = ARMS["base"]
    base = asdict(base_method)
    base_optimizer = asdict(base_method.optimizer)
    for arm, (method, stream_fields) in ARMS.items():
        if type(method) is not type(base_method) or arm == "base":
            continue
        changed = {part for part in base if asdict(method)[part] != base[part]}
        axes = len(changed) + (1 if stream_fields else 0)
        assert axes == 1, (arm, changed, stream_fields)
        if changed == {"optimizer"}:
            optimizer = asdict(method.optimizer)
            fields = {key for key in base_optimizer if optimizer[key] != base_optimizer[key]}
            assert fields, arm


def test_stream_arms_change_only_their_fields() -> None:
    reference = asdict(PHOTON_FLUX_PRESETS["flux-kodim02-base"][1].stream)
    for arm, (_, stream_fields) in ARMS.items():
        stream = asdict(PHOTON_FLUX_PRESETS[f"flux-kodim02-{arm}"][1].stream)
        changed = {key for key in reference if stream[key] != reference[key]}
        assert changed == set(stream_fields), arm
        if arm in INITIAL_COUNT_ARMS:
            assert stream["checkpoints"][0] == stream["initial_count"] >= 100


def test_invalid_combinations_fail_before_work() -> None:
    with pytest.raises(ValueError, match="no reference density"):
        ObjectiveConfig(name="mle", reference="pilot")
    with pytest.raises(ValueError):
        OptimizerConfig(steps="newton")
    with pytest.raises(ValueError, match="maximum likelihood only"):
        MeshGradientMethod(objective=ObjectiveConfig(name="nce"), optimizer=OptimizerConfig(steps="exact"))
    with pytest.raises(ValueError, match="checkpoints"):
        StreamConfig(checkpoints=(50, 500))


def test_configuration_is_immutable() -> None:
    _, config = PHOTON_FLUX_PRESETS["flux-smoke"]
    with pytest.raises(AttributeError):
        config.replicates = 1  # type: ignore[misc]
    assert replace(config, replicates=3).replicates == 3
