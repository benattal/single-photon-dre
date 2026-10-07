"""Photon-flux presets resolve to complete, independent configurations."""

from __future__ import annotations

from dataclasses import asdict, replace

import pytest

from src.apps.photon_flux.config import ObjectiveConfig, OptimizerConfig, StreamConfig
from src.apps.photon_flux.presets import ARMS, COUNTS, EVALUATION_IMAGES, PHOTON_FLUX_PRESETS, TUNING_IMAGES


def test_registry_key_owns_the_experiment_name() -> None:
    for name, (description, config) in PHOTON_FLUX_PRESETS.items():
        assert config.experiment_name == name
        assert description


def test_every_arm_image_and_count_is_registered() -> None:
    for image in (*TUNING_IMAGES, *EVALUATION_IMAGES):
        for count in COUNTS:
            for arm in ARMS:
                assert f"flux-{image}-n{count}-{arm}" in PHOTON_FLUX_PRESETS
    assert not set(TUNING_IMAGES) & set(EVALUATION_IMAGES)
    assert len(TUNING_IMAGES) + len(EVALUATION_IMAGES) == 24


# Growth by divisions needs a smaller start so that the final cell count
# matches the base arm's; this arm changes the topology and the initial count.
TWO_PART_ARMS = {"divide-merge"}


def test_mesh_arms_differ_from_base_along_one_axis() -> None:
    base_method, _ = ARMS["base"]
    base = asdict(base_method)
    for arm, (method, stream_fields) in ARMS.items():
        if type(method) is not type(base_method) or arm in {"base", *TWO_PART_ARMS}:
            continue
        changed = {part for part in base if asdict(method)[part] != base[part]}
        axes = len(changed) + (1 if stream_fields else 0)
        assert axes == 1, (arm, changed, stream_fields)


def test_stream_arms_change_only_their_fields() -> None:
    reference = asdict(PHOTON_FLUX_PRESETS["flux-kodim02-n500-base"][1].stream)
    for arm, (_, stream_fields) in ARMS.items():
        stream = asdict(PHOTON_FLUX_PRESETS[f"flux-kodim02-n500-{arm}"][1].stream)
        changed = {key for key in reference if stream[key] != reference[key]}
        assert changed == set(stream_fields), arm


def test_invalid_combinations_fail_before_work() -> None:
    with pytest.raises(ValueError, match="no reference density"):
        ObjectiveConfig(name="mle", reference="pilot")
    with pytest.raises(ValueError):
        OptimizerConfig(steps="newton")
    with pytest.raises(ValueError, match="fewer photons"):
        StreamConfig(expected_count=50.0, initial_count_scale=20.0)


def test_configuration_is_immutable() -> None:
    _, config = PHOTON_FLUX_PRESETS["flux-smoke"]
    with pytest.raises(AttributeError):
        config.replicates = 1  # type: ignore[misc]
    assert replace(config, replicates=3).replicates == 3
