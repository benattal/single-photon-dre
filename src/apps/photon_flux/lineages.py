"""Registered configurations of the photon-flux application (the code registry).

``docs/production-configs.md`` is the human-readable registry; this module
holds the same entries for page builders and scoring scripts. An entry names
an arm, the preset pattern that implements it, the grid root holding its
runs, the commit the runs executed, and the gate that admitted it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Lineage:
    """One registered arm.

    Attributes:
        task: What the arm is registered for.
        arm: The arm name in ``presets.ARMS``.
        preset_pattern: ``flux-<image>-n<count>-<arm>`` with the arm filled in.
        grid_root: Directory whose ``<arm>/`` subdirectory holds the runs.
        commit: The commit the runs executed (their ``provenance.json``).
        status: ``accepted`` or ``reference``.
    """

    task: str
    arm: str
    preset_pattern: str
    grid_root: str
    commit: str
    status: str


LINEAGES: tuple[Lineage, ...] = ()
