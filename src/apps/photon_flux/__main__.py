"""Command ``python -m src.apps.photon_flux <preset> [overrides]``.

The first positional argument selects a preset from ``PHOTON_FLUX_PRESETS``
(``flux-<image>-n<count>-<arm>`` or ``flux-smoke``); dotted flags override
its fields, for example ``--replicates 8``. ``--help`` lists the presets.
"""

from __future__ import annotations

from collections.abc import Sequence

import tyro

from src.apps.photon_flux.experiment import run_experiment
from src.apps.photon_flux.presets import PHOTON_FLUX_PRESETS


def main(args: Sequence[str] | None = None) -> None:
    """Parse a preset and its overrides, then run the experiment."""
    config = tyro.extras.overridable_config_cli(
        PHOTON_FLUX_PRESETS, args=args,
        description="Recover a flux image from a sparse photon stream.")
    run_experiment(config)


if __name__ == "__main__":
    main()
