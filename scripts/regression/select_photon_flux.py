"""Select every arm's constants by prequential score on the tuning images.

Usage:

    python scripts/regression/select_photon_flux.py --output outputs/selection/selection.json \
        [--arm base --arm kde ...] [--count 100 --count 200 --count 500] [--replicates 8] [--workers 24]

Writes one JSON entry per arm and count (see ``src/apps/photon_flux/selection.py``).
The selected constants are then copied into ``SELECTED`` in
``src/apps/photon_flux/presets.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])

from src.apps.photon_flux.presets import ARMS, COUNTS  # noqa: E402
from src.apps.photon_flux.selection import candidates, run_selection, write_selection  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True)
    parser.add_argument("--arm", action="append")
    parser.add_argument("--count", action="append", type=int)
    parser.add_argument("--replicates", type=int, default=8)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    arms = args.arm or [arm for arm in ARMS if candidates(arm)]
    results = run_selection(arms, args.count or list(COUNTS), args.replicates, args.workers)
    write_selection(results, Path(args.output))
    for entry in results:
        print(f"{entry['arm']:20s} n{entry['count']:<4d} -> {entry['selected']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
