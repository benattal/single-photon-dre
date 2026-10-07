# Sparse-photon flux reconstruction

This repository recovers a flux image from a very sparse photon stream (100
to 500 photons on a 512 x 512 natural image) and compares the reconstruction
with the true image. The representation is a mesh initialized as the Voronoi
diagram of the first photons; its corner positions and corner colors
(interpolated linearly across each cell) are optimized on the photons that
follow by maximum likelihood, density ratio estimation or noise contrastive
estimation, and compared with fixed, adaptive and Voronoi-kernel density
estimates. The [plan](docs/plans/sparse-photon-flux.md) and the
[concept](docs/concepts/sparse-photon-flux.md) describe the method; the
[tracker](docs/tracking/sparse-photon-flux.md) holds the current state.

The repository follows a research template: agent guidance in `CLAUDE.md`
and `AGENTS.md`, conventions under `docs/style/`, and one application,
`src/apps/photon_flux/`.

## Repository layout

```text
src/            core/ shared contracts, apps/<application>/ vertical slices
data/           tracked small inputs; large assets ignored (DATA.md)
scripts/        role-based tools (scripts/README.md)
tests/          architecture/, unit/, integration/
docs/           the documentation site source (docs/index.md)
logs/           ignored logs; README keeps the directory
outputs/        ignored run artifacts
third_party/    baselines and vendored code
```

## Installation

```bash
bash scripts/install/install_venv.sh
source venv/bin/activate
python scripts/install/download_kodak.py     # the 24 true images, ~430 MB
```

See [environments](docs/environments/index.md) for cluster setup.

## Running

```bash
python -m src.apps.photon_flux flux-smoke
python -m src.apps.photon_flux flux-kodim02-n500-base
python -m src.apps.photon_flux --help          # lists the presets
sbatch scripts/launchers/train_slurm.sh photon_flux flux-kodim02-n500-base
```

Each run writes `outputs/<preset>_<YYYYmmdd_HHMMSS>_<job>/` with the resolved
`config.json`, `provenance.json` (commit, dirty state, host), and its
artifacts.

## Checks

```bash
python scripts/infra/check_source_tree.py
python -m compileall -q src scripts tests
python -m pytest tests/architecture tests/unit
python -m pytest tests/integration
bash scripts/infra/build_docs.sh
```

## Documentation

Start at [docs/index.md](docs/index.md), or build the site with
`bash scripts/infra/build_docs.sh` and open
`docs/pages/documentation/index.html`.
