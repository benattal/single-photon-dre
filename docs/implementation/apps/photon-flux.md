# Photon-flux application

`src/apps/photon_flux/` recovers a flux image from a sparse photon stream.
The mathematics is in the [concept](../../concepts/sparse-photon-flux.md);
the work and its gates are in the [plan](../../plans/sparse-photon-flux.md).

| File | Contents |
|---|---|
| `config.py` | frozen dataclasses: `StreamConfig`, the method types (`InitialFitMethod`, `MeshGradientMethod`, `MeshSamplerMethod`, `GroundTruthMethod`, `BaselineMethod`) and their parts, `EvaluationConfig`, `PhotonFluxExperimentConfig` |
| `presets.py` | `PHOTON_FLUX_PRESETS`, every `flux-<image>-n<count>-<arm>` plus `flux-smoke`; `ARMS` (method and stream overrides per arm) and `SELECTED` (constants chosen on the tuning images) |
| `data.py` | true images: Kodak loading (sRGB decoding, luminance, crop, box averaging) and the analytic gate images |
| `photons.py` | `simulate_stream`: per-pixel Poisson counts over an initial period and subsequent periods of unequal durations |
| `neighbors.py` | every nearest-neighbor query, through FAISS (exact indexes with float64 distances, or HNSW seeds) |
| `mesh.py` | `CornerMesh`; the initial Voronoi fit; the mean value field and its quadrature (PyTorch); location; convexity limits; neighbor exchange, division and merge; rasterization |
| `objectives.py` | maximum likelihood, the power family and NCE as functions of field evaluations; uniform and pilot reference densities |
| `fitting.py` | `MeshFitter`, the gradient workflow (single step, multiple steps, L-BFGS, topology rounds, prequential score); `fit_ground_truth` |
| `sampler.py` | `MeshPosterior`, `MeshSampler`: HMC with reflection off the convexity boundary, neighbor exchanges, reversible-jump divisions and merges; `sample_mesh` |
| `baselines.py` | the kernel-family baselines, their pixel averages and prequential scores |
| `evaluation.py` | relative squared error and its pyramid, replicate maps, the registered views |
| `experiment.py` | `run_experiment`: replicate pool, the workflow table, metrics and artifacts |
| `__main__.py` | `python -m src.apps.photon_flux <preset> [overrides]` |

## Conventions

- **Units.** Positions are on the unit square; arrays are indexed
  `[row, column]` with `x = column / resolution`, `y = row / resolution`.
  Flux is photons per unit area per unit time; photons are weighted by one
  over the exposure they are pooled with, so every reconstruction is in the
  true image's units.
- **Workflows.** The method's type selects the workflow through
  `experiment.WORKFLOWS`; inside a workflow, string fields such as
  `ObjectiveConfig.name` select a component from a table once, before the
  loop.
- **Random domains**, one set per replicate seed: `exposure` and `photons`
  (the stream), `references` (reference samples), `moves` (promotions,
  topology candidates, sampler moves), `ground-truth`, `baseline`. Arms run
  on the same seed see the same stream.
- **Convexity.** Every corner displacement passes through
  `mesh.limit_displacement`; topology moves check the cells they change.
- **Workers.** Replicates run in a pool of single-threaded processes
  (`workers`); results do not depend on the worker count.

## Artifacts

Each run writes `outputs/<preset>_<timestamp>_<job>/` with `config.json`,
`provenance.json`, `metrics.json` (per-replicate error pyramids, prequential
scores, statistics, and their means and standard errors), `maps.npz` (true
image, replicate mean and standard deviation, saved reconstructions) and
`views.png` (true image, one reconstruction with its mesh, replicate mean,
signed difference).

## Commands

```bash
python scripts/install/download_kodak.py
python -m src.apps.photon_flux flux-smoke
python -m src.apps.photon_flux flux-kodim02-n500-base --replicates 8 --workers 8
python -m src.apps.photon_flux --help
```
