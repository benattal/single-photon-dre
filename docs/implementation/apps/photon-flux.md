# Photon-flux application

`src/apps/photon_flux/` recovers a flux image from a sparse photon stream.
The mathematics is in the [concept](../../concepts/sparse-photon-flux.md);
the work and its gates are in the [plan](../../plans/sparse-photon-flux.md).

| File | Contents |
|---|---|
| `config.py` | frozen dataclasses: `StreamConfig` (initial count, at least 100; final count; checkpoints), the method types (`InitialFitMethod`, `MeshGradientMethod`, `FeatureMeshMethod`, `GridFieldMethod`, `MixtureFieldMethod`, `DeepPriorMethod`, `SelectedFieldMethod`, `MeshSamplerMethod`, `GroundTruthMethod`, `BaselineMethod`) and their parts, `FieldTrainingConfig`, `PriorMetaConfig`, `EvaluationConfig`, `PhotonFluxExperimentConfig` |
| `presets.py` | `PHOTON_FLUX_PRESETS`, every `flux-<image>-<arm>` plus `flux-smoke`; `ARMS` (method and stream overrides per arm), `SUPERSAMPLE`, and `SELECTED` (constants chosen on the tuning images) |
| `data.py` | true images: Kodak loading (sRGB decoding, luminance, crop, box averaging) and the analytic gate images; training photographs (DIV2K) and their random crops, for the deep prior's meta-learned initialization only |
| `photons.py` | `simulate_stream`: one per-pixel Poisson exposure, cut at the final photon; `PhotonStream` (arrival order, flux estimates, fixed-count `batches`); the on-disk stream cache |
| `neighbors.py` | every nearest-neighbor query, through FAISS (exact indexes with float64 distances, or HNSW seeds) |
| `mesh.py` | `CornerMesh`; the initial Voronoi fit; the mean value field and its quadrature (PyTorch); location; convexity limits; neighbor exchange, division and merge; rasterization |
| `objectives.py` | maximum likelihood, the power family and NCE as functions of field evaluations; uniform and pilot reference densities |
| `fitting.py` | `MeshFitter`, the gradient workflow over fixed-count batches (single step, several steps per batch, steps on all photons, L-BFGS, exact EM colors; Adam or momentum SGD; topology rounds; checkpoint snapshots; prequential score); `em_colors`; `fit_ground_truth` |
| `features.py` | the feature mesh: `FeatureField` (corner features on the GPU, mean value interpolation on the host, a tiny-cuda-nn CutlassMLP decoder, fp32), its least-squares start at the initial Voronoi fit, `FeatureMeshFitter` (the `MeshFitter` lifecycle with the field evaluation, parameter step and recorded state replaced), `rasterize_features` |
| `field_fitting.py` | the lifecycle of fields fitted from the first photon: the `Field` protocol, `FieldFitter` (fixed-count batches, unbiased exposure weighting, DRE, NCE or quadrature MLE, Adam with decaying rates, ramped EMA, cumulative prequential score), `log_flux` (exp or softplus output with a learned log-scale), `rasterize_field` |
| `grid_field.py` | the feature grid: `GridField` (tiny-cuda-nn grid encoding and CutlassMLP, learned log-scale, fp32 on the GPU), `fit_grid_field` |
| `mixture_field.py` | the Gaussian feature mixture: `MixtureField` (centers on a grid, learned shapes and magnitudes, features from a hash grid at the centers, FAISS nearest centers, MLP after accumulation), `fit_mixture_field` |
| `deep_prior.py` | the deep image prior: `SkipNetwork` (encoder-decoder with skips), `DeepPriorField` (fixed random input, bilinear point reads, fp32 convolutions with TF32 off, stored initializations stamped with the architecture), `fit_deep_prior`, `meta_train` (Reptile over online fits on training photographs) |
| `sampler.py` | `MeshPosterior`, `MeshSampler`: HMC with reflection off the convexity boundary, neighbor exchanges, reversible-jump divisions and merges; `sample_mesh` |
| `baselines.py` | the kernel-family baselines (each with a schedule that makes it consistent; the Voronoi family's photons per cell `kappa = max(1, kappa0 * N ** gamma)`), their pixel averages and prequential scores |
| `evaluation.py` | relative squared error and its pyramid, replicate maps, the registered views |
| `experiment.py` | `run_experiment`: replicate pool, the workflow table, `FIELD_FITS` (the fit of each field type), per-stream scale selection (`run_selected_field`), per-checkpoint metrics and artifacts; `run_jobs` for selection |
| `selection.py` | candidate grids and prequential selection on the tuning images |
| `lineages.py` | the code registry of accepted configurations |
| `__main__.py` | `python -m src.apps.photon_flux <preset> [overrides]` |

## Conventions

- **Units.** Positions are on the unit square; arrays are indexed
  `[row, column]` with `x = column / resolution`, `y = row / resolution`.
  Flux is photons per unit area per unit time. Under the default
  `exposure` weighting each photon of a batch has unit weight and the
  reference or integral term is multiplied by the batch's duration, so
  every step is an unbiased Bregman step (concept: unbiased weighting);
  the `earlier-flux` weighting (each photon `(n / t_n) / k`) is kept as a
  comparison only. Baselines weight the first `n` photons by `1 / t_n`.
  Every reconstruction is in the true image's units.
- **Checkpoints.** A run scores its reconstruction at every checkpoint
  (100 to 500 photons by default); batches never span a checkpoint.
- **Workflows.** The method's type selects the workflow through
  `experiment.WORKFLOWS`; inside a workflow, string fields such as
  `ObjectiveConfig.name` select a component from a table once, before the
  loop.
- **Random domains**, one set per replicate seed: `photons` (the stream),
  `references` (reference samples), `moves` (promotions, topology
  candidates, sampler moves), `ground-truth`, `baseline`, `prior` (the
  deep prior's input and initial weights); meta-training draws its
  photographs, crops and stream seeds from `meta`. Arms run on the same
  seed see the same stream. GPU fields are not bitwise reproducible
  (atomic adds in their backward passes); compare them on several
  streams.
- **Convexity.** Every corner displacement passes through
  `mesh.limit_displacement`; topology moves check the cells they change.
- **Workers.** Replicates run in a pool of single-threaded processes
  (`workers`); results do not depend on the worker count.

## Artifacts

Each run writes `outputs/<preset>_<timestamp>_<job>/` with `config.json`,
`provenance.json`, `metrics.json` (per-replicate error pyramids at every
checkpoint, prequential scores when selecting, statistics, and their means
and standard errors), `maps.npz` (true image, replicate mean and standard
deviation, saved reconstructions, at the final checkpoint) and `views.png`.

## Commands

```bash
python scripts/install/download_kodak.py
python -m src.apps.photon_flux flux-smoke
python -m src.apps.photon_flux flux-kodim02-base --replicates 8 --workers 8
python scripts/regression/select_photon_flux.py --output outputs/selection/selection.json
python scripts/regression/run_photon_flux_grid.py --output-root outputs/grid
python scripts/regression/run_photon_flux_convergence.py --output-root outputs/convergence
python scripts/figures/animate_photon_flux.py --arm base --arm kde --image kodim05
python scripts/figures/convergence_strip_photon_flux.py --image kodim05 --field "grid-dre-a1:4=Hash grid" --field "prior-dre-a1-r512:16=Deep image prior"
python scripts/install/download_div2k.py
python scripts/regression/meta_train_photon_flux_prior.py --output outputs/prior-meta/<name>
python -m src.apps.photon_flux --help
```
