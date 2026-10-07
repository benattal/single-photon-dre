# Sparse-photon flux reconstruction

[Latest status and resume point](../tracking/sparse-photon-flux.md) ·
[Concept](../concepts/sparse-photon-flux.md) ·
[Production lineage](../production-configs.md)

This workstream recovers a full-resolution flux image from a stream of 100 to
500 photons, fewer than one photon per five hundred pixels of a 512 × 512
image. The proposed estimator is a triangle mesh whose vertices start at the
first photons of the stream (each one the center of its Voronoi cell) and
whose vertex positions, vertex values and topology are then fitted to the
photons that follow. The mesh is fitted by maximum likelihood, by density
ratio estimation with several Bregman generators, and by noise contrastive
estimation; by gradient schedules with and without topology moves; and by
Hamiltonian Monte Carlo with topology moves. It is compared with fixed,
adaptive and Voronoi-kernel density estimates. The
[concept](../concepts/sparse-photon-flux.md) holds the derivations this plan
relies on. The plan is done when every method produces a 512 × 512 flux
reconstruction on a shared set of simulated photon streams, the research
questions below are answered with paired standard errors, and the best
configuration is registered.

## Immediate todos

Work these in order, one at a time.

### Done

1. **Plan and repository.** This plan, its tracker and concept, and the
   initial commit of the template repository. Gate: the architecture and
   unit tests pass.

### Open

2. **Application scaffold.** Replace the template's `example` application
   with a `photon_flux` application (`src.apps.photon_flux`: config, presets,
   entry) and update `scripts/infra/check_source_tree.py`, the architecture
   and application docs, the concept map, and `requirements.txt` (PyTorch
   for float64 automatic differentiation, SciPy for Delaunay construction,
   FAISS for neighbor search, Pillow for image I/O). One module owns the
   FAISS indexes and every neighbor query. Draft the contribution and
   project-model paragraphs of the agent files for the user's approval.
   Gate: the source-tree audit, architecture and unit tests pass, and a
   smoke preset runs on CPU.
3. **Data and photon simulator.** A download script under `scripts/install/`
   fetches the images listed in [data](#data) into `data/resources/` with a
   manifest of source URL, license and SHA-256; the synthetic controls are
   generated in code. The simulator follows the concept's observation model.
   Gates: at an expected count of $10^6$ the per-pixel counts pass a
   dispersion test against Poisson; the per-pixel construction and the
   i.i.d. stream construction agree in distribution; a repeated run with the
   same seed reproduces the stream; the sRGB decoding matches tabulated
   values.
4. **Evaluation harness.** Pixel-average rasterization of any estimate, the
   metrics and views of [evaluation](#evaluation), and the replicate bias and
   standard-deviation maps. Gates: the ground truth scores zero on every
   metric; a mesh's closed-form integral equals the sum of its rasterized
   pixels to a relative $10^{-6}$; the uniform estimate reproduces the
   closed-form error of a constant on each control.
5. **Baselines.** The concept's baseline table, with smoothing schedules,
   prequential selection, and FAISS for every neighbor query. Gates: FAISS
   neighbor sets and float64-recomputed radii match a float64 brute-force
   search on $10^4$ photons; on the Gaussian-bump control with the oracle
   bandwidth constant, fixed KDE and progressive KDE with $\alpha = 2/3$ show
   a log-log slope of relative squared error against $n$ within 0.1 of
   $-2/3$ over $n \in [10^2, 10^5]$, and the raw Voronoi estimator's error
   stops decreasing. These slopes are predictions of the derivation, not
   tuning targets; a mismatch is an implementation bug to localize first.
6. **Mesh representation and initial fit.** The P1 and P0 forms, the
   closed-form integral and mass matrix, flip-free step limiting, DTFE
   initialization, deposition, and FAISS-seeded point location. Gates:
   automatic derivatives of each objective term with respect to positions
   and log-values match central finite differences in float64 at random
   states (relative $10^{-6}$), term by term and in total; random large steps
   never invert a triangle; the P1 mesh reproduces the linear-ramp control to
   rounding error; the initial fit's time divided by $N \log N$ stays within
   a factor of two over $N \in [10^3, 10^6]$ received photons.
7. **Objectives.** The generator family, the uniform and pilot references,
   and the exact and sampled reference terms. Gates: the UKL objective with a
   uniform reference and exact integral equals the normalized Poisson
   log-likelihood to float64 precision; sampled reference terms agree with
   exact ones within three standard errors over 1,000 draws; on a fixed mesh
   with the linear-ramp target and $n = 10^5$, every generator recovers the
   same vertex values within sampling error.
8. **Gradient schedules.** S1, SK, S2, S∞ and the oracle fit of
   [arms](#arms), on a fixed topology. Gates: S∞ with the UKL generator
   reaches the EM fixed point (KKT residual below $10^{-8}$) and with the LS
   generator the mass-matrix solve; the oracle fit drives the error to
   rounding level on the constant and ramp controls.
9. **Topology moves in gradient fits.** Delaunay and objective-driven edge
   flips, births at promoted photons, and objective-driven deaths, run
   between gradient steps. Gates: no move produces an inverted triangle; a
   birth leaves the rasterized estimate unchanged to rounding error;
   objective-driven flips and deaths never raise the objective; a promoted
   photon leaves the objective.
10. **Sampler.** HMC on positions and log-values within a topology,
    alternated with Metropolis-Hastings flips and reversible-jump births and
    deaths, targeting the concept's generalized posterior for UKL and NCE.
    Gates: the Geweke joint-distribution test passes (prior draws, photons
    simulated from each draw's mesh, sampler steps; the parameter marginals
    must stay at the prior); on a four-vertex toy, the frequencies of its two
    triangulations match numerical integration; the energy error and the
    acceptance rate of every move type are logged.
11. **Capacity, position and topology controls.** On the controls and tuning
    images: the oracle error against the site count $M$; then at matched $n$
    the deposition estimate, values-only fits, values-plus-positions fits,
    fits with topology moves, and the sampler. This answers Q1 and Q5 on
    simple inputs, fixes the range of $M$, and tunes per-group learning rates
    and HMC step sizes.
12. **Main comparison.** The grid of [experiment protocol](#experiment-protocol)
    on the evaluation images. Answers Q2 to Q5.
13. **Results page and registration.** A page under `docs/pages/` built by a
    builder in `scripts/pages/`, the implementation docs, and the accepted
    configuration in [production configurations](../production-configs.md).
14. **Extensions, each with the user's approval.** Color as a marked
    process; natural-neighbor interpolation; reflection and refraction HMC,
    so trajectories cross Delaunay events instead of waiting for discrete
    flips; sequential Monte Carlo for the stream. Each one changes the method
    and needs an A/B comparison against the accepted base.

## Research questions

- **Q1, expressiveness.** At a matched photon count, does optimizing vertex
  positions lower the error compared with optimizing values on the fixed
  initial mesh, and compared with the zero-optimization deposition estimate?
- **Q2, objective.** Which generator, reference distribution and
  reference-term evaluation give the lowest error at $n \le 500$, and does
  the ordering follow the photon weights $w(r)$ of the concept?
- **Q3, schedule.** Does single-pass fitting (S1) beat fitting the
  accumulated photons (SK, S2, S∞), as the concept's well-posedness argument
  predicts once positions are free, and does the bounded NCE objective
  narrow that gap?
- **Q4, baselines.** How does the best mesh arm compare with the best fixed,
  adaptive and Voronoi-kernel estimates at $n \in \lbrace 100, 200, 500
  \rbrace$, under prequential and under oracle selection, and how many
  photons does each baseline need to match it?
- **Q5, topology and sampling.** Do topology moves lower the error relative
  to a fixed topology, and does sampling (the posterior mean, or an annealed
  chain) beat gradient fitting with greedy topology moves?

## Rules

- **The initial fit is $O(N \log N)$.** User direction (2026-10-07): "For
  the record, the initial voronoi fit should be able to be computed in
  O(NlogN) time, where N is the number of received photons." The concept's
  cost section gives the construction; todo 6 gates it.
- **FAISS answers every neighbor query.** User direction (2026-10-07):
  "Please use FAISS for any KNN related utilities". Where a neighbor result
  enters an estimate (the photon-map radius, Voronoi cell membership, KDE
  truncation), the index is exact and the distances are recomputed in
  float64 from coordinates, because FAISS computes float32 squared distances
  by expansion. An approximate index (HNSW) is allowed only where an exact
  step corrects its answer, as the walk does for point location. No other
  neighbor search (SciPy or scikit-learn trees, brute-force distance
  matrices) enters the code.
- **Shape and scale are separate.** Every method estimates the normalized
  density $\hat p$; the flux scale is the photon count $n$ for every method.
  Estimates are normalized before scoring and the factor is logged.
- **Paired streams.** All arms consume the same photon streams. Photons,
  initialization, reference samples, sampler moves and evaluation draw from
  separate named domains in `src/core/utils/randomness.py`; diagnostics
  never draw from the photon domain.
- **Sample splitting.** Photons that are sites, at initialization or by
  promotion, are not in the objective. S1 uses each supervising photon once.
- **The ground truth reaches no estimator.** Only the metrics, the oracle
  rows and the capacity control read it.
- **Selection is fair.** Every method selects its parameters on the tuning
  images by prequential log-likelihood. Oracle-selected rows are reported for
  every method or for none.
- **Non-overlap comes from step limiting, valid moves and reflection**, not
  from a penalty in the objective. A regularizer or a smoothing prior changes
  the estimator and needs the user's approval and an A/B comparison.
- **Samplers use exact reference terms** and only the UKL and NCE
  generators, whose generalized posteriors the concept shows are proper.
  Step-size adaptation stops at the end of burn-in.
- **Identities are tested before use.** Each identity in the concept has a
  numerical gate in the todos above before an experiment relies on it.
- **One axis at a time** from the base arm, with learning rates retuned per
  objective because the objectives' curvature differs.
- **Full horizon.** A run is judged at its final photon count; earlier
  points of a stream are readings.
- **Linear radiometry.** References and metrics use decoded linear flux in
  floating point, never 8-bit or clipped values.

## Arms

Supervising photons arrive in batches of $B$ after the $M$ sites, with
$M = M_0 n^{1/3}$ as derived in the concept. Positions are measured in units
of the initial mean site spacing $1/\sqrt{M}$, so one learning rate suits
every image.

| Schedule | After each batch |
|---|---|
| S1, single step | one Adam step on the new batch, per-group step sizes for positions and log-values decayed as $\eta_0 (1 + t/t_0)^{-1/2}$; each photon used once |
| SK, multiple steps | $K \in \lbrace 4, 16 \rbrace$ Adam steps on all photons seen so far |
| S2, second order | L-BFGS iterations on all photons seen so far; Fisher scoring on the log-values as a variant |
| S∞, converged | the values-only empirical optimum on all photons seen, by EM or the mass-matrix solve |
| Oracle | values and positions fitted to the true $p$; the representation's capacity ceiling, a control rather than an estimator |

**Topology arms** add moves to S1 and SK every $J$ batches: Delaunay flips
(the mesh stays the dual of the Voronoi diagram of the current sites) or
objective-driven flips; births that promote arriving photons to sites so
that $M$ follows $M_0 n^{1/3}$; and objective-driven deaths.

**Sampler arms** run the chain on all photons seen so far, warm-started as
batches arrive, for the UKL and NCE generators. Each reports two estimates:
the posterior mean of $p_\theta$ over thinned samples after burn-in, and the
final state of an anneal that raises $\eta$ to a final value selected by
prequential score.

The prequential score scores each batch under the model fitted before it
arrives, $-\frac{1}{B}\sum_i \log \hat p(x_i)$. Averaged over the stream it
is an honest held-out estimate of the population log-loss, uses no photons
beyond the stream, and applies to every baseline (each photon scored under
the estimate from the photons before it) and to the sampler (the posterior
predictive density).

## Data

- **Controls**, analytic and rasterized by exact pixel integration: a
  constant; a linear ramp, which lies in the P1 span for any triangulation;
  a Gaussian bump; a disk with a 10:1 edge; and a few point-like sources on
  a background 1,000 times dimmer.
- **Natural images**: the Kodak Lossless True Color Image Suite (24 images
  of 768 × 512, released by Eastman Kodak for unrestricted usage, hosted at
  r0k.us/graphics/kodak), center-cropped to 512 × 512, sRGB-decoded to
  linear RGB, and reduced to luminance $Y = 0.2126 R + 0.7152 G + 0.0722 B$.
- **High dynamic range**: one public-domain NASA astronomy image at
  512 × 512, with its license recorded at download.
- **Split**: two Kodak images are tuning images; six other Kodak images and
  the astronomy image are evaluation images, chosen for a range of smooth
  regions, edges and texture. The controls serve the gates and the controls
  of todo 11.

## Evaluation

Every method returns $\hat p$ as a function on $\Omega$. The harness
rasterizes it to $512 \times 512$ pixel averages: by polygon clipping for P0
and P1, by error-function products for Gaussian kernels, and by $8 \times 8$
stratified supersampling with a stated tolerance otherwise. Sampler arms
average the rasterized samples. The full flux reconstruction
$\hat\phi = n\, \hat p / T$ is saved for every run.

The metric set is deliberately small:

- **relative squared error** of the pixel-averaged $\hat p$ against $p$ at
  every level of a $2 \times 2$ box pyramid from $512^2$ down to $16^2$; the
  full-resolution value is the headline, and the curve shows the scale
  below which detail is unresolved;
- **KL divergence** $\mathrm{KL}(p \,\Vert\, \hat p)$ against the ground
  truth on a 4× supersampled grid, the population log-loss up to the
  entropy of $p$;
- **bias and standard-deviation maps** over the replicate streams, whose
  integrated squares split the expected error into bias and variance;
- **photon efficiency**: for each method at $n = 500$, the number of photons
  the prequential-selected fixed KDE needs to reach the same error, read
  from its consistency curve up to $n = 10^5$.

The registered views are the reference, one replicate's prediction, the
replicate mean, and the signed difference on a symmetric scale with its
range printed, all under one reference-derived exposure; mesh methods add
their mesh overlaid on the prediction. When a result looks wrong, these
views and per-term probes localize it before any new metric is added.

## Experiment protocol

- **Replicates**: 64 photon streams per image and photon count, seeds 0 to
  63, shared by every arm. Comparisons report the mean paired difference
  against the base arm and its standard error.
- **Photon counts**: $n \in \lbrace 100, 200, 500 \rbrace$ for every method,
  each a separate run; baselines also run the consistency sweep to
  $n = 10^5$. Within-stream error curves are readings of the dynamics.
- **Selection**: every method's constants by prequential score on the
  tuning images; oracle selection on the evaluation images reported as a
  separate row for every method.
- **Axes**, varied one at a time from the base arm: representation (P1 or
  P0; $M_0$; positions free or fixed); objective (generator; reference;
  exact or sampled reference term; $\nu \in \lbrace 1, 4, 16, 64 \rbrace$;
  $\alpha \in \lbrace 0.25, 0.5 \rbrace$); schedule (S1, SK, S2, S∞, batch
  size $B$); topology (none, Delaunay flips, objective-driven flips, births
  and deaths); fitting (gradient or sampler, posterior mean or anneal);
  per-group learning rates, swept for every objective.
- **Compute**: each fit has a few hundred parameters and photons; replicates
  run batched on one GPU under the standing authorization, and the gates run
  on CPU in float64.

## Method as deployed

Nothing is deployed yet. The base arm that the first implementation targets
is a P1 mesh on the Delaunay triangulation of the first $M = 8 n^{1/3}$
photons plus 16 fixed boundary vertices, log-parameterized vertex values
initialized by DTFE, free interior positions under flip-free step limiting,
a fixed topology, the UKL objective (maximum likelihood) with a uniform
reference and the exact integral, and the S1 schedule with batches of
$B = 4$ photons and per-group Adam step sizes. Presets will follow the
pattern `flux-<image>-n<count>-<arm>`; the registry in todo 2 fixes the
names.

## Completion criteria

1. The gates of todos 3 to 10 pass and are covered by unit or integration
   tests.
2. Error curves with paired standard errors exist for every baseline and
   mesh arm on every evaluation image at $n \in \lbrace 100, 200, 500
   \rbrace$, with 64 replicates.
3. Q1 to Q5 are answered with paired differences and standard errors, and
   each answer lists the in-method parameters that were tried.
4. A results page shows the registered views for the base arm, the best
   arm and the best baseline of each family.
5. The concept matches the implementation, the code has an implementation
   document, and the accepted configuration is in production
   configurations.
