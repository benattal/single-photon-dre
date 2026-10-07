# Sparse-photon flux reconstruction

[Latest status and resume point](../tracking/sparse-photon-flux.md) ·
[Concept](../concepts/sparse-photon-flux.md) ·
[Production lineage](../production-configs.md)

This workstream recovers a flux image from a very sparse photon stream (100
to 500 photons on a 512 × 512 natural image) and compares the reconstruction
with the true image. The representation is a Voronoi mesh: initialized from
the first photons of the stream, then optimized on the photons that follow
by maximum likelihood, density ratio estimation or noise contrastive
estimation. The objectives avoid closed-form integrals so that the method
applies to general representations: density ratio estimation and noise
contrastive estimation use reference samples, and maximum likelihood uses
quadrature. The mesh is compared with fixed, adaptive and Voronoi-kernel
density estimates. The [concept](../concepts/sparse-photon-flux.md) holds
the derivations. The plan is done when every method produces a 512 × 512
flux reconstruction on shared simulated photon streams, the research
questions are answered with paired standard errors against the true image,
and the best configuration is registered.

## The method in brief

### Initial Voronoi fit

The input is the $M$ photons of the initial exposure period, of duration
$T_0$, used all at once.

1. Compute their Voronoi diagram and clip it to the image. Each cell is the
   region closest to one photon, which is the cell's center.
2. Give each cell the Voronoi flux estimate $1/(T_0 \cdot \text{cell area})$:
   one photon over the cell's area and the initial exposure.
3. Take the cell corners as the mesh vertices (Voronoi vertices, the points
   where Voronoi edges meet the image boundary, and the four image corners),
   and color each corner with the mean flux of the cells that share it.
4. Build a FAISS index over the $M$ photons for point location.

The cost is $O(M \log M)$ in the $M$ photons it receives: the Voronoi
diagram has that bound, the other steps are linear, and the FAISS index is
built in $O(M \log M)$.

### What is optimized

- **Parameters**: the positions of the mesh corners (interior corners in the
  plane, boundary corners along their image edge, the image corners fixed)
  and the log-colors of the corners.
- **Field**: inside each cell, the corner colors interpolated with mean value
  coordinates, the generalization of linear interpolation to polygons. The
  field is continuous across cells and is the flux reconstruction, in the
  true image's absolute units.
- **Constraint**: cells do not overlap; they stay convex, enforced by
  limiting each step.
- **Data**: the subsequent photons, each weighted by one over the exposure
  that collected it, so that the weighted photons estimate the flux; plus
  samples from a known reference density for density ratio estimation and
  noise contrastive estimation.
- **Objective**: maximum likelihood (integral by quadrature), a density ratio
  objective with power generator $a$, or noise contrastive estimation with
  noise ratio $\nu$. Every one has its optimum at the true flux.
- **Steps**: a single gradient step per exposure period, multiple gradient
  steps, a second-order optimizer, or the ground-truth solution (the mesh
  fitted to the true image).
- **Topology**: fixed within a fit in the base method; neighbor exchanges,
  divisions and merges change it in the topology and sampler arms.

## Immediate todos

Work these in order, one at a time.

### Done

1. **Plan and repository.** This plan, its tracker and concept, and the
   initial commit of the template repository. Gate: the architecture and
   unit tests pass.
2. **Reference repository.** The adjoint branch of bidirectional radiance
   caching is a submodule at `third_party/bidirectional-radiance-caching`;
   its radiance-measure DRE concept and shared density-ratio objectives are
   the reference for the density ratio and NCE objectives here.

3. **Application scaffold.** `src/apps/photon_flux/` replaces the
   template's example application: configuration, presets, entry, and the
   workflow modules; FAISS owns every neighbor query
   (`src/apps/photon_flux/neighbors.py`); requirements are pinned; the
   contribution and project-model paragraphs of the agent files are drafted
   for the user's approval. Gate passed: the source-tree audit reports no
   findings, the architecture and unit tests pass, and `flux-smoke` runs on
   CPU.

### Open

4. **Data and photon simulator.** A download script under `scripts/install/`
   fetches the images listed in [data](#data) into `data/resources/` with a
   manifest of source URL, license and SHA-256. The simulator draws
   per-pixel Poisson counts for an initial exposure period and for
   subsequent periods of unequal durations, places photons uniformly in
   their pixels, and records each photon's period and exposure. Gates: at an
   expected count of $10^6$ the per-pixel counts pass a dispersion test
   against Poisson; over replicates the weighted photons average to the
   true flux, for equal and for unequal period durations; a repeated run with the same seed
   reproduces the stream; the sRGB decoding matches tabulated values.
5. **Evaluation harness.** Pixel-average rasterization of any estimate, the
   metrics and views of [evaluation](#evaluation), and the replicate bias and
   standard-deviation maps. Gates: the true image scores zero; a constant
   estimate reproduces its closed-form error on the gate test images.
6. **Baselines.** The concept's baseline table, each recovering the flux
   from photons weighted by one over the total exposure, with smoothing
   schedules, prequential selection, and FAISS for every neighbor query. Gates: FAISS
   neighbor sets and float64-recomputed radii match a float64 brute-force
   search on $10^4$ photons; on the Gaussian-bump test image, with the
   bandwidth constant selected against the true image, fixed KDE and
   progressive KDE with $\alpha = 2/3$ show a log-log slope of relative
   squared error against photon count within 0.1 of $-2/3$ over
   $[10^2, 10^5]$, and the raw Voronoi estimator's error stops decreasing.
   These slopes are predictions of the derivation, not tuning targets; a
   mismatch is an implementation bug to localize first.
7. **Initial Voronoi fit and mesh.** The four steps above, the mean value
   field, convexity step limiting, photon tracking, and the quadrature of
   the field. Gates: the fit's time divided by $N \log N$ stays within a
   factor of two over $N \in [10^3, 10^6]$; automatic derivatives of each
   objective term with respect to corner positions and log-colors match
   central finite differences in float64 at random states (relative
   $10^{-6}$), term by term and in total; random large steps never break
   convexity; the field equals barycentric interpolation on triangular
   cells and reproduces the linear-ramp test image; tracked photon cells
   match brute-force point location after random corner moves; the
   quadrature integral converges at its order against a fine reference.
8. **Objectives.** Maximum likelihood, the power family and NCE, with the
   uniform and pilot references and fresh reference samples at every step.
   Gates: the $a = 1$ objective with reference samples converges to the
   maximum-likelihood objective as the reference count grows, with error
   falling as its inverse square root; on a fixed mesh with the linear-ramp
   target and $10^5$ photons, every objective recovers the same corner
   colors within sampling error, and NCE's colors do not change with $\nu$;
   with corners fixed, converged maximum-likelihood colors satisfy the EM
   fixed point (KKT residual below $10^{-8}$).
9. **Optimization steps.** The four steps of
   [optimization steps](#optimization-steps) on a fixed topology. Gates: the
   ground-truth solution reaches rounding level on the constant and
   linear-ramp test images; multiple steps with corners fixed converge to
   the EM solution.
10. **Topology moves.** Neighbor exchanges, divisions at promoted photons,
    and merges, run between gradient steps. Gates: every move keeps the
    cells convex; a division leaves the field on the cut edges unchanged;
    objective-driven moves, compared on one shared reference sample set,
    never raise the objective; a promoted photon leaves the objective.
11. **Sampler.** HMC on corner positions and log-colors within a topology,
    alternated with Metropolis-Hastings neighbor exchanges and
    reversible-jump divisions and merges, for maximum likelihood and NCE.
    Gates: the Geweke joint-distribution test passes (prior draws, photons
    simulated from each draw's field, sampler steps; the marginals must stay
    at the prior); on four cells around one edge, the frequencies of its two
    exchange states match numerical integration; the energy error and the
    acceptance rate of every move are logged.
12. **Tuning images.** The ground-truth solution's error against $M$; then
    at matched photon counts the initial Voronoi fit, colors-only fits,
    corners-and-colors fits, fits with topology moves, and the sampler. This
    gives a first reading on Q1 and Q5, fixes the range of $M$, and tunes
    per-group learning rates and HMC step sizes.
13. **Main comparison.** The grid of [experiment protocol](#experiment-protocol)
    on the evaluation images. Answers Q1 to Q5.
14. **Results page and registration.** A page under `docs/pages/` built by a
    builder in `scripts/pages/`, the implementation docs, and the accepted
    configuration in [production configurations](../production-configs.md).
15. **Extensions, each with the user's approval.** Other representations
    under the same density ratio and NCE objectives, which need no integral
    of the field; color as a marked process; reflection and refraction HMC,
    so trajectories cross topology events; sequential Monte Carlo for the
    stream. Each needs an A/B comparison against the accepted base.

## Research questions

- **Q1, expressiveness.** Against the true image, how much do optimized
  corners and colors improve on the initial Voronoi fit, and how much of
  that comes from moving corners rather than refitting colors?
- **Q2, objective.** Which of maximum likelihood, the power family and NCE
  gives the lowest error, does the ordering follow the photon weights of the
  concept, and what does estimating the integral with reference samples
  ($a = 1$ DRE) cost relative to quadrature (maximum likelihood)?
- **Q3, optimization step.** How do a single gradient step, multiple steps
  and a second-order optimizer compare per photon, and how close does each
  come to the ground-truth solution?
- **Q4, baselines.** How does the best mesh arm compare with the best fixed,
  adaptive and Voronoi-kernel estimates at expected counts of 100, 200 and
  500, under prequential selection and under selection against the true
  image, and how many photons does each baseline need to match it?
- **Q5, topology and sampling.** Do topology moves lower the error relative
  to a fixed topology, and does sampling (the posterior mean, or an annealed
  chain) beat gradient fitting with greedy topology moves?

## Specification and additions

Every item of the initial direction (2026-10-07) and where the plan carries
it:

| Initial direction | In this plan |
|---|---|
| recover a flux image from 100 to 500 photons | expected counts 100, 200, 500 on 512 × 512 images |
| expressive parametric representation | the Voronoi mesh; objectives that need only point evaluations, so other representations follow (todo 15) |
| maximum likelihood, density ratio, noise contrastive estimation | the concept's objectives; maximum likelihood by quadrature |
| download relatively high-resolution images | the Kodak suite, cropped to 512 × 512 |
| per-pixel Poisson process with rate from the flux | the simulator (todo 4), over exposure periods |
| initialize the Voronoi mesh from initial photons, each photon a cell center | [initial Voronoi fit](#initial-voronoi-fit) |
| optimize from subsequent photons | the subsequent photons, weighted by their exposure |
| free vertex positions and colors, interpolated, non-overlapping | [what is optimized](#what-is-optimized) |
| Bregman generators with a known reference distribution | the power family with a uniform or pilot reference |
| single step, multiple steps, second-order optimizer, ground-truth solution | [optimization steps](#optimization-steps) |
| KDE with kernels that shrink with the photon count, consistent | fixed KDE with $h = h_0 N^{-1/6}$ |
| adaptive KDE from statistics and photon mapping | $k$-NN photon map, Abramson, progressive KDE |
| KDE with Voronoi kernels | the Voronoi estimator, its resample-smoothed form, DTFE |
| the full reconstructed flux | [evaluation](#evaluation), against the true image in absolute units, for the mesh and the KDE baselines |

Later directions (2026-10-07) are in the [rules](#rules) and todos: the
$O(N \log N)$ initial fit, FAISS, topology changes with HMC, the true image
as ground truth, natural images, cell corners as the mesh vertices, no
closed-form integrals, and the bidirectional radiance caching DRE context.

Choices this plan adds, open to the user's veto: mean value coordinates
inside cells; convexity as the non-overlap condition; corner colors
initialized from the incident cells' Voronoi estimates; the pilot reference
density; the cell-count schedule $M = M_0 \bar N^{1/3}$; prequential
selection; the specific topology moves and sampler kernels; the DTFE and
resample-smoothed baselines; unequal exposure-period durations in the
simulator with a duration-scaled learning rate; and the metric set.

## Rules

- **No closed-form integrals.** User direction (2026-10-07): "We are
  avoiding using closed form integrals so that we can use general
  representations. DRE NCE support this. MLE requires quadrature".
- **The initial fit is $O(N \log N)$.** User direction (2026-10-07): "For
  the record, the initial voronoi fit should be able to be computed in
  O(NlogN) time, where N is the number of received photons."
- **FAISS answers every neighbor query.** User direction (2026-10-07):
  "Please use FAISS for any KNN related utilities". Where a neighbor result
  enters an estimate (the photon-map radius, Voronoi cell membership, KDE
  truncation), the index is exact and distances are recomputed in float64
  from coordinates, because FAISS computes float32 squared distances by
  expansion. An approximate index is allowed only where an exact step
  corrects its answer, as the point-in-cell check and walk do for point
  location. No other neighbor search enters the code.
- **The reconstruction is compared with the true image.** User direction
  (2026-10-07): "We're comparing the reconstructed fit to the true image."
- **Flux in absolute units.** User direction (2026-10-07): "Yeah i think
  absolute units might be better, since subsequent photons might not come
  in at uniform times (e.g. same exposure period for each photon). I would
  still fit the parametric representation to flux"; "And recover flux from
  the KDE approaches". Every method, the KDE baselines included, recovers
  the flux from photons weighted by one over their exposure and is compared
  with the true image in those units.
- **The true image reaches no estimator.** Only the metrics, the
  ground-truth solution and the rows selected against the true image read
  it. Every method selects its parameters on the tuning images by
  prequential score; rows selected against the true image are reported for
  every method or for none.
- **Sample splitting.** The initial photons and promoted photons are not in
  the objective. A single gradient step per period uses each subsequent
  photon once.
- **Reference samples.** Gradient fits draw fresh reference samples at every
  step. A sampler chain uses one fixed reference set (NCE) or quadrature
  (maximum likelihood), so its potential is a fixed function.
- **Paired streams.** All arms consume the same photon streams. Photons,
  reference samples, sampler moves and evaluation draw from separate named
  domains in `src/core/utils/randomness.py`; diagnostics never draw from
  the photon domain.
- **Non-overlap comes from step limiting, valid moves and reflection**, not
  from a penalty in the objective. A regularizer or a smoothing prior
  changes the estimator and needs the user's approval and an A/B comparison.
- **Identities are tested before use.** Each identity in the concept has a
  numerical gate in the todos before an experiment relies on it.
- **One axis at a time** from the base arm, with learning rates retuned per
  objective because the objectives' curvature differs.
- **Full horizon.** A run is judged after its last exposure period;
  earlier points of a stream are readings.
- **Linear radiometry.** The true image and metrics use decoded linear flux
  in floating point, never 8-bit or clipped values.

## Optimization steps

The subsequent photons arrive in exposure periods of durations $\tau_b$.
A single gradient step per period weights that period's photons by
$1/\tau_b$ and scales the learning rate by $\tau_b / \bar\tau$, with
$\bar\tau$ the mean duration: the period's estimate is unbiased with
variance proportional to $1/\tau_b$, so this is inverse-variance weighting,
and every photon pulls equally. Steps on all photons received so far weight
each by one over their total exposure. Corner positions are measured in
units of the initial mean photon spacing $1/\sqrt{M}$, so one learning rate
suits every image.

| Step | After each period |
|---|---|
| Single gradient step | one Adam step on the period's photons, per-group step sizes for positions and log-colors decayed as $\eta_0 (1 + t/t_0)^{-1/2}$ and scaled by the period's duration; each photon used once |
| Multiple gradient steps | $K \in \lbrace 4, 16 \rbrace$ Adam steps on all photons received so far |
| Second-order optimizer | L-BFGS iterations on all photons received so far; Fisher scoring on the log-colors as a variant |
| Ground-truth solution | corners and colors fitted to the true image; the best the mesh can represent, a reference rather than an estimator |

**Topology arms** add moves to the gradient steps every $J$ periods:
neighbor exchanges, triggered by edge length or by the objective;
divisions that promote arriving photons to cell centers, by independent
thinning with a known probability per period, so that $M$ follows
$M_0 N^{1/3}$; and objective-driven merges.

**Sampler arms** run the chain on all subsequent photons once the stream
has ended, starting from the base arm's gradient fit, for maximum likelihood
and NCE. Each reports either the posterior mean of the field over thinned
samples after burn-in (rasterized at 256² and interpolated to 512²) or the
final state of an anneal to $\eta = 8$. The step size adapts during burn-in;
the other sampler constants are not selected, because a prequential score
would need one chain per period.

The prequential score is the Poisson log-likelihood of each period's
photons, given its exposure, under the estimate fitted before the period
arrives, $\sum_i \log\big(\tau_b F(x_i)\big) - \tau_b \int F$, with the
integral by quadrature. Summed over the stream, it is a held-out score that needs no
photons beyond the stream, and it applies to every baseline (each photon
scored under the estimate from the photons before it) and to the sampler
(through the posterior mean).

## Data

The images are natural images with dense structure; only the photon
observations are sparse.

- **Images**: the 24 images of the Kodak Photo CD Photo Sampler (the Kodak
  Lossless True Color Image Suite), from the Purdue mirror at 3072 × 2048
  RGB with a D65 white point (source, rights statement and checksums in
  `data/kodak/README.md`). Each is sRGB-decoded to linear RGB, reduced to
  luminance $Y = 0.2126 R + 0.7152 G + 0.0722 B$, center-cropped to
  2048 × 2048, and box-averaged to 512 × 512.
- **Split**: two images are tuning images; the other 22 are evaluation
  images.
- **Test images for the gates**: a constant, a linear ramp and a Gaussian
  bump, analytic and rasterized by exact pixel integration. They check the
  implementation and enter no comparison.

## Evaluation

Every method returns its flux estimate as a function on the image. The
harness rasterizes it to $512 \times 512$ pixel averages: exactly by
error-function products for Gaussian kernels; by $4 \times 4$ supersampling
for the piecewise-constant Voronoi estimate and $2 \times 2$ for its
resample-smoothed form; and by one sample per pixel otherwise, which changes
a mesh's error by $7 \times 10^{-7}$ relative to $4 \times 4$. It compares the
estimate with the true image in the same units:

- **relative squared error** against the true image at every level of a
  $2 \times 2$ box pyramid from $512^2$ down to $16^2$; the full-resolution
  value is the headline, and the curve shows the scale below which detail is
  unresolved;
- **bias and standard-deviation maps** over the replicate streams, whose
  integrated squares split the expected error into bias and variance;
- **photon efficiency**: for each method at an expected count of 500, the
  count the prequential-selected fixed KDE needs to reach the same error,
  read from its consistency curve up to $10^5$.

The registered views are the true image, one replicate's reconstruction,
the replicate mean, and the signed difference on a symmetric scale with its
range printed, all under one display scale derived from the true image; mesh
methods add their mesh overlaid on the reconstruction. When a result looks
wrong, these views and per-term probes localize it before any new metric is
added.

## Experiment protocol

- **Replicates**: 64 photon streams per image and expected count, seeds 0
  to 63, shared by every arm; the sampler and ground-truth arms, which cost
  about a minute per replicate, use the first 16. Comparisons report the
  mean paired difference against the base arm over shared streams, with a
  standard error clustered by image. Streams are cached on disk by
  configuration and seed.
- **Counts**: expected counts $\bar N \in \lbrace 100, 200, 500 \rbrace$,
  each a separate simulation, with an initial period of expected count
  $M_0 \bar N^{1/3}$;
  baselines also run the consistency sweep to $10^5$. Within-stream error
  curves are readings of the dynamics.
- **Selection**: every method's constants by prequential score on the
  tuning images; selection against the true image on the evaluation images
  reported as a separate row for every method.
- **Axes**, varied one at a time from the base arm: representation ($M_0$;
  corners free or fixed); objective (maximum likelihood; power
  $a \in \lbrace 1, 1.5, 2 \rbrace$; NCE with $\nu \in \lbrace 1, 4, 16, 64
  \rbrace$; uniform or pilot reference); optimization step (single,
  multiple, second order); exposure periods (equal or unequal durations;
  expected photons per period); topology (none, exchanges by
  length, exchanges by objective, divisions and merges); fitting (gradient
  or sampler, posterior mean or anneal); per-group learning rates, swept for
  every objective.
- **Compute**: each fit has a few hundred parameters and photons; replicates
  run batched on one GPU under the standing authorization, and the gates run
  on CPU in float64.

## Method as deployed

Nothing is deployed yet. The base arm that the first implementation targets
is the initial Voronoi fit of an initial period with an expected
$4 \bar N^{1/3}$ photons (19, 23 and 32 at expected counts of 100, 200 and
500), mean value
interpolation of log-parameterized corner colors, free corners under
convexity step limiting, a fixed topology, maximum likelihood with its
integral by quadrature, and a single Adam step per subsequent exposure
period, with durations varying log-uniformly over a factor of 16 and 4
expected photons at the mean duration, per-group step sizes, and the
learning rate scaled by each period's duration. Presets will follow the
pattern `flux-<image>-n<count>-<arm>`; the registry in todo 3 fixes the
names.

## Completion criteria

1. The gates of todos 4 to 11 pass and are covered by unit or integration
   tests.
2. Error curves against the true image, with paired standard errors, exist
   for every baseline and mesh arm on every evaluation image at expected
   counts of 100, 200 and 500, with 64 replicates.
3. Q1 to Q5 are answered with paired differences and standard errors, and
   each answer lists the in-method parameters that were tried.
4. A results page shows the registered views for the base arm, the best
   arm and the best baseline of each family.
5. The concept matches the implementation, the code has an implementation
   document, and the accepted configuration is in production
   configurations.
