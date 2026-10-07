# Sparse-photon flux reconstruction

[Latest status and resume point](../tracking/sparse-photon-flux.md) ·
[Concept](../concepts/sparse-photon-flux.md) ·
[Production lineage](../production-configs.md)

This workstream recovers a flux image from a very sparse photon stream (100
to 500 photons on a 512 × 512 natural image) and compares the reconstruction
with the true image. The representation is a Voronoi mesh built from the
first photons of the stream (100 by default, at least 100), then optimized on
the photons that follow, in small batches, by maximum likelihood, density
ratio estimation or noise contrastive estimation. The objectives avoid
closed-form integrals so that the method applies to general
representations: density ratio estimation and noise contrastive estimation
use reference samples, and maximum likelihood uses quadrature. The mesh is
compared with fixed, adaptive and Voronoi-kernel density estimates at 100,
200, 300, 400 and 500 photons, and every method is checked to converge as
the photon count grows. The [concept](../concepts/sparse-photon-flux.md)
holds the derivations. The plan is done when every method produces 512 × 512
flux reconstructions on shared simulated streams at every checkpoint, the
research questions are answered with paired standard errors against the true
image, and the best configuration is registered.

## The method in brief

### Initial Voronoi fit

The input is the first $M$ photons of the stream ($M = 100$ by default, a
free parameter with minimum 100), used all at once; their exposure $t_M$ is
the arrival time of the $M$-th photon.

1. Compute their Voronoi diagram and clip it to the image. Each cell is the
   region closest to one photon, which is the cell's center.
2. Give each cell the Voronoi flux estimate $1/(t_M \cdot \text{cell area})$:
   one photon over the cell's area and the exposure.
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
  limiting each corner's step.
- **Data**: the later photons in batches of a fixed number $k$ of photons.
  Given its size, a batch is $k$ independent draws from the normalized flux;
  each photon is weighted by $W/k$, where $W$ is the flux estimated from all
  earlier photons (their count over the elapsed time), so the weights are
  bounded and carry the absolute scale. Density ratio estimation and NCE add
  samples from a known reference density.
- **Objective**: maximum likelihood (integral by quadrature), a density ratio
  objective with power generator $a$, or noise contrastive estimation with
  noise ratio $\nu$. Every one has its optimum at the true flux.
- **Steps**: one gradient step per batch of one photon in the base arm (the
  setting the user named first); larger batches, several steps per batch,
  steps on all photons so far, L-BFGS, the exact maximum-likelihood colors
  per batch, and momentum SGD as the other arms; the ground-truth solution
  (the mesh fitted to the true image) as the reference.
- **Topology**: fixed within a fit in the base method; neighbor exchanges,
  divisions and merges change it in the topology and sampler arms.

## Immediate todos

Work these in order, one at a time.

### Done

1. **Plan and repository.** This plan, its tracker and concept, and the
   initial commit of the template repository.
2. **Reference repository.** The adjoint branch of bidirectional radiance
   caching is a submodule at `third_party/bidirectional-radiance-caching`;
   its radiance-measure DRE concept and shared density-ratio objectives are
   the reference for the density ratio and NCE objectives here.
3. **Application scaffold.** `src/apps/photon_flux/` replaces the
   template's example application; FAISS owns every neighbor query
   (`src/apps/photon_flux/neighbors.py`); the contribution and project-model
   paragraphs of the agent files are drafted for the user's approval.
4. **Data and photon simulator.** Gates passed: Poisson dispersion at $10^6$
   photons; weighted photons average to the true flux; seeds reproduce;
   sRGB decoding.
5. **Evaluation harness.** Gates passed: the true image scores zero; a
   constant reproduces its closed-form error.
6. **Baselines.** Gates passed: FAISS neighbors and float64 radii equal brute
   force; fixed and progressive KDE slopes -0.651 and -0.642 against $-2/3$
   over $[10^2, 10^5]$ photons; the raw Voronoi estimate's tail slope -0.025.
7. **Initial Voronoi fit and mesh.** Gates passed: derivatives of every
   objective match central differences to $10^{-6}$, total and reference
   term; random large steps keep every cell convex; mean value coordinates
   are barycentric on triangles and reproduce the ramp; tracked cells equal
   exhaustive location; the quadrature converges; time over $N \log N$
   within a factor of 1.63 for $N = 10^3$ to $10^6$.
8. **Objectives.** Gates passed: the sampled $a = 1$ reference term
   converges to the quadrature integral as $R^{-1/2}$; every objective's
   population gradient vanishes at the true flux; EM reaches a KKT residual
   below $10^{-8}$; at $10^5$ photons every objective recovers the ramp
   colors within sampling error; NCE's colors at $\nu = 1$ and $\nu = 64$
   differ by a median 0.0014 at $10^5$ photons and 0.0007 at $10^6$.
9. **Optimization steps.** Gates passed: the ground-truth fit reaches
   $3.6 \times 10^{-10}$ (constant) and $6.3 \times 10^{-11}$ (ramp); Adam with
   fixed corners reaches the EM colors.
10. **Topology moves.** Gates passed: exchanges, divisions and merges keep
    cells convex (merges remove the edge's reflex corners); divisions keep
    the cut edges' field; promoted photons leave the objective;
    objective-driven moves never raise it.
11. **Sampler.** Gates passed: a merge exactly inverts a division and the
    log proposal ratios cancel; an exchange is undone by the opposite turn;
    an exchange-only chain visits states in proportion to the posterior;
    the Geweke test ($z = -1.17$, $-0.86$).

### Open

12. **Redesign to the user's protocol.** An initial mesh of the first
    $M \ge 100$ photons; streams of exactly 500 photons scored at 100, 200,
    300, 400 and 500; fixed-count batches weighted by the earlier flux
    estimate; the new step programs and momentum SGD. Gate: the unit and
    architecture tests pass under the new stream; every arm runs.
13. **Selection.** Every arm's constants by prequential score on the tuning
    images (learning rates; L-BFGS iterations; baseline smoothing), then a
    second stage on the base arm and the best objective over the decay
    horizon, Adam's moment rates and the step-limit fraction.
14. **Main comparison.** The grid of [experiment protocol](#experiment-protocol)
    on the evaluation images. Answers Q1 to Q5.
15. **Convergence as $N$ grows.** Each objective's base arm, the
    corner-growing arm and the baselines on streams of $10^3$, $10^4$ and
    $10^5$ photons, with batches scaled so each stream has a few hundred
    steps. Gate: every method's error decreases with $N$; the fixed-mesh
    arms level off near the ground-truth solution of their mesh, and the
    KDEs and the corner-growing arm keep decreasing.
16. **Animations.** For every optimization-based arm and every KDE
    baseline, on a few evaluation images: the reconstruction (with the mesh)
    and its error every few photons from 100 to 500.
17. **Results page and registration.** A page under `docs/pages/` built by a
    builder in `scripts/pages/`, the implementation docs, and the accepted
    configuration in [production configurations](../production-configs.md).
18. **Extensions, each with the user's approval.** Other representations
    under the same density ratio and NCE objectives, which need no integral
    of the field; among them, meshes whose edges are smooth Bézier curves,
    and sets of curves turned into an image by Poisson reconstruction (with
    the flux of such a representation still to be defined); color as a
    marked process; reflection and refraction HMC; sequential Monte Carlo
    for the stream. Each needs an A/B comparison against the accepted base.

## Research questions

- **Q1, expressiveness.** Against the true image, how much do optimized
  corners and colors improve on the initial Voronoi fit as photons arrive,
  how much of that comes from moving corners rather than refitting colors,
  and how does the initial count $M$ trade off?
- **Q2, objective.** With one gradient step per small batch, which of
  maximum likelihood, the power family and NCE gives the lowest error, does
  the ordering follow the photon weights of the concept, and what does
  estimating the integral with reference samples ($a = 1$ DRE) cost
  relative to quadrature (maximum likelihood)?
- **Q3, optimization step.** How do batch size, several steps per batch,
  steps on all photons so far, L-BFGS, the exact colors and momentum SGD
  compare, and how close does each come to the ground-truth solution?
- **Q4, baselines.** How does the best mesh arm compare with the best fixed,
  adaptive and Voronoi-kernel estimates at 100 to 500 photons, and how many
  photons does the fixed KDE need to match it?
- **Q5, topology and sampling.** Do topology moves lower the error relative
  to a fixed topology, and does sampling (the posterior mean, or an annealed
  chain) beat gradient fitting?

## Specification and additions

Every item of the initial direction (2026-10-07) and where the plan carries
it:

| Initial direction | In this plan |
|---|---|
| recover a flux image from 100 to 500 photons | an initial mesh of 100 photons, scored at 100 to 500 photons |
| expressive parametric representation | the Voronoi mesh; objectives that need only point evaluations, so other representations follow (todo 18) |
| maximum likelihood, density ratio, noise contrastive estimation | the concept's objectives; maximum likelihood by quadrature |
| download relatively high-resolution images | the Kodak suite, cropped to 512 × 512 |
| per-pixel Poisson process with rate from the flux | the simulator |
| initialize the Voronoi mesh from initial photons, each photon a cell center | [initial Voronoi fit](#initial-voronoi-fit) |
| optimize from subsequent photons | fixed-count batches of the later photons |
| free vertex positions and colors, interpolated, non-overlapping | [what is optimized](#what-is-optimized) |
| Bregman generators with a known reference distribution | the power family with a uniform or pilot reference |
| single step, multiple steps, second-order optimizer, ground-truth solution | [optimization steps](#optimization-steps) |
| KDE with kernels that shrink with the photon count, consistent | fixed KDE with $h = h_0 N^{-1/6}$ |
| adaptive KDE from statistics and photon mapping | $k$-NN photon map, Abramson, progressive KDE |
| KDE with Voronoi kernels | the Voronoi estimator, its resample-smoothed form, DTFE |
| the full reconstructed flux | [evaluation](#evaluation), against the true image in absolute units |

Later directions (2026-10-07) are in the [rules](#rules) and todos: the
$O(N \log N)$ initial fit, FAISS, topology changes with HMC, the true image
as ground truth, natural images, cell corners as the mesh vertices, no
closed-form integrals, the bidirectional radiance caching DRE context,
absolute flux units, results up to 500 photons, the initial count of at
least 100, fixed-count batches, the optimizer parameters to explore, small
batches with one step as the focus, convergence tests as $N$ grows,
animations, and further representations.

Choices this plan adds, open to the user's veto: mean value coordinates
inside cells; convexity as the non-overlap condition; corner colors
initialized from the incident cells' Voronoi estimates; the pilot reference
density; batch weights from the earlier flux estimate; prequential
selection; the specific topology moves and sampler kernels; the DTFE and
resample-smoothed baselines; and the metric set.

## Rules

- **No closed-form integrals.** User direction (2026-10-07): "We are
  avoiding using closed form integrals so that we can use general
  representations. DRE NCE support this. MLE requires quadrature".
- **The initial fit is $O(N \log N)$.** User direction (2026-10-07): "For
  the record, the initial voronoi fit should be able to be computed in
  O(NlogN) time, where N is the number of received photons."
- **FAISS answers every neighbor query.** User direction (2026-10-07):
  "Please use FAISS for any KNN related utilities". Where a neighbor result
  enters an estimate, the index is exact and distances are recomputed in
  float64 from coordinates; an approximate index is allowed only where an
  exact step corrects its answer, as the walk does for point location.
- **The reconstruction is compared with the true image, in absolute flux
  units.** User directions (2026-10-07): "We're comparing the reconstructed
  fit to the true image."; "I would still fit the parametric representation
  to flux"; "And recover flux from the KDE approaches".
- **Results stay within 500 photons; convergence is checked beyond.** User
  directions (2026-10-07): "The goal was to produce results with up to 500
  total photons"; "I would also run some tests as N-> infinity as well to
  make sure the different methods converge. Comparison occurs at low photons
  though."
- **The initial mesh has at least 100 photons.** User directions
  (2026-10-07): "I asked you to construct the initial mesh from the first
  100 photons"; "This can also be a free parameter. Please use 100 as the
  minimum for now."
- **Batches have a fixed photon count.** User direction (2026-10-07): "I'd
  prefer fixed photon counts". A batch's photons are weighted by the earlier
  flux estimate over the batch size; one over a batch's own duration would
  be unbounded (its mean is infinite for one-photon batches).
- **Small batches with one step per batch are the focus.** User direction
  (2026-10-07): "what i am most interested in re: MLE/DRE/NCE is smaller
  photon batches with one gradient descent step per batch. Other things
  can/should be tried".
- **The true image reaches no estimator.** Only the metrics and the
  ground-truth solution read it; every method selects its parameters on the
  tuning images by prequential score.
- **Sample splitting.** The initial photons and promoted photons are not in
  the objective; a promoted batch's kept photons carry the
  Horvitz-Thompson weight $W / (k (1 - \pi))$.
- **Reference samples.** Gradient fits draw fresh reference samples at every
  step. A sampler chain uses one fixed reference set (NCE) or quadrature
  (maximum likelihood), so its potential is a fixed function.
- **Paired streams.** All arms consume the same photon streams. Photons,
  reference samples, sampler moves and evaluation draw from separate named
  domains in `src/core/utils/randomness.py`.
- **Non-overlap comes from step limiting, valid moves and reflection**, not
  from a penalty in the objective. A regularizer or a smoothing prior
  changes the estimator and needs the user's approval and an A/B comparison.
- **Identities are tested before use; one axis at a time** from the base
  arm, with learning rates retuned per arm.
- **Full horizon.** A run is judged at its checkpoints after the stream has
  been processed; earlier points are readings.
- **Linear radiometry.** The true image and metrics use decoded linear flux
  in floating point, never 8-bit or clipped values.

## Optimization steps

Batches are $k$ consecutive photons after the initial ones, cut at the
checkpoints; each photon is weighted by $W/k$ with $W$ the flux from all
earlier photons. Corner positions are measured in units of the initial mean
photon spacing $1/\sqrt{M}$; step sizes decay as $(1 + t/t_0)^{-1/2}$ over the
batch index $t$.

| Arm | After each batch |
|---|---|
| base | one Adam step on a one-photon batch |
| batch-4, batch-16 | one Adam step on a batch of 4 or 16 photons |
| batch-1x4, batch-4x4 | four Adam steps on a batch of 1 or 4 photons |
| multiple-k4, multiple-k16 | 4 or 16 Adam steps on all photons so far (batches of 4) |
| lbfgs | L-BFGS iterations on all photons so far (batches of 4), each corner's step limited separately |
| exact, exact-colors | one position step (none for exact-colors), then the maximum-likelihood colors on all photons so far by EM with the corners fixed (batches of 4) |
| momentum | one momentum-SGD step on a one-photon batch, on the objective divided by $W$ |
| ground-truth | corners and colors fitted to the true image; the best the mesh can represent, a reference rather than an estimator |

**Topology arms** add moves every 20 batches: neighbor exchanges by edge
length or by the objective; divisions that promote arriving photons to cell
centers so that the cell count follows $M (n/M)^{1/3}$; objective-driven
merges.

**Sampler arms** run the chain on all later photons once the stream has
ended, starting from the base arm's fit, for maximum likelihood and NCE;
each reports the posterior mean (rasterized at 256² and interpolated) or the
final state of an anneal to $\eta = 8$, at the final checkpoint only.

The prequential score is the Poisson log-likelihood of each batch on its
time interval under the estimate fitted before it, summed over the stream;
it applies to every baseline (with batches of 4) and is computed only in
selection runs.

## Data

The images are natural images with dense structure; only the photon
observations are sparse.

- **Images**: the 24 images of the Kodak Photo CD Photo Sampler (the Kodak
  Lossless True Color Image Suite), from the Purdue mirror at 3072 × 2048
  RGB with a D65 white point (source, rights statement and checksums in
  `data/kodak/README.md`). Each is sRGB-decoded to linear RGB, reduced to
  luminance $Y = 0.2126 R + 0.7152 G + 0.0722 B$, center-cropped to
  2048 × 2048, and box-averaged to 512 × 512.
- **Split**: kodim01 and kodim24 are tuning images; the other 22 are
  evaluation images.
- **Test images for the gates**: a constant, a linear ramp and a Gaussian
  bump, analytic and rasterized by exact pixel integration.

## Evaluation

Every method returns its flux estimate as a function on the image. The
harness rasterizes it to $512 \times 512$ pixel averages: exactly by
error-function products for Gaussian kernels; by $4 \times 4$ supersampling
for the piecewise-constant Voronoi estimate and $2 \times 2$ for its
resample-smoothed form; and by one sample per pixel otherwise, which changes
a mesh's error by $7 \times 10^{-7}$ relative to $4 \times 4$. At every
checkpoint it reports:

- **relative squared error** against the true image at every level of a
  $2 \times 2$ box pyramid from $512^2$ down to $16^2$; the full-resolution
  value is the headline (it depends strongly on the image: a constant image
  scores 0.23 on kodim01 and 0.71 on kodim15);
- **bias and standard-deviation maps** over the replicate streams at the
  final checkpoint;
- **photon efficiency**: for each method at 500 photons, the count at which
  the fixed KDE reaches the same error on its own 100-to-500 curve, divided
  by 500 (below 100 or above 500 outside that range).

The registered views are the true image, one replicate's reconstruction with
its mesh, the replicate mean, and the signed difference on a symmetric scale
with its range printed, under one display scale from the true image.

## Experiment protocol

- **Replicates**: 16 photon streams per evaluation image (352 paired streams
  per arm), seeds 0 to 15, shared by every arm; the sampler and
  ground-truth arms use the first 8. Comparisons report the mean paired
  difference against the base arm over shared streams, with a standard error
  clustered by image. Streams are cached on disk by configuration and seed.
- **Checkpoints**: 100, 200, 300, 400 and 500 photons within each stream
  (from the initial count on, for the initial-count arms).
- **Selection**: 4 streams on each tuning image per candidate.
- **Axes**, varied one at a time from the base arm: initial count (100, 150,
  200); corners free or fixed; objective (maximum likelihood; power
  $a \in \lbrace 1, 1.5, 2 \rbrace$; NCE with $\nu \in \lbrace 1, 4, 16, 64
  \rbrace$; uniform or pilot reference); batch size and steps per batch;
  steps on all photons so far; L-BFGS; exact colors; momentum SGD;
  topology; sampling.
- **Compute**: replicates run in a pool of single-threaded CPU workers under
  the standing authorization; a base run takes about 30 s.

## Method as deployed

Nothing is deployed yet. The base arm is the initial Voronoi fit of the
first 100 photons, mean value interpolation of log-parameterized corner
colors, free corners under per-corner convexity limits, a fixed topology,
maximum likelihood with its integral by quadrature, and one Adam step per
one-photon batch with per-group step sizes chosen by selection. Presets are
`flux-<image>-<arm>`.

## Completion criteria

1. The gates of todos 4 to 12 pass and are covered by unit or integration
   tests.
2. Error curves against the true image at 100 to 500 photons, with paired
   standard errors, exist for every baseline and mesh arm on every
   evaluation image.
3. Q1 to Q5 are answered with paired differences and standard errors, and
   each answer lists the in-method parameters that were tried.
4. The convergence gate of todo 15 passes or its failures are explained.
5. Animations exist for every optimization-based arm and KDE baseline.
6. A results page shows the registered views for the base arm, the best
   arm and the best baseline of each family.
7. The concept matches the implementation, the code has an implementation
   document, and the accepted configuration is in production
   configurations.
