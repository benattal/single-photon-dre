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

Work these in order, one run at a time (user direction, 2026-10-07: "Run
things sequentially, also, not all at once"). Gate numbers and readings
are in the [tracker](../tracking/sparse-photon-flux.md).

### Done

1. Plan, repository, reference submodule (adjoint branch), application
   scaffold, FAISS neighbors.
2. Simulator, evaluation harness, mesh, objectives, optimization steps,
   topology moves, sampler: gates passed.
3. Redesign to the user's protocol: initial mesh of the first $M \ge 100$
   photons, 500-photon streams scored at 100 to 500, fixed-count batches.
4. Consistent baselines: every baseline's smoothing shrinks with $N$ (the
   Voronoi family holds $\kappa_0 N^\gamma$ photons per cell); gate
   `baseline-consistency` passed; adaptive KDE with $k$-NN widths and a
   small-kernel KDE added.
5. Feature mesh and feature grid implemented (concept sections of the same
   names), with tiny-cuda-nn; animations and galleries on kodim05.

### Open

6. **Unbiased gradients everywhere** (user directions, 2026-10-07: "The
   *gradients* that we get from NCE/DRE should be *unbiased*. The bias in
   MLE should only come from the quadrature estimate"; "Please take a look
   at the third party bidirectional-radiance-caching theory. If we use a
   bregman generator, we can build an unbiased estimator for the loss/loss
   gradient"; "Our gradients need to be unbiased, even for small photon
   counts. So even if it performs worse, that's the approach we want to
   use"). In the reference repository's Bregman form the target enters only
   linearly, through the photon term, so the gradient is unbiased for every
   generator when the photon term estimates the flux measure without bias
   and the reference density is fixed for the step. The weighting
   `exposure` does this: unit photon weights, the reference (or integral)
   term times the batch's duration, NCE's reference scale from the field's
   current scale. It is the default for the feature grid and mixture;
   (a) a Monte Carlo gate that the expected step equals the population
   gradient at one-photon batches; (b) the A/B against the previous
   weighting on 8 streams (done: equal or better for the grid, the mixture
   and the color mesh); (c) the same weighting for the color and feature
   meshes (done; parity of the old arm verified); (d) retune the learned
   approaches under the new weights (user direction: "Please tune the
   parameters for the DRE/NCE/MLE based approaches"): grid done (defaults
   best at 500 photons; 4 photons per step and finest level 256 at large
   counts: kodim05 0.067 and kodim23 0.019 at 5e5 photons); Gaussian
   mixture 0.507 to 0.470 (softplus, width 2, rates halved); feature mesh
   0.492; color mesh 0.528 at 4 photons per step. Chosen on kodim05; on
   kodim23 and the tuning images the cross-validated KDE leads at 500
   photons (kodim23 0.162 against 0.22). (e) Per-stream scale selection by
   prequential likelihood (user decision, 2026-10-08: "Per-stream scale"):
   field candidates at several scales on the same stream, the highest
   cumulative prequential score reported at each checkpoint; A/B against
   the fixed settings on 4 images.
7. **Fair and stronger baselines** (user direction, 2026-10-07: "I am
   honestly quite puzzled as to why the feature approaches seem to do
   better than KDE"; "I don't buy that the comparisons are exhaustive at
   this point"). (a) Oracle sweeps
   (`scripts/probes/probe_baseline_oracle.py`): each baseline's smoothing
   constant against the true image over 8 streams of kodim05 and kodim23
   at 100, 300 and 500 photons, beside the learned arms on the same
   streams. Reading (kodim05, 8 streams, 500 photons): oracle KDE 0.459,
   cross-validated KDE 0.461, best grid setting (finest level 128) 0.471;
   every tuned method sits just above the image's floor of 0.452. The
   comparisons use the best setting of each family (user direction:
   "Again, why are you using feature grid dre a=1 as a point of
   comparison, when this is not the best approach with the feature
   grid?"; "KDE lscv seems to be the best. Why isn't that used for
   inset/convergence comparisons?"). (b) Adaptive KDE with a far wider range
   of kernel sizes: Abramson's sensitivity exponent up to 1 and small-$k$
   widths. (c) Other approaches, all consistent: cross-validated
   bandwidths (`kde-lscv`), per-pixel progressive photon mapping (`ppm`),
   multiscale Poisson intensity by penalized dyadic partitions (`rdp`),
   and next diffusion KDE (Botev). (d) Every comparison shows the final
   500-photon reconstructions beside the true image with no overlays, and
   their differences (user direction: "No overlays on the predicted
   images"), in addition to the animations.
8. **Learned representations converge on real images** (user direction:
   "They absolutely should"; "At the moment, error increases after a
   certain amount of training"; "please use a real image for comparisons
   here, to evaluate convergence error. A plot as you have shown it (on a
   synthetic bump image) is absolutely not sufficient"). Control
   `scripts/verify/verify_learned_convergence.py`: streams to
   $2 \times 10^4$ photons on kodim05, kodim23 and kodim15, with the
   baselines on the same streams; the bump image is only a sanity check.
   The error must keep falling toward each representation's least-squares
   fit to the true image. Levers if it does not: the rate decay exponent
   $\kappa$ in $(1/2, 1]$, EMA, more reference samples per step, the
   decoder rate.
9. **Feature grid at about 500 photons** (user direction: "Reasonable
   performance for ~500 photons" and "A solution that converges as number
   of photons -> infinity"; no burn-in). DRE and NCE are the main
   objectives (they need no integral of the field); arms with 256 and 1024
   reference samples per step (user suggestion), EMA, finest resolution.
10. **Gaussian feature mixture** (user direction, 2026-10-07: "unstructured
   points + associated features"; "point centers initialized at grid
   centers, but are optimizable, and have optimizable covariance
   matrices/gaussian weights, as well as magnitudes"; "at query time, use
   fast KNN to get nearby points, get (unnormalized) sum, feed through nn
   with tcnn"; "Basically, a feature-mixture-of-gaussians, with centers
   initialized at grid centers, covariances initialized reasonably").
   "Btw for the mixture of Gaussian approach, I want the features for each
   Gaussian to be grounded in an underlying hash grid (queried based on the
   point position from the hash grid). The MLP head occurs after
   accumulation from the KNN though, not when getting the feature".
   Gaussians on a 64 x 64 grid of centers, each with a learned center,
   Cholesky covariance (initial standard deviation one spacing) and
   magnitude; its feature is the hash grid queried at its center; at a
   query point the k = 16 nearest centers (FAISS) contribute their
   magnitude-weighted Gaussian times their feature, and the MLP decodes the
   unnormalized sum to the log-flux (`src/apps/photon_flux/mixture_field.py`).
   A first version with free per-Gaussian features reached 0.58 to 0.63 on
   kodim05 at 500 photons (untuned), no better than a constant image; it is
   kept only as that reading.
   Fitted from the first photon by DRE and NCE, like the feature grid, and
   held to the same two goals (about 500 photons; convergence on real
   images).
11. **Deep image prior** (user direction, 2026-10-08: "I would also like
    you to try a deep image prior, fitted online using DRE/NCE/MLE. That may
    give stronger priors for fewer photons. Initializing with something
    pertained/meta learned could also be good"). A convolutional generator
    (an encoder-decoder with skips) maps a fixed random input to a flux
    image; the field at a point is the bilinear interpolation of that image,
    scaled by a learned level, so DRE and NCE need only point evaluations
    and MLE integrates the image. Fitted online from the first photon with
    the same fixed-count batches and unbiased weighting as the grid and the
    mixture; the network's architecture is the prior. (a) Random
    initialization: DRE, NCE and MLE at 500 photons on the four images,
    beside the KDE and the other learned fields, with convergence to large
    counts. (b) A meta-learned initialization (Reptile or a pretrained
    generator) trained only on images outside the evaluation set, then the
    same comparison. Status 2026-10-08: (a) done. `deep_prior.py`, full
    fp32 convolutions, rate 3e-4 chosen on kodim05; at 500 photons level
    with the grid and mixture on all four images (kodim23 0.218, KDE
    0.162); converges at 512 pixels (kodim05 0.114, kodim23 0.025 at 5e5)
    more slowly than the KDE (0.051, 0.018). (b) running: Reptile over
    online fits on the DIV2K training photographs
    (`scripts/regression/meta_train_photon_flux_prior.py`), validated on the
    tuning images; then the 8-stream comparison from the meta-learned
    initialization. Open: runs are not bitwise reproducible (atomic adds in
    the backward passes of grid sampling, upsampling and reflection
    padding); the capacity reference for the slower convergence.
12. **Color mesh flux level.** One-photon Adam steps leave the color mesh
   at 0.66 to 0.70 of the true mean flux; the feature mesh and grid do
   not drift. Probe `scripts/probes/probe_photon_flux_level.py`: Adam's
   moment rates and epsilon, EMA, momentum SGD as a comparison only (user
   direction: keep Adam).
13. **Selection and main comparison.** Every arm's constants by prequential
    score on the tuning images, then the
    [experiment protocol](#experiment-protocol) on the evaluation images
    with replicates. Answers Q1 to Q5.
14. **Convergence as $N$ grows** for every method, streams to $10^5$
    photons (`scripts/regression/run_photon_flux_convergence.py`). The
    deep prior's capacity probe (`scripts/probes/probe_prior_capacity.py`)
    shows that the same network and schedule reach about 0.01 on kodim05
    with the exact target, against 0.114 from 500,000 photons: the online
    fits are limited by unaveraged gradient noise (an effective sample far
    below $N$), not by capacity or schedule; the grid's capacity (0.0005)
    against its 0.067 says the same. Lever to test on every field: iterate
    averaging over a growing window. The EMA ramp's window is about a ninth
    of the steps until the cap `ema_decay` binds; earlier tests capped it
    at 0.99 or 0.999 (100 or 1000 steps), and 0.9999 keeps it growing
    through a 31k-step strip with no code change. Then the step-size
    exponent.
15. **Results page and registration**, with the animations, and the
    accepted configuration in
    [production configurations](../production-configs.md). User direction
    (2026-10-09): "Please re-structure the web page to highlight the visual
    and numerical comparisons between (a) the best KDE method, (b) the best
    deep image prior method, (c) the best grid ngp method -- showing
    convergence from 500-500k photons. Remove other fill content. At the
    top, state the main takeaway (which is, I believe that cross-validated
    KDE performs the best, though I could be wrong)". The page
    (`scripts/pages/build_photon_flux_board.py`) computes its tables from
    the stored results and checks the takeaway against them (done,
    2026-10-09: the KDE is most accurate everywhere tested). Open: one
    figure with the three methods' reconstructions on one stream
    (`scripts/figures/convergence_strip_photon_flux.py --field ...`), and
    convergence on more images and streams.
16. **Extensions, each with the user's approval**: meshes with Bézier
    edges, curves integrated by Poisson reconstruction (flux still to be
    defined), and others.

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
| expressive parametric representation | the Voronoi mesh; objectives that need only point evaluations, so other representations follow (the feature mesh, grid, Gaussian mixture and deep prior; todo 16) |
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
4. The convergence gate of todo 14 passes or its failures are explained.
5. Animations exist for every optimization-based arm and KDE baseline.
6. A results page shows the registered views for the base arm, the best
   arm and the best baseline of each family.
7. The concept matches the implementation, the code has an implementation
   document, and the accepted configuration is in production
   configurations.
