# Sparse-photon flux reconstruction

The goal is to recover a flux image from a very sparse stream of 100 to 500
photons on a 512 × 512 image, and to compare the reconstruction with the
true image. The image itself has dense structure; only the photon
observations are sparse. Kernel density estimates either fix one smoothing
scale everywhere, which blurs edges and leaves dark regions noisy, or take
their scale from the photons themselves (nearest-neighbor and Voronoi
estimates), which adapts to density but keeps a variance that does not fall
as photons arrive. The method here fits an expressive parametric
representation instead, optimized by maximum likelihood, density ratio
estimation or noise contrastive estimation. The representation is a mesh
initialized as the Voronoi diagram of the first photons, whose corner
positions and corner colors are optimized on the photons that follow.

The method avoids closed-form integrals of the representation, so that it
applies to general representations. Density ratio estimation and noise
contrastive estimation need only point evaluations: their integrals are
expectations under a known reference distribution, estimated with reference
samples. Maximum likelihood needs the integral of the field, which is
computed by quadrature. The formulation follows the density-ratio
construction of the bidirectional radiance caching repository
(`third_party/bidirectional-radiance-caching`, adjoint branch, the
radiance-measure DRE concept and the shared density-ratio objectives), in
which the target is a measure estimated by weighted samples. Here each
photon is weighted by one over the exposure that collected it, so the
weighted photons estimate the flux in absolute units, and every method, the
kernel density estimates included, recovers the flux. The work that
implements it is the [sparse-photon flux plan](../plans/sparse-photon-flux.md).

## Observation model

The image domain $\Omega$ is the unit square, divided into $512 \times 512$
pixels, with area measure $\lambda$. The flux $L(x) \ge 0$ is the true image
in absolute units, photons per unit area per unit time: its linear
luminance times a fixed rate. Over an exposure of length $T$ each pixel's
count is

$$
K_{\mathrm{pix}} \sim \mathrm{Poisson}\left( T \int_{\mathrm{pix}} L(x)\, dx \right),
$$

independently across pixels; each photon is uniform within its pixel and its
arrival time uniform on $[0, T]$. The stream is the first $N = 500$ photons
in arrival order; $t_n$ denotes the arrival time of the $n$-th.

The first $M$ photons (at least 100) build the initial mesh, with exposure
$t_M$. The later photons arrive in batches of a fixed number $k$. Given its
size, a batch's photons are $k$ independent draws from the normalized flux
$L / \int L$, whatever their timing, so the absolute scale must come from a
count over a time. A batch's own duration cannot provide it: the batch ends
at a photon's arrival, so its duration is Gamma-distributed and one over it
overestimates the flux by $k/(k-1)$, with infinite mean for $k = 1$. Each
photon of a batch starting after photon $n$ is instead weighted by

$$
w = \frac{W_n}{k}, \qquad W_n = \frac{n}{t_n},
$$

the flux estimated from all earlier photons, so that
$\sum_{i \in \text{batch}} w\, g(x_i)$ estimates $\int g L\, d\lambda$ up to
the noise of $W_n$, with bounded weights. Photons pooled over the stream are
weighted by the current flux estimate over their number. Every method fits
the flux from weighted photons and is compared with the true image in its
absolute units, at the checkpoints 100, 200, 300, 400 and 500 photons.

With 500 photons the mean spacing between photons is
$512/\sqrt{500} \approx 23$ pixels, so no estimator resolves detail much
finer than that; the available gains are in placing resolution where the
image has structure and in getting levels right between photons. The
initial mesh is noisy in both of its parts: its corners come from photon
positions, which are random, and its colors from a few photons each.
Optimizing corners and colors on the subsequent photons is what reduces
this noise.

## The initial Voronoi fit

The initial fit computes a colored mesh from the first $M$ photons
$x_1, \ldots, x_M$, all at once:

1. **Voronoi diagram.** Compute the Voronoi diagram of $x_1, \ldots, x_M$
   and clip it to $\Omega$. Cell $V_i$ is the region closer to $x_i$ than to
   any other initial photon, so each photon is the center of its cell.
2. **Cell flux.** Give each cell the Voronoi flux estimate
   $1 / (t_M\, |V_i|)$: one photon over the cell's area and the exposure
   $t_M$. The cell values integrate to $M / t_M$, the initial estimate of
   the total flux.
3. **Corners and their colors.** The mesh vertices are the cell corners:
   the Voronoi vertices, where three cells meet; the points where Voronoi
   edges meet the image boundary; and the four image corners. Each corner's
   color is the mean flux of the cells that share it.
4. **Location index.** Build a FAISS index over $x_1, \ldots, x_M$. Until
   the corners move, the cell containing any point is the cell of its
   nearest initial photon.

The fit costs $O(M \log M)$. The Voronoi diagram has that bound (worst case
for Fortune's sweep and for divide and conquer). Clipping, cell areas and
corner colors cost $O(M)$ in total, because the diagram has $O(M)$ edges,
and building the FAISS index costs $O(M \log M)$.

## What is optimized

The field is defined on the mesh. Within a cell with corners
$v_1, \ldots, v_m$ in counterclockwise order and colors
$c_k = e^{u_k}$, the colors are interpolated with mean value coordinates
(Floater):

$$
F_\theta(x) = \sum_{k=1}^{m} c_k\, \varphi_k(x), \qquad \varphi_k(x) = \frac{w_k(x)}{\sum_{l} w_l(x)}, \qquad w_k(x) = \frac{\tan(\alpha_{k-1}/2) + \tan(\alpha_k/2)}{\lVert v_k - x \rVert},
$$

where $\alpha_k$ is the angle at $x$ subtended by the edge from $v_k$ to
$v_{k+1}$. Mean value coordinates are linear interpolation generalized to
polygons: they equal barycentric coordinates on a triangle, reproduce
linear fields, and are linear along each edge, so the field is continuous
across cells.

The optimized parameters $\theta$ are:

- the position $v_k$ of every interior corner, in the plane;
- the position of every boundary corner, along its image edge (the four
  image corners stay fixed);
- the log-color $u_k$ of every corner.

The initial photons place the mesh and are not parameters. Within one fit
the topology (which corners bound which cells) is fixed;
[topology changes](#topology-changes) alter it between fits or inside the
sampler. Cells must not overlap: they stay convex. The signed area of each
consecutive corner triple is quadratic in the step length, so the largest
step a triple allows before its angle reaches $\pi$ is a root of a
quadratic; every corner in a triple that a step would close moves 0.8 of
that largest step, repeated until no triple closes, while the other corners
move their full step. Convex cells sharing edges inside the fixed image boundary do
not overlap, and mean value coordinates are positive inside convex cells, so
positive colors give a positive field.

Because $F_\theta(x_i)$ is continuous and piecewise smooth in the corner
positions, each subsequent photon pulls on the corners of the cell that
contains it. Each photon's cell is tracked as corners move: a photon that
leaves its cell crosses one of its edges into the neighbor. Reference
samples are located with the FAISS index over cell centers followed by the
same walk.

## The feature mesh

The feature mesh keeps the corner mesh (the initial fit's cells, corners
free to move) and replaces each corner's color by a learned feature vector
$z_j \in \mathbb{R}^w$. The features are interpolated by the same mean
value coordinates and decoded by a small network $g$ (a tiny-cuda-nn MLP):

$$
F(x) = W_0 \exp\Big(g\big(\textstyle\sum_j \phi_j(x)\, z_j\big)\Big),
$$

with $W_0$ the flux estimate of the initial photons, so that $g$ works near
zero. The color mesh is linear in its colors inside a cell; the feature
mesh can bend the field inside a cell and sharpen it across one, with the
same corners. The objectives see $F$ only through point evaluations (and
MLE through the same quadrature), so batches, weights and references are
unchanged; the parameters are the corner positions, the features and the
weights of $g$. The representation starts as the least-squares fit of
$\log F$ to the log of the initial Voronoi fit on a fixed grid, so it
begins from the same first photons.

## The feature grid

The feature grid drops the mesh. A multiresolution grid of learned
features covers the square (tiny-cuda-nn's hash or dense grid, bilinear
within each level, levels from coarse to all or part of the evaluation
resolution), and an MLP decodes the concatenated level features:

$$
F(x) = \exp\big(b + g(\mathrm{enc}(x))\big),
$$

with $b$ a learned log-scale. The grid starts near zero, so the field
starts as the constant $e^b$, $b$ the log of the first batch's flux
estimate: fitting starts at the first photon, with no burn-in. The
objectives are the same point-evaluation objectives; DRE and NCE need no
integral of $F$, and maximum likelihood uses a midpoint rule on a fixed
grid. Two properties are asked of it: reasonable error at about 500
photons, and convergence as the photon count grows. The second needs the
step size to shrink fast enough that the fit stops following the most
recent photons (stochastic approximation converges for step sizes
$\propto t^{-\kappa}$, $\kappa \in (1/2, 1]$, or with iterate averaging),
and a finest level fine enough not to cap the error.

## The deep image prior

The deep image prior replaces the grid with a convolutional network
$f_\theta$ (an encoder-decoder with skip connections) applied to a fixed
random input $z$; its one-channel output $o = f_\theta(z)$ is an image on
the square, and the field is its bilinear interpolation,

$$
F(x) = e^{b}\,\frac{\mathrm{softplus}(o(x))}{\log 2}.
$$

The prior is the architecture: convolutions and upsampling produce smooth,
image-like outputs long before they fit individual photons (Ulyanov,
Vedaldi and Lempitsky). It is fitted online from the first photon with the
same objectives and unbiased weighting as the grid, one fresh batch per
step, so a step never revisits a photon. A full pass over the received
photons at every step would fit each photon with a narrow spike, which the
online fit does not do. Two initializations exist. The random one draws $z$ and
$\theta$ from a seed. The meta-learned one runs Reptile: from the current
$\theta_0$, an online fit to a stream from a training photograph gives
$\theta_K$, and $\theta_0 \leftarrow \theta_0 + \epsilon(\theta_K -
\theta_0)$, so $\theta_0$ moves toward weights from which fits adapt in few
photons. The training photographs (DIV2K) are disjoint from the evaluation
images, and $b$ is reset by every stream.

## Objectives

Density ratio estimation fits the flux against a known reference density
$r > 0$ on $\Omega$ (uniform, or a pilot density). With the ratio
$s_\theta = F_\theta / r$ and a strictly convex generator $\phi$, write
$\Psi(u) = u\,\phi'(u) - \phi(u)$. The objective

$$
J_\phi(\theta) = \int_\Omega r\, \Psi(s_\theta)\, d\lambda - \int_\Omega L\, \phi'(s_\theta)\, d\lambda
$$

has the estimator

$$
\widehat J_\phi(\theta) = \frac{1}{M_r} \sum_{j=1}^{M_r} \Psi\big(s_\theta(z_j)\big) - \sum_{i} w\, \phi'\big(s_\theta(x_i)\big), \qquad z_j \sim r,
$$

which uses only point evaluations of the field: at reference samples $z_j$
and at the weighted subsequent photons $x_i$. Its gradient is

$$
\nabla_\theta J_\phi = \int_\Omega \phi''(s_\theta)\, \frac{F_\theta - L}{r}\, \nabla_\theta F_\theta\, d\lambda ,
$$

so every generator has the fixed point $F_\theta = L$. They differ in the
weight on the residual. With respect to $\log F$ that weight is
$s\, \phi''(s)$, which scales each photon's pull on the parameters and, for
a mesh that cannot represent $L$ exactly, decides where the residual is made
small.

| Objective | Generator $\phi(s)$ | Photon weight $s\,\phi''(s)$ | Reference term $\Psi(s)$ | Photon term $-\phi'(s)$ |
|---|---|---|---|---|
| Power $a$ | $\frac{s^a - 1 - a(s-1)}{a(a-1)}$ | $s^{a-1}$ | $\frac{1}{a}(s^a - 1)$ | $-\frac{1}{a-1}(s^{a-1} - 1)$ |
| $a = 1$, generalized KL | $s \log s - s + 1$ | $1$ | $s - 1$ | $-\log s$ |
| $a = 2$, uLSIF | $\tfrac{1}{2}(s-1)^2$ | $s$ | $\tfrac{1}{2}(s^2 - 1)$ | $-(s - 1)$ |
| NCE with $\nu$ | $s \log s - (\nu + s) \log(1 + s/\nu)$ | $\nu/(\nu + s)$ | $\nu \log(1 + s/\nu)$ | $\log(1 + \nu/s)$ |

The power family weights photons by $s^{a-1}$: $a = 1$ treats all photons
equally in log space, $a = 2$ weights bright regions by $s$, and values in
between interpolate (Basu's density power divergence). Logistic NCE caps the
pull of photons where the field already exceeds $\nu$ times the reference,
and its noise-to-data ratio $\nu$ reweights the loss without moving its
fixed point; as $\nu \to \infty$ it approaches the $a = 1$ objective,
matching the result that NCE approaches maximum-likelihood efficiency as
the ratio grows. For NCE the reference is scaled to the photon mass
$W = \sum_i w$, so its ratio is $s_\theta = F_\theta / (W r)$ and its
reference term is weighted by $W$. In this form NCE is logistic
classification of the weighted photons against reference samples carrying
$\nu$ times their mass, with log-odds $\log s_\theta - \log \nu$.

At $a = 1$ the reference density cancels: up to a constant,
$J_1 = \int_\Omega F_\theta\, d\lambda - \int_\Omega L \log F_\theta\, d\lambda$,
whose estimate with the pooled weights is the negative Poisson-process
log-likelihood of the photons divided by their exposure. **Maximum likelihood**
is this objective with $\int_\Omega F_\theta$ computed by quadrature, each
cell split into triangles fanned from the mean of its corners with a fixed
Gauss rule mapped onto each, so the nodes move with the corners. The $a = 1$
DRE arm estimates the same integral with reference samples. The two arms
differ only in that integral, which is the difference between
quadrature-based and sample-based fitting.

## Unbiased weighting

Every objective here is a Bregman objective in the form of the reference
repository's radiance-measure concept: with a reference density $r$ fixed
for the step and $s = F/r$,

$$
J_\phi(F) = \int r\,\Psi(s) - \int L\,\phi'(s),
\qquad \Psi(u) = u\phi'(u) - \phi(u),
$$

where the power family gives DRE, $\phi''(s) = 1/(s(1+s))$ gives logistic
NCE, and maximum likelihood replaces the first term by $\int F$. The target
flux $L$ enters only linearly, through the second term, so a stochastic
gradient is unbiased for every generator when that term is estimated
without bias and $r$ does not depend on the photons of the step.

A fixed-count batch of $k$ photons arrives over a random duration $\Delta
t$, independent of the photons' positions, with $\mathbb{E}[\Delta t] =
k/\Phi$. Then $\sum_i \phi'(s(x_i))$ estimates $\Delta t\int L\phi'(s)$, and
the batch loss

$$
\Delta t \int r\,\Psi(s) - \sum_{i=1}^{k}\phi'(s(x_i))
$$

(the first integral by reference samples, or by quadrature for maximum
likelihood) has expectation $(k/\Phi)\,J_\phi(F)$: its gradient is the
population gradient times a constant, conditionally on everything before
the batch. NCE's reference scale may depend on earlier photons (the field's
current scale) because its fixed point $F = L$ does not depend on it.
Weighting photons by $W/k$ with $W = n/t_n$ instead is biased:
$\mathbb{E}[n/t_n] = \Phi\, n/(n - 1)$, infinite at $n = 1$, and NCE then
places the random $W$ inside its log-odds. The feature grid and mixture use
the duration weighting (the first photon starts the clock, the second sets
the initial scale $1/t_2$); the meshes still weight by $W/k$ from 100
photons, a bias of about $1\%$.

## Well-posedness

The population objectives are bounded below and minimized at
$F_\theta = L$. For $a = 1$, from $\log x \le x - 1$,

$$
\int_\Omega F_\theta - \int_\Omega L \log F_\theta \ \ge\ \int_\Omega L - \int_\Omega L \log L .
$$

The empirical objectives are not, once corners are free. Move a corner onto
a subsequent photon, shrink the three cells that share it to a total area
$A$ around it, and give it the color that minimizes the objective, the mesh
analogue of a Gaussian mixture component collapsing onto one sample. How
far each objective falls as $A \to 0$ follows from its two terms:

| Objective | Fall as $A \to 0$ | Generalized posterior under the collapse |
|---|---|---|
| Power $a > 1$, uLSIF included | $\propto A^{1-a}$ | improper |
| $a = 1$ and maximum likelihood | $\propto \log(1/A)$ | proper; the collapse carries vanishing mass |
| NCE | bounded: both terms are non-negative | proper for a proper prior |

The step limit keeps cells convex but not large, so the smallest cell area
is logged in every fit. A fixed set of reference samples adds a second
weakness: the reference term does not see the field between its points, so
a collapse that avoids them costs nothing. Gradient fits therefore draw
fresh reference samples at every step, which keeps each step's reference
term an unbiased estimate of the integral.

Three consequences follow for gradient fitting. A single pass that uses
each photon once is stochastic approximation of the bounded population
objective. Repeated passes over the accumulated photons approach the
empirical objective and need a stopping rule. With corners fixed the field
is linear in the colors; maximum likelihood is then convex in them and
solved by the EM update for the Poisson linear model,

$$
c_k \leftarrow \frac{c_k}{\int_\Omega \varphi_k} \sum_i w\, \frac{\varphi_k(x_i)}{F_\theta(x_i)} ,
$$

with the basis integrals computed by the same quadrature.

## Topology changes

Within a fixed topology, corners and colors move continuously. Topology
changes are discrete moves on the cells, the moves of two-dimensional foams
and vertex models:

- **Neighbor exchange (T1).** An edge between two cells is replaced by a
  perpendicular edge of the same length, so the two cells it separated stop
  being neighbors and the two cells at its ends become neighbors. It is
  triggered geometrically (the edge is shorter than a threshold) or by the
  objective (the exchange lowers it), and is valid when the four cells stay
  convex.
- **Division.** A cell is cut along a straight chord into two convex cells;
  the two new corners on the cut edges take the linear interpolation of
  their edge's colors, so the field on those edges is unchanged. In the
  Voronoi framing a subsequent photon is promoted to a cell center: the
  chord is the perpendicular bisector between the photon and the mean of
  the cell's corners. A promoted photon leaves the objective, for the reason
  the initial photons stay out of it: a photon that shapes the mesh and
  also supervises it rewards a cell fitted around it. Promotion is an
  independent thinning with a probability $\pi$ fixed before the batch
  arrives, so the kept photons of a batch of $k$ remain independent draws
  from the normalized flux and carry the Horvitz-Thompson weight
  $W / (k (1 - \pi))$.
- **Merge.** The edge shared by two cells is removed. At a corner shared by
  three cells the union's angle is reflex (the three angles sum to $2\pi$),
  so each end of the edge left on only one other cell is removed too and its
  two neighbors are joined by a straight edge: the third cell loses a corner,
  which keeps it convex, and the union gains the triangle it gave up. This is
  the inverse of a division; the union must be convex.

These moves change the field inside the affected cells, so the objective
jumps and gradients do not see them; a move is accepted by a rule or by a
Metropolis test. Divisions and merges let the cell count follow the photon
count. By the balance in [baselines](#baselines), an interpolant with linear
precision and spacing $h$ has squared approximation error $O(h^4)$ on
smooth images and variance $O(1/(N h^2))$, which suggests
$M \propto N^{1/3}$ cells for $N$ photons; a fixed $M$ caps the achievable
error at that of the best $M$-cell fit to the true image.

## Sampling with topology moves

Topology moves make the objective discontinuous and discrete, which
gradient steps cannot handle and Markov chain Monte Carlo can. The target is
the generalized posterior over parameters $\theta$ and topology $\tau$,

$$
\pi(\theta, \tau) \propto \exp\big( -\eta\, T_S\, \widehat J(\theta; \tau) \big)\, \pi_0(\theta, \tau),
$$

where $T_S$ is the exposure of the later photons, $t_N - t_M$. For maximum
likelihood with $\eta = 1$ it is the Bayesian posterior of the Poisson
process (Bissiri, Holmes and Walker give the general
construction). The prior $\pi_0$ is Poisson with mean $\bar M$ on the cell
count, uniform over valid corner positions for each topology, and a broad
i.i.d. Gaussian on log-colors, so it adds no smoothing.

The chain alternates two kernels, each leaving $\pi$ invariant:

- **Hamiltonian Monte Carlo** on corner positions and log-colors within the
  current topology, with momentum reflected at the convexity boundary so a
  trajectory stays valid;
- **topology moves** by Metropolis-Hastings: neighbor exchanges of a
  uniformly chosen interior edge, and reversible-jump divisions and merges
  (Green), a division cutting a uniformly chosen cell along a chord with a
  uniform direction through a uniform interior point.

The potential must be a fixed function during the chain. Maximum likelihood
uses its quadrature integral. NCE uses one set of reference samples drawn
for the chain, as in its original formulation with a fixed noise sample;
its potential is bounded below, so the posterior is proper for a proper
prior. Under maximum likelihood the collapse multiplies the likelihood by
about $1/A$ while confining several corners to regions of area about $A$,
so its posterior mass shrinks as a power of $A$. The power objectives with
$a > 1$ fall too fast for any volume factor to compensate and are not
sampled.

The prior gives a new corner's position unit density over the square, while
a division places it within a small offset of an edge, so every division pays
an Occam factor of roughly the square's area over the region the proposal
covers; the chain keeps a division only when the photons pay for it. Run on
the prior and its own simulated photons, the chain settles near 3.9 cells for
a Poisson prior mean of 6.

The chain yields two estimates. The posterior mean of $F_\theta$ averages
rasterized samples after burn-in; an average of many meshes is smooth, as
resampling makes Voronoi estimates smooth. Annealing raises $\eta$ along a
schedule and keeps the final state, using the chain as an optimizer that
crosses topology barriers gradient steps cannot; under maximum likelihood
the anneal stops at a finite $\eta$, because the limit is the degenerate
empirical optimum.

## Baselines

Each baseline recovers the flux from all $N$ photons of the run, each
weighted by one over the run's total exposure $T$, and has a smoothing
schedule under which it is consistent as the photon count grows: its
neighborhoods shrink while the photons in each grow, so the reconstruction
converges to the true image.

| Baseline | Estimate of $L(x)$ | Smoothing schedule | Consistent |
|---|---|---|---|
| Fixed KDE | $\sum_i K_h(x - x_i) / T$, Gaussian kernels with per-photon edge correction so each kernel's mass inside $\Omega$ is one | $h = h_0 N^{-1/6}$ | yes |
| k-NN, the photon-map estimate | $k / (T \cdot \mathrm{area}(D_k(x) \cap \Omega))$, $D_k$ the disc to the $k$-th nearest photon | $k = k_0 N^{2/3}$ | yes |
| Abramson adaptive KDE | per-photon bandwidth $h_i = h\, (\tilde L(x_i)/g)^{-1/2}$, pilot $\tilde L$ the fixed KDE, $g$ its geometric mean | $h = h_0 N^{-1/6}$ | yes |
| Progressive KDE | $\sum_i K_{r_i}(x - x_i) / T$, photon $i$ with radius $r_i$, $r_i^2 \propto i^{\alpha - 1}$ (Knaus and Zwicker, one photon per pass) | $\alpha = 2/3$, $r_1$ tuned | yes |
| Voronoi estimator | $n(V_j) / (T \cdot \mathrm{area}(V_j))$ on the clipped Voronoi cell $V_j$ of each of the first $\lceil N/\kappa \rceil$ photons, $n(V_j)$ the photons in it | $\kappa = \max(1, \kappa_0 N^{1/2})$ | yes |
| DTFE | linear on the Delaunay triangles of the same sites, the value at site $j$ being $m_j / (T \cdot \mathrm{area}(W_j))$, $W_j$ its star and $m_j$ three for its own photon plus one per other photon in $W_j$ | $\kappa = \max(1, \kappa_0 N^{2/3})$ | yes |
| Resample-smoothed Voronoi | mean over $\lceil m_0 \kappa \rceil$ independent thinnings with retention $1/\kappa$ of the thinned Voronoi estimate times $\kappa$ | $\kappa = \max(1, \kappa_0 N^{2/3})$ | yes |

The schedules balance squared bias against variance. In two dimensions a
second-order kernel has squared bias $O(h^4)$ and variance $O(1/(N h^2))$,
so $h \propto N^{-1/6}$ and the error falls as $N^{-2/3}$; the $k$-NN
schedule is the same balance, and for the progressive radii $\alpha = 2/3$
equates the bias term $N^{2\alpha - 2}$ with the variance term $N^{-\alpha}$.

The classical Voronoi estimator uses the Voronoi cells of the photons
themselves as kernels ($\kappa = 1$), and the classical DTFE their
contiguous cells. Their kernel area shrinks as $1/N$, the analogue of
holding $N h^2$ constant, so their relative variance does not fall with
$N$; Barr and Schoenberg find an approximately inverse-gamma sampling
distribution. The photons per cell $\kappa$ is the Voronoi family's radius:
with $\kappa \propto N^\gamma$, $0 < \gamma < 1$, the cells shrink (there
are $N^{1 - \gamma}$ of them) while each holds a growing number of photons,
the analogue of $h \to 0$ with $N h^2 \to \infty$. Piecewise-constant
cells have first-order bias, so squared bias $O(\kappa / N)$ against
variance $O(1/\kappa)$ gives $\gamma = 1/2$; the linear DTFE and the
resample average are second order, which gives $\gamma = 2/3$ as for the
kernels. For the resample average, independent thinnings with retention
$1/\kappa$ each hold cells of about $\kappa$ photons' extent, and
$\lceil m_0 \kappa \rceil$ of them retain each photon about $m_0$ times,
so the average's variance falls with $\kappa$ as well (the thinnings share
photons, so their number alone would not suffice). The mesh uses the cells
of $M \ll N$ initial photons supervised by the $N - M$ subsequent ones, the
same construction with $\kappa = N / M$.

## References

- Abramson (1982). On bandwidth variation in kernel estimates: a square
  root law. *Annals of Statistics* 10(4).
- Barr and Schoenberg (2010). On the Voronoi estimator for the intensity of
  an inhomogeneous planar Poisson process. *Biometrika* 97(4).
- Basu, Harris, Hjort and Jones (1998). Robust and efficient estimation by
  minimising a density power divergence. *Biometrika* 85(3).
- Bissiri, Holmes and Walker (2016). A general framework for updating
  belief distributions. *JRSS B* 78(5).
- Breiman, Meisel and Purcell (1977). Variable kernel estimates of
  multivariate densities. *Technometrics* 19(2).
- Dawid (1984). Statistical theory: the prequential approach. *JRSS A*
  147(2).
- Denison, Adams, Holmes and Hand (2002). Bayesian partition modelling.
  *Computational Statistics and Data Analysis* 38(4). Voronoi partitions
  sampled with birth, death and move proposals.
- Diggle (1985). A kernel method for smoothing point process data. *Applied
  Statistics* 34(2).
- Fletcher, Osterfield, Baker and Shvartsman (2014). Vertex models of
  epithelial morphogenesis. *Biophysical Journal* 106(11). Neighbor
  exchanges, divisions and extrusions on polygonal cell meshes.
- Floater (2003). Mean value coordinates. *Computer Aided Geometric Design*
  20(1).
- Geweke (2004). Getting it right: joint distribution tests of posterior
  simulators. *JASA* 99(467).
- Govindarajan et al. (2025). Radiant Foam: real-time differentiable ray
  tracing. ICCV. Differentiable Voronoi sites with a dual Delaunay mesh.
- Green (1995). Reversible jump Markov chain Monte Carlo computation and
  Bayesian model determination. *Biometrika* 82(4).
- Gutmann and Hyvärinen (2012). Noise-contrastive estimation of
  unnormalized statistical models. *JMLR* 13.
- Hachisuka, Ogaki and Jensen (2008). Progressive photon mapping. *ACM TOG*
  27(5).
- Heikkinen and Arjas (1998). Non-parametric Bayesian estimation of a
  spatial Poisson intensity. *Scandinavian Journal of Statistics* 25(3).
  Piecewise-constant intensities on Voronoi tessellations of random point
  patterns with a Markov random field smoothing prior, the closest prior
  work to the sampled mesh.
- Jensen (1996). Global illumination using photon maps. Eurographics
  Workshop on Rendering.
- Kanamori, Hido and Sugiyama (2009). A least-squares approach to direct
  importance estimation. *JMLR* 10.
- Kaplanyan and Dachsbacher (2013). Adaptive progressive photon mapping.
  *ACM TOG* 32(2).
- Knaus and Zwicker (2011). Progressive photon mapping: a probabilistic
  approach. *ACM TOG* 30(3).
- Loftsgaarden and Quesenberry (1965). A nonparametric estimate of a
  multivariate density function. *Annals of Mathematical Statistics* 36(3).
- Mohasel Afshar and Domke (2015). Reflection, refraction, and Hamiltonian
  Monte Carlo. NeurIPS. HMC for potentials with jumps across known
  boundaries.
- Moradi et al. (2019). Resample-smoothing of Voronoi intensity estimators.
  *Statistics and Computing* 29(5).
- Neal (2011). MCMC using Hamiltonian dynamics. *Handbook of Markov Chain
  Monte Carlo*.
- Nishimura, Dunson and Lu (2020). Discontinuous Hamiltonian Monte Carlo
  for discrete parameters and discontinuous likelihoods. *Biometrika*
  107(2).
- Schaap and van de Weygaert (2000). Continuous fields and discrete
  samples: reconstruction through Delaunay tessellations. *A&A* 363.
- Shepp and Vardi (1982). Maximum likelihood reconstruction for emission
  tomography. *IEEE TMI* 1(2).
- Silverman (1986). *Density Estimation for Statistics and Data Analysis*.
- Sugiyama, Suzuki and Kanamori (2012). Density-ratio matching under the
  Bregman divergence. *Annals of the Institute of Statistical Mathematics*
  64(5).
- Willett and Nowak (2007). Multiscale Poisson intensity and density
  estimation. *IEEE Transactions on Information Theory* 53(9). Adaptive
  partitions fitted by penalized Poisson likelihood, the closest prior
  estimator to an optimized mesh.
