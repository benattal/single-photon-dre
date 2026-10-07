# Sparse-photon flux reconstruction

The goal is a full-resolution flux image from a stream of 100 to 500
photons, fewer than one photon per five hundred pixels of a 512 × 512 image.
The obvious estimators either fix one smoothing scale everywhere (a kernel
density estimate), which blurs edges and leaves dark regions noisy, or take
their scale from the photons themselves (nearest-neighbor and Voronoi
estimates), which adapts to density but keeps a variance that does not fall
as photons arrive. The method here fits an expressive parametric
representation instead: a triangle mesh whose vertices start at the first
photons of the stream, each the center of its Voronoi cell, and whose vertex
positions, vertex values and topology are then fitted to the photons that
follow. This page derives the observation model, the representation, the
family of objectives (maximum likelihood, density ratio estimation and noise
contrastive estimation), when each objective is well posed, how topology
changes and sampling enter, and the baselines.
The work that implements it is the
[sparse-photon flux plan](../plans/sparse-photon-flux.md).

## Observation model

The image domain $\Omega$ is the unit square, divided into $512 \times 512$
pixels. The flux $\phi \ge 0$ is the linear luminance of the image, constant
on each pixel. An exposure $T$ makes photon arrivals an inhomogeneous Poisson
process with intensity $\Lambda = T\phi$: each pixel's count is

$$
K_{\mathrm{pix}} \sim \mathrm{Poisson}\left( T \int_{\mathrm{pix}} \phi(x)\, dx \right),
$$

each photon is uniform within its pixel, and arrival times are i.i.d.
uniform on $[0, T]$. By Poisson splitting, the stream in arrival order is an
i.i.d. sequence from the density $p = \Lambda / \bar N$ with
$\bar N = T \int_\Omega \phi$. The flux therefore factors into a scale,
estimated by the photon count $n$ for every method, and a shape $p$, which
is what the methods compete on. The reconstruction is
$\hat\phi = n\, \hat p / T$.

The Poisson-process log-likelihood of an intensity $\lambda$ is

$$
\log \mathcal L(\lambda) = \sum_{i=1}^{n} \log \lambda(x_i) - \int_\Omega \lambda(x)\, dx .
$$

With $\lambda = n\, p_\theta$, dividing by $-n$ gives, up to a constant, the
UKL objective below with a uniform reference and an exact integral.

The picture sets expectations. At $n = 500$ the mean spacing between photons
is $512/\sqrt{500} \approx 23$ pixels, so no estimator resolves detail much
finer than that; the available gains are in placing resolution where the
image has structure and in getting levels right between photons. On a
uniform image the deposition estimate below has a median of 15 photons in
each vertex star and a relative standard deviation of 0.41 per vertex value
at $n = 500$ with $M = 64$ sites, and 3 photons and 0.85 at $n = 100$ with
37 sites (200 simulated streams each). Moving vertices has to buy more than
that noise costs.

## Mesh representation

The first $M$ photons of the stream are the sites. The vertices are the
sites plus 16 fixed boundary vertices (the four corners and three per edge)
so that the triangulation covers $\Omega$. The triangulation $\mathcal T$
starts as the Delaunay triangulation of the vertices, which is dual to their
Voronoi diagram: each site is the center of its Voronoi cell, and the mesh
vertices are the sites. Each vertex carries a value $c_j = e^{u_j}$, and the
density is linear on each triangle:

$$
p_\theta(x) = \sum_{j} c_j\, \beta_j(x; s), \qquad \theta = (s, u),
$$

where $\beta_j$ is the hat function of vertex $j$ (its barycentric
coordinate inside each incident triangle, zero elsewhere) and $s$ holds the
interior vertex positions. With $A_t$ the area of triangle $t$ and $W_j$
the star of vertex $j$ (the union of its incident triangles), the integral
is closed-form and differentiable in the positions:

$$
\int_\Omega p_\theta(x)\, dx = \sum_{t \in \mathcal T} \frac{A_t}{3} \left( c_{t1} + c_{t2} + c_{t3} \right) = \sum_j c_j\, \frac{|W_j|}{3}.
$$

The mass matrix $\int \beta_j \beta_k$ is likewise closed-form ($A_t/6$ on
the diagonal and $A_t/12$ off it, per triangle).

Values are interpolated linearly rather than held constant per Voronoi cell
because of the position gradient. With a constant per cell,
$p_\theta(x_i)$ changes only when a photon crosses a cell boundary, so the
photon terms of the objective have zero derivative with respect to the
sites almost everywhere; the sites receive signal only through cell areas,
and the missing photon terms are boundary terms, as for discontinuities in
differentiable rendering. With linear interpolation, $p_\theta(x_i)$ is a
continuous, piecewise-smooth function of the vertex positions, and each
photon pulls on the three vertices of its triangle. The piecewise-constant
form (P0) is kept as a representation-form control.

**Non-overlap.** Within a fixed topology, a gradient step is truncated to
0.8 of the largest step that keeps every triangle's signed area positive
(the smallest positive root of one quadratic per triangle). The objective is
defined only on valid meshes, and the truncation leaves every interior
optimum unchanged.

**Initialization.** Site values come from the Delaunay tessellation field
estimate (DTFE) of the sites, $c_j = 3 / (M |W_j|)$; each boundary vertex
takes the mean of its site neighbors; all values are then rescaled so the
integral is 1.

**Deposition estimate.** Without optimization, the supervising photons give
vertex values by barycentric deposition,

$$
c_j = \frac{\sum_{i > M} \beta_j(x_i)}{(n - M)\, |W_j| / 3},
$$

which is the lumped-mass $L^2$ projection of the empirical measure onto the
mesh. It conserves mass, and it reduces to DTFE when the only photons are
the sites themselves.

**Cost of the initial fit.** The initial fit from $N$ received photons is
$O(N \log N)$. Delaunay construction has that bound (worst case for divide
and conquer, in expectation for randomized incremental insertion and
Quickhull). DTFE values cost $O(N)$ given the triangulation, because each
triangle adds its area to three stars. Locating each supervising photon in
the mesh starts from its nearest site, returned by a FAISS index in
$O(\log N)$ per query, and walks to the containing triangle; the walk is
exact whatever the quality of the seed, so an approximate index cannot
change the result.

## Topology changes

Within a fixed topology, positions and values move continuously. Topology
changes are discrete moves on the mesh:

- **Edge flip.** Two triangles sharing an edge form a quadrilateral; when it
  is convex, the shared diagonal can be replaced by the other one. A flip
  rule is either Delaunay (flip when the in-circle test fails, so the mesh
  stays the dual of the Voronoi diagram of the current sites) or
  objective-driven (flip when it lowers the objective, the data-dependent
  triangulation of Dyn, Levin and Rippa). A flip changes the interpolant
  inside the quadrilateral unless its four values are coplanar, so the
  objective jumps and gradients do not see the move.
- **Birth.** A new vertex is inserted at a point inside triangle $t$,
  splitting it into three, with its value set to the current interpolant
  there. The density is unchanged, so a birth never jumps the objective; it
  adds two position parameters and one value that later steps can move. In
  the Voronoi framing, a photon is promoted to a site.
- **Death.** An interior vertex is removed and its star polygon is
  retriangulated. The density changes, so a death is accepted by a rule or a
  Metropolis test.

Births and deaths let the site count follow $n$. The balance in
[baselines](#baselines) suggests $M \propto n^{1/3}$; a fixed $M$ caps the
achievable error at the oracle error of $M$ vertices. A photon promoted to a
site leaves the objective from then on, for the reason the sites are held
out at initialization: a supervising photon at a vertex rewards a spike
there.

## Objectives

The three families in the idea are corners of one grid. Density ratio
estimation fits $r \approx p/q$ for a known reference density $q$ by
minimizing, for a convex generator $f$, the Bregman objective

$$
L_f(r) = \mathbb E_q\left[ f'(r)\, r - f(r) \right] - \mathbb E_p\left[ f'(r) \right],
$$

with $\mathbb E_p$ estimated by the mean over the $n'$ supervising photons.
Its derivative with respect to the log-ratio at a point is

$$
\frac{\delta L_f}{\delta \log r(x)} = w\big(r(x)\big) \big( q(x)\, r(x) - p(x) \big), \qquad w(t) = t\, f''(t).
$$

Every generator therefore shares the pointwise optimum $r = p/q$, and they
differ only in the weight $w$ on the residual. With unlimited capacity they
agree; with a finite mesh, $w$ decides where the residual is made small;
with finite photons, $w$ scales each photon's pull on the parameters.

| Generator | $f(t)$ | Photon weight $w(r)$ | Reference term | Photon term |
|---|---|---|---|---|
| UKL (maximum likelihood) | $t \log t - t$ | $1$ | $r$ | $-\log r$ |
| LS (uLSIF) | $\tfrac{1}{2}(t-1)^2$ | $r$ | $r^2/2$ | $-r$ |
| NCE with $\nu$ | $t \log t - (\nu + t)\log(1 + t/\nu)$ | $\nu/(\nu + r)$ | $\nu \log(1 + r/\nu)$ | $\log(1 + \nu/r)$ |
| Power $\alpha$ | $\frac{1}{\alpha}(t^{1+\alpha} - t)$ | $r^{\alpha}\,(1+\alpha)$ | $r^{1+\alpha}$ | $-(1 + 1/\alpha)\, r^{\alpha}$ |

UKL weights all photons equally in log space. LS weights bright regions by
$r$. NCE caps the pull of photons where the model already exceeds $\nu$
times the reference, and recovers UKL as $\nu \to \infty$, which matches the
known result that NCE approaches maximum-likelihood efficiency as the
noise-to-data ratio grows. Power interpolates between UKL ($\alpha \to 0$)
and LS ($\alpha = 1$) and down-weights photons in dark regions, which is
Basu's robustness argument.

The grid has three axes:

- **generator** $f$: UKL, LS, NCE with $\nu$ noise samples per photon, power
  with exponent $\alpha$;
- **reference** $q$: uniform, so the mesh represents $p$ directly; or a
  pilot, a Gaussian KDE of the $M$ site photons with Scott's bandwidth, so
  the mesh represents the correction $p/q$ and $\hat p \propto q\, \hat r$;
- **reference-term evaluation**: exact (closed form for UKL and LS with the
  uniform reference, high-order triangle quadrature otherwise) or sampled,
  with $\nu$ fresh reference samples per supervising photon.

Maximum likelihood is UKL with the uniform reference and the exact
integral. Noise contrastive estimation is the NCE generator with sampled
reference terms. On this mesh the normalizing integral is closed-form, so
NCE is not needed to handle an intractable normalizer; it enters as a
different photon weighting, as an objective that stays bounded below (next
section), and as the sampled form that carries over to representations
without closed-form integrals. The mesh's overall scale plays the role of
NCE's learned normalizing constant, so no extra parameter is added.

## Well-posedness

The population UKL objective is bounded below. From $\log x \le x - 1$,

$$
\int_\Omega p_\theta - \int_\Omega p \log p_\theta \ \ge\ 1 - \int_\Omega p \log p ,
$$

with equality only at $p_\theta = p$. The empirical objectives behave
differently once positions are free. Place vertex $j$ on a supervising
photon, move its $k \ge 3$ neighbors onto a ring of radius $\epsilon$ around
it so its star has area $A \propto \epsilon^2$, and give it the value that
minimizes the objective. This is the mesh analogue of a Gaussian mixture
component collapsing onto one sample. How far each empirical objective falls
as $A \to 0$ follows from the photon and reference terms in the table above:

| Generator | Fall of the empirical objective | Generalized posterior under the collapse |
|---|---|---|
| LS | $\propto 1/A$ | improper |
| Power $\alpha$ | $\propto A^{-\alpha}$ | improper |
| UKL | $\propto \log(1/A)$ | proper; the collapse carries vanishing mass |
| NCE | bounded: both terms are non-negative | proper for a proper prior |

The posterior column is derived in [sampling](#sampling-with-topology-moves).
The step limit keeps triangles valid but does not keep them large, so the
smallest triangle area is logged in every fit.

Three consequences follow for gradient fitting. A single pass that uses each
photon once is stochastic approximation of the population objective, which
is bounded. Repeated passes over the accumulated photons approach the
empirical objective and need a stopping rule; the prequential score
(each batch scored under the model fitted before it arrives) serves as one.
The converged empirical optimum is defined for values only, with positions
fixed: the objective is then convex in $c$ for UKL, LS and power (NCE is
not); UKL is solved by the EM update for the Poisson linear model,

$$
c_j \leftarrow c_j\, \frac{3}{n' |W_j|} \sum_{i} \frac{\beta_j(x_i)}{p_\theta(x_i)},
$$

and LS by the mass-matrix solve, with non-negative least squares when that
solve returns negative values.

## Sampling with topology moves

Topology moves make the objective discontinuous and discrete, which
gradient steps cannot handle and Markov chain Monte Carlo can. The target is
the generalized posterior over parameters $\theta$ and topology $\tau$ (the
vertex set and its connectivity),

$$
\pi(\theta, \tau) \propto \exp\big( -\eta\, n'\, L_f(\theta; \tau) \big)\, \pi_0(\theta, \tau),
$$

which for UKL with $\eta = 1$ is the Bayesian posterior of the Poisson
process (Bissiri, Holmes and Walker give the general construction). The
prior $\pi_0$ places sites as a homogeneous Poisson process of rate
$\kappa$, so the site count is Poisson and positions are uniform, and gives
log-values a broad i.i.d. Gaussian, so the prior adds no smoothing.

The chain alternates two kernels, each leaving $\pi$ invariant, so their
composition does:

- **Hamiltonian Monte Carlo** on positions and log-values within the current
  topology, with leapfrog steps, positions in units of the mean site
  spacing, and momentum reflected at triangle-inversion boundaries so a
  trajectory never leaves the valid set;
- **topology moves** by Metropolis-Hastings: flips of a uniformly chosen
  convex quadrilateral (a symmetric proposal), and reversible-jump births
  and deaths (Green), the birth proposing a uniform location with its value
  set to the interpolant times a log-normal factor.

The collapse of the previous section has a different status here. Under
UKL it multiplies the likelihood by about $1/A$ while confining $k + 1$
vertices to regions of area about $A$, so its posterior mass shrinks as
$A^{k}$: the posterior is defined where the empirical optimum is not. NCE's
potential is bounded below, so its posterior is proper for a proper prior.
LS and power fall as $1/A$ and $A^{-\alpha}$, which no polynomial volume
factor compensates, so those generators are not sampled. Samplers evaluate
reference terms exactly; a sampled reference term would make the potential
random.

The chain yields two estimators. The posterior mean of $p_\theta$ averages
rasterized samples after burn-in; an average of many meshes is smooth, which
plays the role that resampling plays for Voronoi estimators. Annealing
raises $\eta$ along a schedule and keeps the final state, using the chain as
an optimizer that crosses topology barriers gradient steps cannot; under UKL
the anneal stops at a finite $\eta$, because the limit is the degenerate
empirical optimum.

## Baselines

Each baseline returns a normalized density and, except where noted, has a
smoothing schedule under which it is consistent as $n \to \infty$.

| Baseline | Estimate | Smoothing schedule | Consistent |
|---|---|---|---|
| Fixed KDE | Gaussian kernel, per-photon edge correction so the mass inside $\Omega$ is one | $h = h_0 n^{-1/6}$ | yes |
| k-NN, the photon-map estimate | $k / (n \cdot \mathrm{area}(D_k(x) \cap \Omega))$, $D_k$ the disc to the $k$-th nearest photon | $k = k_0 n^{2/3}$ | yes |
| Abramson adaptive KDE | per-photon bandwidth $h_i = h\, (\tilde p(x_i)/g)^{-1/2}$, pilot $\tilde p$ the fixed KDE, $g$ its geometric mean | $h = h_0 n^{-1/6}$ | yes |
| Progressive KDE | photon $i$ gets radius $r_i$ with $r_i^2 \propto i^{\alpha - 1}$ (Knaus and Zwicker, one photon per pass) | $\alpha = 2/3$, $r_1$ tuned | yes |
| Voronoi estimator | $1/(n \cdot \mathrm{area}(V_i))$ on the Voronoi cell $V_i$ of each photon | none | no |
| DTFE | $\sum_i 3 \beta_i(x) / (n \cdot \mathrm{area}(W_i))$ on the Delaunay triangulation of all photons | none | no |
| Resample-smoothed Voronoi | mean over $m$ independent thinnings with retention $\rho$ of the thinned Voronoi estimate | $\rho$, $m$ | measured |

The schedules balance squared bias against variance. In two dimensions a
second-order kernel has squared bias $O(h^4)$ and variance
$O(1/(n h^2))$, so $h \propto n^{-1/6}$ and the error falls as $n^{-2/3}$;
the $k$-NN schedule is the same balance, and for the progressive radii
$\alpha = 2/3$ equates the bias term $n^{2\alpha - 2}$ with the variance
term $n^{-\alpha}$.

The Voronoi and DTFE estimators are density estimates whose kernels are the
cells (P0) or the normalized hat functions (P1) of the photons themselves.
Their kernel area shrinks as $1/n$, the analogue of holding $n h^2$
constant, so their relative variance does not fall with $n$; Barr and
Schoenberg find an approximately inverse-gamma sampling distribution. The
mesh uses the cells of $M \ll n$ sites with $n - M$ supervising photons,
which is the Voronoi analogue of $n h^2 \to \infty$. By the same balance as
the KDE, a P1 mesh with spacing $h$ has squared approximation error $O(h^4)$
on smooth images and variance $O(1/(n h^2))$, which suggests
$M = M_0\, n^{1/3}$; $M_0 = 8$ gives 37, 47 and 64 sites at $n$ = 100, 200
and 500.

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
- Dyn, Levin and Rippa (1990). Data dependent triangulations for piecewise
  linear interpolation. *IMA Journal of Numerical Analysis* 10(1).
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
- Smith and Schaefer (2015). Bijective parameterization with free
  boundaries. *ACM TOG* 34(4).
- Sugiyama, Suzuki and Kanamori (2012). Density-ratio matching under the
  Bregman divergence. *Annals of the Institute of Statistical Mathematics*
  64(5).
- Willett and Nowak (2007). Multiscale Poisson intensity and density
  estimation. *IEEE Transactions on Information Theory* 53(9). Adaptive
  partitions fitted by penalized Poisson likelihood, the closest prior
  estimator to an optimized mesh.
