"""Configuration of the photon-flux application.

Every numerical parameter has one field and one owner. The dataclasses are
frozen; runtime code reads them and records derived state elsewhere. An
experiment pairs one photon-stream description with one method. The method
types are separate workflows (the initial Voronoi fit alone, gradient
fitting of the mesh, sampling of the mesh, the ground-truth fit, and the
kernel baselines); the entry resolves the workflow from the method's type
through a table.

Units: positions live on the unit square. The flux is the true image's linear
luminance, read as photons per unit area per unit time. Arrival times are in
the same time unit, so an interval of length ``tau`` over a pixel of flux
``L`` and area ``a`` expects ``tau * L * a`` photons.
"""

from __future__ import annotations

from dataclasses import dataclass, field


OBJECTIVES = ("mle", "power", "nce")
REFERENCES = ("uniform", "pilot")
STEP_PROGRAMS = ("single", "batch-multiple", "multiple", "lbfgs", "exact")
UPDATE_RULES = ("adam", "momentum")
COLOR_PARAMETERIZATIONS = ("exp", "softplus")
EXCHANGE_RULES = ("none", "length", "objective")
SAMPLER_ESTIMATES = ("posterior-mean", "anneal")
SAMPLER_OBJECTIVES = ("mle", "nce")
BASELINES = ("kde", "kde-lscv", "knn", "abramson", "kde-adaptive", "progressive", "ppm", "rdp", "voronoi",
             "dtfe", "voronoi-resampled")


# User direction (2026-10-07): the initial photon count is a free parameter
# with "100 as the minimum for now".
MINIMUM_INITIAL_COUNT = 100
OUTPUT_ACTIVATIONS = ("exp", "softplus")


@dataclass(frozen=True)
class StreamConfig:
    """One simulated photon stream: the true image and its counts.

    Attributes:
        image: A Kodak image (``kodim01`` to ``kodim24``) or a gate test image
            (``test-constant``, ``test-ramp``, ``test-bump``).
        resolution: Side of the square true image, in pixels.
        initial_count: The first photons, which build the initial Voronoi
            mesh; at least ``MINIMUM_INITIAL_COUNT``.
        final_count: Photons in the stream; it ends at that photon's arrival.
        checkpoints: Photon counts at which reconstructions are scored, each
            between ``initial_count`` and ``final_count``.
    """

    image: str = "kodim01"
    resolution: int = 512
    initial_count: int = 100
    final_count: int = 500
    checkpoints: tuple[int, ...] = (100, 200, 300, 400, 500)

    def __post_init__(self) -> None:
        if self.resolution <= 0:
            raise ValueError("resolution must be positive")
        if self.initial_count < MINIMUM_INITIAL_COUNT:
            raise ValueError(f"initial_count must be at least {MINIMUM_INITIAL_COUNT}")
        if self.final_count <= self.initial_count:
            raise ValueError("final_count must exceed initial_count")
        if (not self.checkpoints or list(self.checkpoints) != sorted(set(self.checkpoints))
                or self.checkpoints[0] < self.initial_count or self.checkpoints[-1] > self.final_count):
            raise ValueError("checkpoints must increase within [initial_count, final_count]")


@dataclass(frozen=True)
class MeshConfig:
    """The Voronoi-corner mesh and its quadrature.

    Attributes:
        step_fraction: A corner moves at most this fraction of the largest
            displacement its cells allow before one turns non-convex.
        quadrature_subdivisions: Each fan triangle of a cell is split into
            ``4 ** quadrature_subdivisions`` triangles before the degree-5
            Gauss rule is applied. Zero integrates a 100-cell field to a
            relative 1e-5.
    """

    step_fraction: float = 0.8
    quadrature_subdivisions: int = 0

    def __post_init__(self) -> None:
        if not 0.0 < self.step_fraction < 1.0:
            raise ValueError("step_fraction must lie in (0, 1)")
        if self.quadrature_subdivisions < 0:
            raise ValueError("quadrature_subdivisions must be non-negative")


@dataclass(frozen=True)
class ObjectiveConfig:
    """The fitting objective.

    Attributes:
        name: ``mle`` (Poisson likelihood, integral by quadrature), ``power``
            (density ratio estimation with the power generator ``a``), or
            ``nce`` (logistic noise contrastive estimation).
        power_a: The power generator's exponent; one is generalized KL, two
            is uLSIF. Used only by ``power``.
        nce_ratio: NCE's noise-to-data ratio ``nu``. Used only by ``nce``.
        reference: The known reference density, ``uniform`` or ``pilot`` (a
            Gaussian kernel estimate of the initial photons). Not used by
            ``mle``.
        reference_samples_per_photon: Fresh reference samples per photon in
            each evaluation of the objective, for ``power``. NCE draws
            ``nce_ratio`` samples per photon instead.
        minimum_reference_samples: Floor on the reference samples of one
            evaluation, so that a batch with few photons still sees the
            reference term.
    """

    name: str = "mle"
    power_a: float = 1.0
    nce_ratio: float = 4.0
    reference: str = "uniform"
    reference_samples_per_photon: int = 16
    minimum_reference_samples: int = 64

    def __post_init__(self) -> None:
        if self.name not in OBJECTIVES:
            raise ValueError(f"objective {self.name!r} is not one of {OBJECTIVES}")
        if self.reference not in REFERENCES:
            raise ValueError(f"reference {self.reference!r} is not one of {REFERENCES}")
        if self.name == "mle" and self.reference != "uniform":
            raise ValueError("maximum likelihood has no reference density")
        if self.power_a <= 0.0 or self.nce_ratio <= 0.0:
            raise ValueError("power_a and nce_ratio must be positive")
        if self.reference_samples_per_photon <= 0 or self.minimum_reference_samples <= 0:
            raise ValueError("reference sample counts must be positive")


@dataclass(frozen=True)
class OptimizerConfig:
    """How the mesh parameters are updated as batches of photons arrive.

    A batch is ``batch_photons`` consecutive photons after the initial ones,
    never spanning a checkpoint. Each photon of a batch of ``k`` is weighted by
    ``W / k``, where ``W`` is the flux estimated from all earlier photons
    (their count over the elapsed time); photons pooled over the whole stream
    are weighted by the current flux estimate over their number.

    Attributes:
        batch_photons: Photons per batch.
        steps: ``single`` (one step per batch on its photons),
            ``batch-multiple`` (``multiple_steps`` steps per batch on its
            photons), ``multiple`` (``multiple_steps``
            steps per batch on all photons received so far), ``lbfgs``
            (L-BFGS on all photons received so far), or ``exact`` (one
            position step on the batch, then the maximum-likelihood colors on
            all photons so far solved to convergence by EM; maximum
            likelihood only).
        update_rule: ``adam``, or ``momentum`` (stochastic gradient descent
            with momentum on the objective divided by the photon mass).
        color_parameterization: How the optimized color parameter ``v`` maps
            to a corner color: ``exp`` (``c = exp(v)``) or ``softplus``
            (``c = log(1 + exp(v))``); both keep colors positive.
        free_corners: Whether corner positions are optimized; colors always
            are.
        position_lr: Step for corner positions, in units of the initial mean
            photon spacing ``1 / sqrt(M)``.
        color_lr: Step for log-colors.
        lr_decay_batches: ``t0`` in the decay ``(1 + t / t0) ** -kappa``
            over the batch index ``t``.
        lr_decay_exponent: ``kappa``. Stochastic approximation converges for
            ``kappa`` in (1/2, 1]; at 1/2 the iterate noise falls only as
            the square root of the step count.
        multiple_steps: Steps per batch for ``batch-multiple`` and
            ``multiple``.
        lbfgs_iterations: L-BFGS iterations per batch for ``lbfgs``.
        lbfgs_memory: Curvature pairs kept by L-BFGS.
        exact_iterations: EM iterations per batch for ``exact`` (warm-started).
        adam_betas: Adam's moment decay rates.
        adam_epsilon: Adam's denominator floor, applied to the gradient divided
            by the flux estimate so that it does not depend on the image's
            brightness; a corner whose normalized gradients stay below it
            moves in proportion to its gradient rather than by a full step.
        momentum: Momentum coefficient of the ``momentum`` rule.
        weighting: ``exposure`` (unit photon weights, the reference or
            integral term times the batch's duration: unbiased steps) or
            ``earlier-flux`` (weights ``W / k`` from the earlier photons'
            count over their time: biased by ``n / (n - 1)``).
        ema_decay: Decay of an exponential moving average of the corner
            positions and log-colors; checkpoints record the averaged mesh.
            Zero records the live mesh.
    """

    batch_photons: int = 1
    steps: str = "single"
    update_rule: str = "adam"
    color_parameterization: str = "exp"
    free_corners: bool = True
    position_lr: float = 0.05
    color_lr: float = 0.1
    lr_decay_batches: float = 50.0
    lr_decay_exponent: float = 0.5
    multiple_steps: int = 4
    lbfgs_iterations: int = 5
    lbfgs_memory: int = 10
    exact_iterations: int = 200
    adam_betas: tuple[float, float] = (0.9, 0.99)
    adam_epsilon: float = 1e-8
    momentum: float = 0.9
    # User direction (2026-10-07): "Our gradients need to be unbiased, even
    # for small photon counts."
    weighting: str = "exposure"
    ema_decay: float = 0.0

    def __post_init__(self) -> None:
        if self.batch_photons <= 0:
            raise ValueError("batch_photons must be positive")
        if self.steps not in STEP_PROGRAMS:
            raise ValueError(f"steps {self.steps!r} is not one of {STEP_PROGRAMS}")
        if self.update_rule not in UPDATE_RULES:
            raise ValueError(f"update_rule {self.update_rule!r} is not one of {UPDATE_RULES}")
        if self.color_parameterization not in COLOR_PARAMETERIZATIONS:
            raise ValueError(f"color_parameterization {self.color_parameterization!r} "
                             f"is not one of {COLOR_PARAMETERIZATIONS}")
        if not 0.0 < self.lr_decay_exponent <= 1.0:
            raise ValueError("lr_decay_exponent must lie in (0, 1]")
        if self.position_lr < 0.0 or self.color_lr <= 0.0 or self.lr_decay_batches <= 0.0:
            raise ValueError("learning rates and the decay horizon must be positive")
        if min(self.multiple_steps, self.lbfgs_iterations, self.lbfgs_memory, self.exact_iterations) <= 0:
            raise ValueError("step budgets must be positive")
        if not 0.0 <= self.momentum < 1.0 or not 0.0 <= self.ema_decay < 1.0:
            raise ValueError("momentum and ema_decay must lie in [0, 1)")
        if self.adam_epsilon <= 0.0:
            raise ValueError("adam_epsilon must be positive")
        if self.weighting not in ("exposure", "earlier-flux"):
            raise ValueError("weighting must be exposure or earlier-flux")


@dataclass(frozen=True)
class TopologyConfig:
    """Topology moves between gradient steps.

    Attributes:
        interval_batches: Batches between rounds of exchanges and merges.
        exchange_rule: ``none``, ``length`` (exchange edges shorter than
            ``exchange_length_fraction`` of the mean edge length), or
            ``objective`` (exchange an edge when that lowers the objective).
        exchange_length_fraction: Edge-length threshold of the ``length``
            rule, relative to the mean interior edge length.
        divisions: Whether arriving photons are promoted to cell centers so
            that the cell count follows ``M (n / M) ** division_exponent``
            for ``M`` initial photons and ``n`` photons received.
        division_exponent: The exponent of that growth target.
        merges: Whether two cells merge when that lowers the objective.
        candidates_per_round: Edges tried per round by the objective-driven
            rules.
    """

    interval_batches: int = 20
    exchange_rule: str = "none"
    exchange_length_fraction: float = 0.2
    divisions: bool = False
    division_exponent: float = 1.0 / 3.0
    merges: bool = False
    candidates_per_round: int = 16

    def __post_init__(self) -> None:
        if self.exchange_rule not in EXCHANGE_RULES:
            raise ValueError(f"exchange_rule {self.exchange_rule!r} is not one of {EXCHANGE_RULES}")
        if self.interval_batches <= 0 or self.candidates_per_round <= 0:
            raise ValueError("interval_batches and candidates_per_round must be positive")
        if not 0.0 < self.exchange_length_fraction < 1.0 or not 0.0 < self.division_exponent <= 1.0:
            raise ValueError("exchange_length_fraction must lie in (0, 1) and division_exponent in (0, 1]")

    @property
    def any_moves(self) -> bool:
        """Whether this configuration changes the topology at all."""
        return self.exchange_rule != "none" or self.divisions or self.merges


@dataclass(frozen=True)
class SamplerConfig:
    """Hamiltonian Monte Carlo with topology moves on the final photon set.

    Attributes:
        objective: ``mle`` or ``nce``; the power objectives give improper
            generalized posteriors and are not sampled.
        nce_ratio: NCE's noise-to-data ratio when ``objective`` is ``nce``; the
            chain's fixed reference set has ``nce_ratio`` samples per photon.
        estimate: ``posterior-mean`` (mean field over samples at
            ``eta = 1``) or ``anneal`` (final state after raising ``eta``).
        iterations: Chain iterations after burn-in. The chain runs once, on
            all photons of the stream, so the sampler scores only the final
            checkpoint.
        burn_in: Iterations whose step size adapts and whose samples are
            discarded.
        leapfrog_steps: Leapfrog steps per HMC trajectory.
        initial_step_size: Leapfrog step before adaptation, in scaled units.
        target_acceptance: Dual-averaging target for the HMC acceptance rate.
        topology_moves_per_iteration: Metropolis-Hastings topology proposals
            after each HMC trajectory.
        anneal_final_eta: The anneal's final inverse temperature.
        thinning: Iterations between samples averaged by ``posterior-mean``.
        color_prior_std: Standard deviation of the i.i.d. Gaussian prior on
            log-colors, around the log of the initial mean flux.
        division_color_std: Log-normal spread of a proposed division's new
            corner colors around the interpolated color.
        division_offset_std: Spread of a proposed division's new corners off
            their edges, in units of the mean photon spacing.
    """

    objective: str = "mle"
    nce_ratio: float = 4.0
    estimate: str = "posterior-mean"
    iterations: int = 400
    burn_in: int = 200
    leapfrog_steps: int = 8
    initial_step_size: float = 0.05
    target_acceptance: float = 0.75
    topology_moves_per_iteration: int = 2
    anneal_final_eta: float = 8.0
    thinning: int = 4
    color_prior_std: float = 3.0
    division_color_std: float = 0.3
    division_offset_std: float = 0.05

    def __post_init__(self) -> None:
        if self.objective not in SAMPLER_OBJECTIVES:
            raise ValueError(f"sampler objective {self.objective!r} is not one of {SAMPLER_OBJECTIVES}")
        if self.estimate not in SAMPLER_ESTIMATES:
            raise ValueError(f"estimate {self.estimate!r} is not one of {SAMPLER_ESTIMATES}")
        if min(self.iterations, self.burn_in, self.leapfrog_steps, self.thinning) <= 0:
            raise ValueError("chain budgets must be positive")
        if not 0.0 < self.target_acceptance < 1.0 or self.anneal_final_eta < 1.0:
            raise ValueError("target_acceptance must lie in (0, 1) and anneal_final_eta be at least 1")


@dataclass(frozen=True)
class GroundTruthConfig:
    """Least-squares fit of the mesh to the true image.

    Attributes:
        steps: Adam steps.
        pixels_per_step: Random pixel centers in each step's squared error.
        position_lr: Adam step for corner positions, in mean-spacing units.
        color_lr: Adam step for log-colors.
    """

    steps: int = 600
    pixels_per_step: int = 16384
    position_lr: float = 0.02
    color_lr: float = 0.05

    def __post_init__(self) -> None:
        if self.steps <= 0 or self.pixels_per_step <= 0:
            raise ValueError("steps and pixels_per_step must be positive")


@dataclass(frozen=True)
class BaselineConfig:
    """One kernel-family baseline.

    Attributes:
        name: One of ``BASELINES``.
        bandwidth_scale: ``h0`` in ``h = h0 * N ** (-1/6)`` (fixed and
            Abramson KDE), on the unit square.
        neighbors_scale: ``k0`` in ``k = k0 * N ** (2/3)`` (k-NN, and the
            adaptive KDE's per-photon widths: each photon's Gaussian width is
            its distance to its ``k``-th nearest other photon).
        progressive_alpha: Radius decay of the progressive KDE.
        progressive_initial_radius: The first photon's kernel radius.
        cell_photons_scale: ``kappa0`` in the Voronoi family's photons per
            cell, ``kappa = max(1, kappa0 * N ** gamma)``: the Voronoi and
            DTFE estimates use the first ``ceil(N / kappa)`` photons as sites
            and the resample-smoothed estimate retains ``1 / kappa``.
        cell_photons_exponent: ``gamma``. Any ``gamma`` in (0, 1) makes the
            cells shrink while the photons in each grow, so the estimate is
            consistent; ``gamma = 0`` with ``kappa0 = 1`` is the classical
            one-photon-per-cell estimator, whose relative variance does not
            fall with ``N``.
        resample_coverage: ``m0``: the resample-smoothed estimate averages
            ``ceil(m0 * kappa)`` thinnings, so each photon is retained in
            about ``m0`` of them.
        adaptive_sensitivity: Abramson's exponent ``alpha`` in the per-photon
            bandwidths ``h * (pilot / g) ** -alpha``; 1/2 is the square-root
            law, larger values widen the range of kernel sizes.
        ppm_initial_radius: Every pixel's starting radius in the per-pixel
            progressive photon map (``progressive_alpha`` reduces it).
        rdp_penalty: ``c`` in the multiscale Poisson estimate's per-leaf
            penalty ``c * log(N)``.
        rdp_shifts: Shifted dyadic partitions averaged by that estimate.
        grid_resolution: Pixels per side of the grid estimates (``ppm``,
            ``rdp``); the evaluation resolution must divide it.
    """

    name: str = "kde"
    bandwidth_scale: float = 0.3
    neighbors_scale: float = 1.0
    progressive_alpha: float = 2.0 / 3.0
    progressive_initial_radius: float = 0.2
    cell_photons_scale: float = 0.3
    cell_photons_exponent: float = 0.5
    resample_coverage: float = 16.0
    adaptive_sensitivity: float = 0.5
    ppm_initial_radius: float = 0.05
    rdp_penalty: float = 1.0
    rdp_shifts: int = 16
    grid_resolution: int = 512

    def __post_init__(self) -> None:
        if self.name not in BASELINES:
            raise ValueError(f"baseline {self.name!r} is not one of {BASELINES}")
        if min(self.bandwidth_scale, self.neighbors_scale, self.progressive_initial_radius) <= 0.0:
            raise ValueError("smoothing scales must be positive")
        if not 0.0 < self.progressive_alpha < 1.0 or not 0.0 <= self.cell_photons_exponent < 1.0:
            raise ValueError("progressive_alpha must lie in (0, 1) and cell_photons_exponent in [0, 1)")
        if min(self.cell_photons_scale, self.resample_coverage) <= 0.0:
            raise ValueError("cell_photons_scale and resample_coverage must be positive")
        if not 0.0 <= self.adaptive_sensitivity <= 1.0:
            raise ValueError("adaptive_sensitivity must lie in [0, 1]")
        if min(self.ppm_initial_radius, self.rdp_penalty) <= 0.0 or self.rdp_shifts <= 0:
            raise ValueError("ppm_initial_radius, rdp_penalty and rdp_shifts must be positive")
        if self.grid_resolution <= 0 or self.grid_resolution & (self.grid_resolution - 1):
            raise ValueError("grid_resolution must be a power of two")


@dataclass(frozen=True)
class InitialFitMethod:
    """The initial Voronoi fit alone, with no subsequent photons used."""

    mesh: MeshConfig = field(default_factory=MeshConfig)


@dataclass(frozen=True)
class MeshGradientMethod:
    """The mesh fitted by gradient steps as batches arrive."""

    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    mesh: MeshConfig = field(default_factory=MeshConfig)

    def __post_init__(self) -> None:
        if self.optimizer.steps == "exact" and self.objective.name != "mle":
            raise ValueError("the exact color solution exists for maximum likelihood only")


@dataclass(frozen=True)
class FeatureConfig:
    """Learned corner features decoded to the log-flux by a tiny-cuda-nn MLP.

    Attributes:
        width: Feature channels per corner, the decoder's input width.
        hidden_width: Neurons per hidden layer of the decoder.
        hidden_layers: Hidden layers of the decoder.
        feature_lr: Adam rate of the corner features.
        decoder_lr: Adam rate of the decoder weights.
        initial_fit_steps: Adam steps fitting the representation's log-flux
            to the initial Voronoi fit's, by least squares on a fixed grid,
            before the stream.
        initial_fit_grid: Side of that grid of cell-center points.
        initial_fit_lr: Adam rate of the initial fit (features and decoder).
    """

    width: int = 16
    hidden_width: int = 64
    hidden_layers: int = 2
    feature_lr: float = 0.03
    decoder_lr: float = 0.003
    initial_fit_steps: int = 1000
    initial_fit_grid: int = 256
    initial_fit_lr: float = 0.01

    def __post_init__(self) -> None:
        if min(self.width, self.hidden_width, self.hidden_layers, self.initial_fit_grid) <= 0:
            raise ValueError("feature and decoder sizes must be positive")
        if min(self.feature_lr, self.decoder_lr, self.initial_fit_lr) <= 0.0 or self.initial_fit_steps < 0:
            raise ValueError("feature rates must be positive and initial_fit_steps non-negative")


@dataclass(frozen=True)
class FeatureMeshMethod:
    """The corner mesh with learned features and a decoder, fitted by gradient steps as batches arrive.

    The corner positions follow the optimizer exactly as in the color mesh;
    the features and decoder weights take Adam steps with their own rates and
    the same decay. Programs that solve for corner colors (``exact``,
    ``lbfgs``), topology moves, and averaging are not defined for it yet.
    """

    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    mesh: MeshConfig = field(default_factory=MeshConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)

    def __post_init__(self) -> None:
        if self.optimizer.steps not in ("single", "batch-multiple", "multiple"):
            raise ValueError("the feature mesh takes the single, batch-multiple or multiple step programs")
        if self.optimizer.update_rule != "adam" or self.optimizer.color_parameterization != "exp":
            raise ValueError("the feature mesh uses Adam, and its decoder owns the flux's positivity")
        if self.topology.any_moves or self.optimizer.ema_decay != 0.0:
            raise ValueError("topology moves and averaging are not defined for the feature mesh")


@dataclass(frozen=True)
class GridConfig:
    """A multiresolution grid of learned features over the square, decoded by a tiny-cuda-nn MLP.

    The flux is ``exp(b + g(enc(x)))``: ``enc`` the grid encoding (tiny-cuda-nn
    ``encoding`` otype, ``HashGrid`` or ``DenseGrid``), ``levels`` levels from
    ``base_resolution`` to ``finest_resolution`` cells per side with
    ``features_per_level`` features each, bilinear within a level; ``g`` an MLP
    without biases; ``b`` a learned log-scale. Fitting starts at the first
    photon; there is no initial mesh.

    Attributes:
        encoding: tiny-cuda-nn grid type, ``HashGrid`` or ``DenseGrid``.
        levels: Resolution levels.
        features_per_level: Features per level.
        log2_hashmap_size: Entries per level of a hash grid, as a power of 2.
        base_resolution: Cells per side of the coarsest level.
        finest_resolution: Cells per side of the finest level.
        hidden_width: Neurons per hidden layer of the decoder.
        hidden_layers: Hidden layers of the decoder.
        grid_lr: Adam rate of the grid features.
        decoder_lr: Adam rate of the decoder weights.
        scale_lr: Adam rate of the log-scale ``b``.
        output_activation: How the decoder's output ``o`` becomes the flux:
            ``exp`` gives ``exp(b + o)``; ``softplus`` gives
            ``exp(b) * softplus(o) / log(2)``, equal at ``o = 0`` but growing
            linearly rather than exponentially in ``o``.
    """

    # Defaults follow the reference repository's 2D caches (HashGrid, 8
    # levels of 2 features, per-level scale about 1.5 from 16, a 2^20 table;
    # a 64 x 2 CutlassMLP; Adam rate 5e-3).
    encoding: str = "HashGrid"
    levels: int = 8
    features_per_level: int = 2
    log2_hashmap_size: int = 20
    base_resolution: int = 16
    finest_resolution: int = 256
    hidden_width: int = 64
    hidden_layers: int = 2
    grid_lr: float = 5e-3
    decoder_lr: float = 5e-3
    scale_lr: float = 1e-2
    output_activation: str = "exp"

    def __post_init__(self) -> None:
        if self.encoding not in ("HashGrid", "DenseGrid"):
            raise ValueError("encoding must be HashGrid or DenseGrid")
        if self.output_activation not in OUTPUT_ACTIVATIONS:
            raise ValueError(f"output_activation must be one of {OUTPUT_ACTIVATIONS}")
        if min(self.levels, self.features_per_level, self.base_resolution, self.hidden_width,
               self.hidden_layers) <= 0 or self.finest_resolution < self.base_resolution:
            raise ValueError("grid sizes must be positive and the finest level at least the coarsest")
        if min(self.grid_lr, self.decoder_lr, self.scale_lr) <= 0.0:
            raise ValueError("grid rates must be positive")

    @property
    def per_level_scale(self) -> float:
        """Growth of the cells per side from one level to the next."""
        if self.levels == 1:
            return 1.0
        return (self.finest_resolution / self.base_resolution) ** (1.0 / (self.levels - 1))


@dataclass(frozen=True)
class FieldTrainingConfig:
    """How a field fitted from the first photon (feature grid, Gaussian mixture) takes its steps.

    Attributes:
        batch_photons: Photons per batch (batches are cut at checkpoints).
        steps: ``single`` (one step per batch), ``batch-multiple``
            (``multiple_steps`` steps on the batch) or ``multiple``
            (``multiple_steps`` steps on all photons so far).
        multiple_steps: Steps per batch for the multiple programs.
        adam_betas: Adam's moment decay rates.
        adam_epsilon: Adam's denominator floor, on gradients divided by the
            flux estimate.
        lr_decay_batches: ``t0`` in the decay ``(1 + t / t0) ** -kappa``.
        lr_decay_exponent: ``kappa``, in (0, 1]; (1/2, 1] for convergence.
        ema_decay: Decay of an exponential moving average of all parameters;
            checkpoints record the average. Zero records the live parameters.
        quadrature_grid: Side of the midpoint grid integrating the field for
            maximum likelihood and the prequential score (the ratio
            objectives need no integral).
        weighting: ``earlier-flux``: each photon weighs ``W / k``, ``W`` the
            count over elapsed time of the earlier photons, and NCE's
            reference scale is ``W`` (biased: ``E[n / t_n] = n / (n - 1)
            Phi``, and ``W`` enters NCE nonlinearly). ``exposure``: each photon
            weighs one, the reference (or integral) term is multiplied by the
            batch's duration, and NCE's reference scale is the field's current
            scale; the expected step is then proportional to the population
            gradient for every Bregman generator. Under ``exposure`` the first
            photon only starts the clock and the second sets the initial
            scale, ``1 / t_2``.
    """

    batch_photons: int = 1
    steps: str = "single"
    multiple_steps: int = 4
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_epsilon: float = 1e-15
    lr_decay_batches: float = 50.0
    lr_decay_exponent: float = 0.5
    ema_decay: float = 0.0
    quadrature_grid: int = 128
    # User direction (2026-10-07): "Our gradients need to be unbiased, even
    # for small photon counts."
    weighting: str = "exposure"

    def __post_init__(self) -> None:
        if self.weighting not in ("earlier-flux", "exposure"):
            raise ValueError("weighting must be earlier-flux or exposure")
        if self.batch_photons <= 0 or self.multiple_steps <= 0 or self.quadrature_grid <= 0:
            raise ValueError("batch_photons and multiple_steps must be positive")
        if self.steps not in ("single", "batch-multiple", "multiple"):
            raise ValueError("steps must be single, batch-multiple or multiple")
        if not 0.0 < self.lr_decay_exponent <= 1.0 or self.lr_decay_batches <= 0.0:
            raise ValueError("lr_decay_exponent must lie in (0, 1] and lr_decay_batches be positive")
        if not 0.0 <= self.ema_decay < 1.0 or self.adam_epsilon <= 0.0:
            raise ValueError("ema_decay must lie in [0, 1) and adam_epsilon be positive")


@dataclass(frozen=True)
class GridFieldMethod:
    """The feature grid fitted by gradient steps from the first photon."""

    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    training: FieldTrainingConfig = field(default_factory=FieldTrainingConfig)
    grid: GridConfig = field(default_factory=GridConfig)

    def __post_init__(self) -> None:
        if self.objective.reference != "uniform":
            raise ValueError("the feature grid has no initial photons for a pilot reference")


@dataclass(frozen=True)
class MixtureConfig:
    """Unstructured Gaussians whose features come from a hash grid, decoded by a tiny-cuda-nn MLP.

    The flux is ``exp(b + g(s(x)))``, ``s(x)`` the sum over the ``neighbors``
    nearest centers of each Gaussian's magnitude times its density shape
    times its feature, the hash grid queried at its center (unnormalized);
    the MLP head comes after that accumulation. Centers start on a regular
    grid. ``grid`` gives the hash grid, the decoder, and their rates.

    Attributes:
        grid: The feature grid's encoding and decoder (its ``grid_lr``,
            ``decoder_lr`` and ``scale_lr`` apply here).
        grid_side: Gaussians per side of the initial grid of centers.
        neighbors: Nearest centers summed at each point (FAISS, exact).
        initial_scale: Initial standard deviation, in grid spacings.
        center_lr: Adam rate of the centers, in grid spacings.
        shape_lr: Adam rate of the log standard deviations and the shear.
        magnitude_lr: Adam rate of the log-magnitudes.
    """

    grid: GridConfig = field(default_factory=GridConfig)
    grid_side: int = 64
    neighbors: int = 16
    initial_scale: float = 1.0
    center_lr: float = 0.05
    shape_lr: float = 0.01
    magnitude_lr: float = 0.01

    def __post_init__(self) -> None:
        if min(self.grid_side, self.neighbors) <= 0:
            raise ValueError("mixture sizes must be positive")
        if self.neighbors > self.grid_side ** 2:
            raise ValueError("neighbors cannot exceed the number of Gaussians")
        if min(self.initial_scale, self.center_lr, self.shape_lr, self.magnitude_lr) <= 0.0:
            raise ValueError("mixture scales and rates must be positive")


@dataclass(frozen=True)
class MixtureFieldMethod:
    """The Gaussian feature mixture fitted by gradient steps from the first photon."""

    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    training: FieldTrainingConfig = field(default_factory=FieldTrainingConfig)
    mixture: MixtureConfig = field(default_factory=MixtureConfig)

    def __post_init__(self) -> None:
        if self.objective.reference != "uniform":
            raise ValueError("the Gaussian mixture has no initial photons for a pilot reference")


@dataclass(frozen=True)
class DeepPriorConfig:
    """A deep image prior: a convolutional encoder-decoder from a fixed random input to the flux image.

    Attributes:
        resolution: Side of the output image; the field is its bilinear
            interpolation.
        input_channels: Channels of the fixed random input (at the output
            resolution).
        channels: Channels per encoder-decoder level.
        levels: Encoder-decoder levels (each halves the resolution).
        skip_channels: Channels of each skip connection.
        input_scale: The fixed input is uniform on ``[0, input_scale]``.
        network_lr: Adam rate of the network weights.
        scale_lr: Adam rate of the log-scale ``b``.
        output_activation: ``exp`` or ``softplus``, as for the grid.
        initialization: Path of a meta-learned initialization (network
            weights and fixed input, written by ``deep_prior.meta_train``);
            empty for a random initialization from the ``prior`` domain. The
            file's stamped architecture must equal this configuration's.
    """

    resolution: int = 256
    input_channels: int = 16
    channels: int = 64
    levels: int = 4
    skip_channels: int = 4
    input_scale: float = 0.1
    network_lr: float = 3e-4
    scale_lr: float = 1e-2
    output_activation: str = "softplus"
    initialization: str = ""

    def __post_init__(self) -> None:
        if min(self.resolution, self.input_channels, self.channels, self.levels, self.skip_channels) <= 0:
            raise ValueError("deep prior sizes must be positive")
        if self.resolution % (2 ** self.levels):
            raise ValueError("resolution must be divisible by 2 ** levels")
        if min(self.input_scale, self.network_lr, self.scale_lr) <= 0.0:
            raise ValueError("deep prior scales and rates must be positive")
        if self.output_activation not in OUTPUT_ACTIVATIONS:
            raise ValueError(f"output_activation must be one of {OUTPUT_ACTIVATIONS}")


@dataclass(frozen=True)
class DeepPriorMethod:
    """The deep image prior fitted by gradient steps from the first photon."""

    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    training: FieldTrainingConfig = field(default_factory=FieldTrainingConfig)
    prior: DeepPriorConfig = field(default_factory=DeepPriorConfig)

    def __post_init__(self) -> None:
        if self.objective.reference != "uniform":
            raise ValueError("the deep prior has no initial photons for a pilot reference")


@dataclass(frozen=True)
class PriorMetaConfig:
    """Reptile meta-training of the deep prior's initialization on training photographs.

    Each iteration draws a photograph and a random crop, simulates a stream
    of ``photons`` photons from it, runs the online fit of ``method`` from
    the current initialization, and moves the initialization toward the
    fitted weights by ``meta_rate``, decayed linearly to zero.

    Attributes:
        method: The deep-prior method of the inner fits (objective, steps,
            architecture); its ``initialization`` must be empty.
        iterations: Meta-iterations.
        photons: Photons per inner stream.
        meta_rate: Initial Reptile step (fraction of the way to the fit).
        reduction: Box-averaging of each photograph when loaded.
        crop: Side of the random crop, in loaded pixels; averaged to the
            prior's resolution.
        validation_every: Iterations between validations and checkpoints.
        validation_streams: Streams per tuning image at each validation.
        seed: Base seed of the meta-training streams.
        redraw_input: Draw a fresh fixed input for every inner fit, so the
            initialization cannot store structure tied to one input array
            (with one input, Reptile learned a fixed output pattern that
            every fit inherited); the stored initialization keeps the first
            draw.
    """

    method: DeepPriorMethod = field(default_factory=DeepPriorMethod)
    iterations: int = 1000
    photons: int = 500
    meta_rate: float = 0.1
    reduction: int = 2
    crop: int = 512
    validation_every: int = 100
    validation_streams: int = 2
    seed: int = 0
    redraw_input: bool = False

    def __post_init__(self) -> None:
        if self.method.prior.initialization:
            raise ValueError("meta-training starts from a random initialization")
        if min(self.iterations, self.photons, self.reduction, self.crop, self.validation_every,
               self.validation_streams) <= 0:
            raise ValueError("meta-training counts must be positive")
        if not 0.0 < self.meta_rate <= 1.0:
            raise ValueError("meta_rate must be in (0, 1]")
        if self.crop % self.method.prior.resolution:
            raise ValueError("crop must be a multiple of the prior's resolution")


@dataclass(frozen=True)
class SelectedFieldMethod:
    """Field candidates fitted on the same stream; each checkpoint reports the best by prequential score.

    The candidates differ in their effective scale (a grid's finest level, a
    mixture's width or density). Each is fitted from the first photon with
    its prequential score, the Poisson log-likelihood of every batch under the
    field fitted before the batch arrived; at each checkpoint the candidate
    with the highest cumulative score so far is reported. The choice uses only
    the stream's own photons, as a cross-validated bandwidth does for a KDE
    (user direction, 2026-10-08: per-stream scale selection).

    Attributes:
        candidates: Two or more grid or mixture methods.
    """

    candidates: tuple = ()

    def __post_init__(self) -> None:
        if len(self.candidates) < 2:
            raise ValueError("scale selection needs at least two candidates")
        if not all(isinstance(candidate, (GridFieldMethod, MixtureFieldMethod, DeepPriorMethod))
                   for candidate in self.candidates):
            raise ValueError("candidates must be grid, mixture or deep-prior methods")


@dataclass(frozen=True)
class MeshSamplerMethod:
    """The mesh sampled by HMC with topology moves after the last photon."""

    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    mesh: MeshConfig = field(default_factory=MeshConfig)


@dataclass(frozen=True)
class GroundTruthMethod:
    """The initial mesh fitted to the true image: a reference, not an estimator."""

    fit: GroundTruthConfig = field(default_factory=GroundTruthConfig)
    mesh: MeshConfig = field(default_factory=MeshConfig)


@dataclass(frozen=True)
class BaselineMethod:
    """A kernel-family flux estimate from all photons of the run."""

    baseline: BaselineConfig = field(default_factory=BaselineConfig)


Method = (InitialFitMethod | MeshGradientMethod | FeatureMeshMethod | GridFieldMethod | MixtureFieldMethod
          | DeepPriorMethod | SelectedFieldMethod | MeshSamplerMethod | GroundTruthMethod | BaselineMethod)


@dataclass(frozen=True)
class EvaluationConfig:
    """How reconstructions are scored against the true image.

    Attributes:
        supersample: Samples per pixel side when rasterizing an estimate to
            pixel averages.
        pyramid_min: Coarsest side of the 2x2 box pyramid of errors.
        saved_reconstructions: Replicates whose full reconstruction is saved.
        prequential: Whether runs compute their prequential score (used by
            selection; it costs one quadrature per batch for the mesh).
    """

    supersample: int = 1
    pyramid_min: int = 16
    saved_reconstructions: int = 2
    prequential: bool = False

    def __post_init__(self) -> None:
        if self.supersample <= 0 or self.pyramid_min <= 0 or self.saved_reconstructions < 0:
            raise ValueError("evaluation sizes must be positive")


@dataclass(frozen=True)
class PhotonFluxExperimentConfig:
    """One complete experiment: a stream description, a method, replicates.

    Attributes:
        experiment_name: Set by the preset registry to the preset's name.
        stream: The image and its photon counts.
        method: The workflow and its parameters.
        evaluation: Scoring against the true image.
        first_replicate: Seed of the first replicate stream.
        replicates: Number of replicate streams, seeds ``first_replicate``
            onward; every arm with the same seeds sees the same streams.
        workers: Processes running replicates in parallel.
        output_root: Directory that receives the run directory.
        data_root: Directory holding the downloaded images.
        stream_cache: Directory caching simulated streams by configuration
            and seed; ``None`` simulates every stream afresh.
    """

    experiment_name: str
    stream: StreamConfig = field(default_factory=StreamConfig)
    method: Method = field(default_factory=MeshGradientMethod)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    first_replicate: int = 0
    replicates: int = 64
    workers: int = 24
    output_root: str = "outputs"
    data_root: str = "data/resources/kodak"
    stream_cache: str | None = "outputs/streams"

    def __post_init__(self) -> None:
        if self.first_replicate < 0 or self.replicates <= 0 or self.workers <= 0:
            raise ValueError("replicate ranges and workers must be positive")
