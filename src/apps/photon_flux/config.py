"""Configuration of the photon-flux application.

Every numerical parameter has one field and one owner. The dataclasses are
frozen; runtime code reads them and records derived state elsewhere. An
experiment pairs one photon-stream description with one method. The method
types are separate workflows (the initial Voronoi fit alone, gradient
fitting of the mesh, sampling of the mesh, the ground-truth fit, and the
kernel baselines); the entry resolves the workflow from the method's type
through a table.

Units: positions live on the unit square. The flux is the true image's linear
luminance, read as photons per unit area per unit time. Exposures are in the
same time unit, so a period of duration ``tau`` over a pixel of flux ``L``
and area ``a`` expects ``tau * L * a`` photons.
"""

from __future__ import annotations

from dataclasses import dataclass, field


OBJECTIVES = ("mle", "power", "nce")
REFERENCES = ("uniform", "pilot")
STEP_PROGRAMS = ("single", "multiple", "lbfgs")
EXCHANGE_RULES = ("none", "length", "objective")
SAMPLER_ESTIMATES = ("posterior-mean", "anneal")
SAMPLER_OBJECTIVES = ("mle", "nce")
BASELINES = ("kde", "knn", "abramson", "progressive", "voronoi", "dtfe",
             "voronoi-resampled")


@dataclass(frozen=True)
class StreamConfig:
    """One simulated photon stream: the true image and its exposure periods.

    Attributes:
        image: A Kodak image (``kodim01`` to ``kodim24``) or a gate test image
            (``test-constant``, ``test-ramp``, ``test-bump``).
        resolution: Side of the square true image, in pixels.
        expected_count: Expected photons over all periods, the initial one
            included.
        initial_count_scale: ``c`` in the initial period's expected count
            ``c * expected_count ** initial_count_power``.
        initial_count_power: The exponent of that schedule; zero fixes the
            initial expected count at ``initial_count_scale``.
        period_center_count: Expected photons in a subsequent period of the
            center duration.
        period_duration_spread: Ratio of the longest to the shortest
            subsequent period; durations are log-uniform over that ratio
            around the center duration. One gives equal periods.
    """

    image: str = "kodim01"
    resolution: int = 512
    expected_count: float = 500.0
    initial_count_scale: float = 4.0
    initial_count_power: float = 1.0 / 3.0
    period_center_count: float = 4.0
    period_duration_spread: float = 16.0

    def __post_init__(self) -> None:
        if self.resolution <= 0 or self.expected_count <= 0.0:
            raise ValueError("resolution and expected_count must be positive")
        if self.initial_count_scale <= 0.0 or self.initial_count_power < 0.0:
            raise ValueError("the initial count schedule must be positive")
        if self.period_center_count <= 0.0 or self.period_duration_spread < 1.0:
            raise ValueError("periods need a positive count and a spread of at least one")
        if self.initial_expected_count >= self.expected_count:
            raise ValueError("the initial period must expect fewer photons than the run")

    @property
    def initial_expected_count(self) -> float:
        """Expected photons in the initial period."""
        return self.initial_count_scale * self.expected_count ** self.initial_count_power


@dataclass(frozen=True)
class MeshConfig:
    """The Voronoi-corner mesh and its quadrature.

    Attributes:
        step_fraction: A corner moves at most this fraction of the largest
            displacement its cells allow before one turns non-convex.
        quadrature_subdivisions: Each fan triangle of a cell is split into
            ``4 ** quadrature_subdivisions`` triangles before the degree-5
            Gauss rule is applied.
    """

    step_fraction: float = 0.8
    quadrature_subdivisions: int = 1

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
            evaluation, so that a period with few photons still sees the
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
    """How the mesh parameters are updated as exposure periods arrive.

    Attributes:
        steps: ``single`` (one Adam step per period on its photons, learning
            rate scaled by the period's duration), ``multiple`` (Adam steps
            on all photons received so far), or ``lbfgs`` (L-BFGS on all
            photons received so far).
        free_corners: Whether corner positions are optimized; colors always
            are.
        position_lr: Adam step for corner positions, in units of the initial
            mean photon spacing ``1 / sqrt(M)``.
        color_lr: Adam step for log-colors.
        lr_decay_periods: ``t0`` in the decay ``(1 + t / t0) ** -0.5`` over
            the period index ``t``.
        multiple_steps: Adam steps per period for ``multiple``.
        lbfgs_iterations: L-BFGS iterations per period for ``lbfgs``.
        lbfgs_memory: Curvature pairs kept by L-BFGS.
        adam_betas: Adam's moment decay rates.
    """

    steps: str = "single"
    free_corners: bool = True
    position_lr: float = 0.05
    color_lr: float = 0.1
    lr_decay_periods: float = 20.0
    multiple_steps: int = 4
    lbfgs_iterations: int = 5
    lbfgs_memory: int = 10
    adam_betas: tuple[float, float] = (0.9, 0.99)

    def __post_init__(self) -> None:
        if self.steps not in STEP_PROGRAMS:
            raise ValueError(f"steps {self.steps!r} is not one of {STEP_PROGRAMS}")
        if self.position_lr < 0.0 or self.color_lr <= 0.0 or self.lr_decay_periods <= 0.0:
            raise ValueError("learning rates and the decay horizon must be positive")
        if self.multiple_steps <= 0 or self.lbfgs_iterations <= 0 or self.lbfgs_memory <= 0:
            raise ValueError("step budgets must be positive")


@dataclass(frozen=True)
class TopologyConfig:
    """Topology moves between gradient steps.

    Attributes:
        interval_periods: Periods between rounds of exchanges and merges.
        exchange_rule: ``none``, ``length`` (exchange edges shorter than
            ``exchange_length_fraction`` of the mean edge length), or
            ``objective`` (exchange an edge when that lowers the objective).
        exchange_length_fraction: Edge-length threshold of the ``length``
            rule, relative to the mean interior edge length.
        divisions: Whether arriving photons are promoted to cell centers so
            that the cell count follows ``division_scale * n ** (1/3)``.
        division_scale: ``M0`` of that growth target.
        merges: Whether two cells merge when that lowers the objective.
        candidates_per_round: Edges tried per round by the objective-driven
            rules.
    """

    interval_periods: int = 5
    exchange_rule: str = "none"
    exchange_length_fraction: float = 0.2
    divisions: bool = False
    division_scale: float = 4.0
    merges: bool = False
    candidates_per_round: int = 16

    def __post_init__(self) -> None:
        if self.exchange_rule not in EXCHANGE_RULES:
            raise ValueError(f"exchange_rule {self.exchange_rule!r} is not one of {EXCHANGE_RULES}")
        if self.interval_periods <= 0 or self.candidates_per_round <= 0:
            raise ValueError("interval_periods and candidates_per_round must be positive")
        if not 0.0 < self.exchange_length_fraction < 1.0 or self.division_scale <= 0.0:
            raise ValueError("exchange_length_fraction must lie in (0, 1) and division_scale be positive")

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
        iterations: Chain iterations after burn-in.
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
        neighbors_scale: ``k0`` in ``k = k0 * N ** (2/3)`` (k-NN).
        progressive_alpha: Radius decay of the progressive KDE.
        progressive_initial_radius: The first photon's kernel radius.
        retention: Thinning retention of the resample-smoothed Voronoi
            estimate.
        resamples: Thinnings averaged by the resample-smoothed estimate.
    """

    name: str = "kde"
    bandwidth_scale: float = 0.3
    neighbors_scale: float = 1.0
    progressive_alpha: float = 2.0 / 3.0
    progressive_initial_radius: float = 0.2
    retention: float = 0.5
    resamples: int = 50

    def __post_init__(self) -> None:
        if self.name not in BASELINES:
            raise ValueError(f"baseline {self.name!r} is not one of {BASELINES}")
        if min(self.bandwidth_scale, self.neighbors_scale, self.progressive_initial_radius) <= 0.0:
            raise ValueError("smoothing scales must be positive")
        if not 0.0 < self.progressive_alpha < 1.0 or not 0.0 < self.retention <= 1.0:
            raise ValueError("progressive_alpha must lie in (0, 1) and retention in (0, 1]")
        if self.resamples <= 0:
            raise ValueError("resamples must be positive")


@dataclass(frozen=True)
class InitialFitMethod:
    """The initial Voronoi fit alone, with no subsequent photons used."""

    mesh: MeshConfig = field(default_factory=MeshConfig)


@dataclass(frozen=True)
class MeshGradientMethod:
    """The mesh fitted by gradient steps as periods arrive."""

    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    mesh: MeshConfig = field(default_factory=MeshConfig)


@dataclass(frozen=True)
class MeshSamplerMethod:
    """The mesh sampled by HMC with topology moves after the last period."""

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


Method = (InitialFitMethod | MeshGradientMethod | MeshSamplerMethod | GroundTruthMethod
          | BaselineMethod)


@dataclass(frozen=True)
class EvaluationConfig:
    """How reconstructions are scored against the true image.

    Attributes:
        supersample: Samples per pixel side when rasterizing an estimate to
            pixel averages.
        pyramid_min: Coarsest side of the 2x2 box pyramid of errors.
        saved_reconstructions: Replicates whose full reconstruction is saved.
        prequential: Whether baselines also compute their prequential score
            (mesh workflows always do, at no extra cost).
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
        stream: The image and its exposure periods.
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
