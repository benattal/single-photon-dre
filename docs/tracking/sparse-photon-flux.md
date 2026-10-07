# Sparse-photon flux reconstruction: tracker

[Plan](../plans/sparse-photon-flux.md) ·
[Concept](../concepts/sparse-photon-flux.md)

Current state: todos 4 to 11 have passed their gates. The protocol is being
redesigned around an initial mesh of at least 100 photons with results at
100 to 500 photons (entry 17:06); the earlier selection run was stopped.
Resume point: the redesign, then selection and the main grid.

## 2026-10-07 17:06 — Initial mesh of 100 photons; parameters to explore

User directions (2026-10-07): "Got it. Have you tried different optimizers?
Single gradient step per batch with many smaller batches of the arriving
photons? Multiple gradients steps per batch? Full analytical solution? More
hyperparams for optimization are available here for optimization based
methods"; "Show me some images please"; "Then you can continue with
comparisons"; "Show me reconstructed images first"; "Stop. In the initial
results you shared, the mesh has nowhere near 100 cells. I asked you to
construct the initial mesh from the first 100 photons. What happened here?";
"This can also be a free parameter. Please use 100 as the minimum for now.";
"Please note the suggestions I've made — parameters that can be played
with, and then continue".

- Reconstructions of kodim05, kodim15 and kodim23 at 500 photons (untuned)
  were sent. Reading: the mesh beat every KDE on kodim15 (0.303 against
  0.320 to 0.375) and was close on the others; bright wedges spread from
  single corners; the mesh fitted to the true image reached 0.10 to 0.40.
- The initial mesh had 19 to 32 cells because the plan set the initial count
  to 4 N^(1/3) photons, a choice of mine listed among the plan's additions.
  The user's intent: the initial mesh is built from the first 100 photons,
  the count is a free parameter with minimum 100, and results run up to 500
  photons in total.
- Parameters the user named for the optimization-based methods: the
  optimizer itself; a single gradient step per batch with many smaller
  batches of arriving photons; multiple gradient steps per batch; the full
  analytical solution; more optimization hyperparameters.
- Stopped the selection run (PIDs 67906, 67908 and its workers); it tuned
  the old design.
- Next: initial count >= 100 (default 100), streams to exactly 500 photons
  scored at 100, 200, 300, 400 and 500; new step programs (several steps on
  each batch, colors solved exactly per batch, SGD with momentum); selection
  over learning rates, then over decay horizon, moment rates and step
  fraction; then the main grid.

## 2026-10-07 17:00 — Results stay within 500 photons

User directions (2026-10-07): "How are things going?"; "Can you show me the
best results so far?"; "Why are we running NCE with such high counts? The
goal was to produce results with up to 500 total photons"; "Answer my
questions first".

- Answered: the counts above 500 were only correctness gates (objective
  agreement at 1e5 and 1e6, the KDE slope to 1e5, the O(N log N) timing to
  1e6); every comparison uses 100, 200 and 500 photons. Untuned readings on
  kodim01 were shown; no main-grid results exist yet.
- Dropped the planned fixed-KDE curve to 1e5 photons. Photon efficiency now
  reads the KDE arm's own 100 to 500 curve from the main grid.
- Fitter: a step whose objective or gradient is non-finite leaves the mesh
  unchanged and is counted (`skipped_steps`); selection ignores candidates
  with a non-finite mean score. Two overflow warnings appeared during
  selection.
- Next: selection results, then the main grid.

## 2026-10-07 16:41 — Gates of todos 4 to 11; sampler; selection launched

User directions (2026-10-07): "Could you please share copies of the data
used as pngs as well?"; "How are things going?". The 24 processed true
images were sent as PNGs (8-bit display and 16-bit linear) with a contact
sheet; `scripts/figures/export_true_images.py` regenerates them.

- Unit gates pass (71 tests): Poisson dispersion at 1e6 photons; weighted
  photons average to the true flux for equal and unequal periods; seeds
  reproduce; sRGB decoding; evaluation zero and closed form; FAISS
  neighbors and float64 radii equal brute force; initial fit tiles the
  square; mean value coordinates equal barycentric on triangles and
  reproduce the ramp; 200 random large steps keep every cell convex;
  tracked cells equal exhaustive location; quadrature converges (level 1
  below 1e-5 relative); derivatives of every objective match central
  differences to 1e-6, total and reference term; sampled reference term
  converges to the quadrature integral as R^-1/2; every objective's
  population gradient vanishes at F = L; EM reaches KKT residual below
  1e-8; multiple Adam steps with fixed corners reach the EM colors;
  exchanges, divisions and merges keep cells convex; promoted photons leave
  the objective; objective-driven moves never raise it; a merge exactly
  inverts a division (log-ratios cancel to 1e-6); an exchange is undone by
  the opposite turn; an exchange-only chain visits states in proportion to
  the posterior.
- Heavy gates (`scripts/verify/verify_photon_flux_gates.py`,
  `outputs/gates/*.json`): KDE slope -0.651 and progressive -0.642 against
  -2/3 (bump image, 1e2 to 1e5 photons), raw Voronoi tail slope -0.025;
  initial fit time over N log N within a factor 1.63 for N = 1e3 to 1e6
  (268 s at 1e6); ground-truth fit 3.6e-10 (constant) and 6.3e-11 (ramp);
  Geweke z = -1.17 and -0.86.
- Objective agreement at 1e5 photons: median relative color error 0.028 to
  0.048 for every objective (sampling noise about 0.04). The first version
  required NCE's colors to agree across nu within 0.03; they agreed within
  0.043, at the sampling-noise level, because each objective's fit drew
  its own minibatches. The gate now fits nu = 1 and nu = 64 on the same
  photons with the same minibatches: median difference 0.0014 at 1e5
  photons and 0.0007 at 1e6 (PASS, 1683 s).
- Found and fixed: the mesh stored each cell's closing-edge neighbor at the
  wrong padded index, so the location walk fell back to exhaustive search
  (results unchanged, location about 3x faster). Merges must remove the
  edge's reflex corners; merges as first written never applied on a Voronoi
  mesh.
- Readings (not verdicts): the generalized posterior strongly penalizes new
  corners (unit prior density per coordinate against a proposal confined
  near an edge), so chains rarely accept divisions; the Geweke chain sits at
  3.9 cells for a Poisson prior mean of 6. Accumulated-photon arms
  (multiple steps, L-BFGS) overfit at default rates, as the well-posedness
  argument predicts.
- Speed: one sample per pixel for smooth fields (error change 7e-7), 4 x 4
  for the Voronoi estimate (4% change), 2 x 2 for its resampled form;
  streams cached by configuration and seed (identical results).
- Launched: `scripts/regression/select_photon_flux.py`, all selectable arms,
  counts 100/200/500, 8 replicates on kodim01 and kodim24, 24 workers.
- Next: fill `SELECTED`, run the main grid.

## 2026-10-07 15:57 — Todo 3 landed: application scaffold

Stop-hook direction (2026-10-07): "Polish the plan, then execute it
(complete the tasks in it)".

- Landed: `src/apps/photon_flux/` (config, presets, entry, data, photons,
  neighbors, mesh, objectives, fitting, baselines, evaluation, experiment),
  replacing the template's example application; pinned requirements; the
  Kodak download script and `data/kodak/` (source, rights, checksums).
- The usual Kodak host refuses scripted downloads (HTTP 401); the images
  come from the Purdue mirror of the Photo CD sampler at 3072 x 2048, so
  the plan's data section now names that source and its rights statement.
- Drafted for the user's approval: the contribution and project-model
  paragraphs and the representation-form lever in both agent files.
- Gate: source-tree audit 0 findings; architecture and unit tests pass;
  `flux-smoke` runs on CPU.
- Readings (kodim01, 500 expected photons, untuned, three seeds; not
  verdicts): full-resolution relative squared error 0.24 for the base arm
  and colors-only, against 0.231 for the constant true mean and 0.205 to
  0.21 for fixed KDE, k-NN and progressive KDE. One base run shrank a cell
  to area 4e-16. A fit takes 2 to 3 s on one core.
- Next: todo 4, the simulator gates.

## 2026-10-07 15:28 — Flux in absolute units over exposure periods

User directions (2026-10-07): "I see, you were accounting for exposure
time? I suppose that is okay"; "Yeah i think absolute units might be
better, since subsequent photons might not come in at uniform times (e.g.
same exposure period for each photon). I would still fit the parametric
representation to flux"; "And recover flux from the KDE approaches".

- Photons are collected over exposure periods: an initial period of
  duration $T_0$ and subsequent periods of unequal durations. Each photon is
  weighted by one over the exposure that collected it, so the weighted
  photons estimate the flux in absolute units.
- The initial Voronoi fit stays all at once over the initial period's $M$
  photons, with cell flux $1/(T_0 \cdot \text{cell area})$.
- The mesh and every KDE baseline recover the flux and are compared with
  the true image in those units. A single gradient step per period scales
  its learning rate by the period's duration (inverse-variance weighting).
- Next: plan todo 3.

## 2026-10-07 15:23 — Initial fit from the M photons at once; no time

User directions (2026-10-07): "Excuse me? Why is t_M appearing in the
denominator here"; "Compute the initial fit from the initial M photons all
at once. I have no idea why you are putting time in the denominator".

- Arrival times are gone from the method. The initial fit gives each cell
  the Voronoi estimate $1/(M \cdot \text{cell area})$ from the $M$ initial
  photons at once; the subsequent photons enter through their sample mean;
  every method estimates the true image normalized to unit integral and is
  compared with it.
- Next: plan todo 3.

## 2026-10-07 15:19 — Spec vetted; Voronoi corners, weighted DRE, no closed forms

User directions (2026-10-07): "Concerning that this wasn't obvious to you.
We're comparing the reconstructed fit to the true image."; "I clearly
stated linearly interpolated colors across vertices."; asked which points
are the mesh vertices, the user chose "Voronoi cell corners"; "A closed
form integral is also not required for DRE/NCE"; "Please vet the plan
against my initial message. Please make sure: what the initial voronoi fit
is and how it is computed is obvious; what is being optimized is obvious;
please pull bidirectional-radiance-caching from my GitHub (username
benattal), and checkout the adjoint branch. This should provide some
context in DRE/NCE, especially in the weighted sample setting"; "Put the
pulled repo in third party"; "We are avoiding using closed form integrals
so that we can use general representations. DRE NCE support this. MLE
requires quadrature".

- The mesh vertices are the Voronoi cell corners; colors are interpolated
  across each cell from its corners (mean value coordinates), and cells stay
  convex.
- The objectives use only point evaluations: DRE and NCE estimate their
  integrals with reference samples, maximum likelihood with quadrature.
- Following the radiance-measure DRE concept of the reference repository,
  the subsequent photons are weighted by one over the remaining exposure and
  the fit targets the flux itself; the power family uses that repository's
  parameterization $a$.
- The plan opens with the initial Voronoi fit and the optimized parameters,
  and maps every item of the initial direction to its place in the plan,
  with the plan's own additions listed separately.
- Landed: `third_party/bidirectional-radiance-caching` as a submodule at
  `88abdd9`, the adjoint branch.
- Next: plan todo 3.

## 2026-10-07 15:03 — Ground truth, data and noise clarified

User direction (2026-10-07): "The ground truth is the actual image..is that
not clear?"; "You do not need to use an astronomy image. Use natural images.
The underlying image structure need not be sparse. The photon stream
observations are."; "Yes the vertex positions are noisy. That is the point."

- The "ground truth solution" arm is the mesh fitted to the actual image.
  The separate converged-empirical-optimum arm is gone; its closed forms
  remain as gates of the objectives todo.
- The data are the 24 Kodak images (two tuning, 22 evaluation). The
  astronomy image and the sparse-structure test images are gone; a
  constant, a linear ramp and a Gaussian bump remain for the gates only.
- The concept states the noise in the initial mesh, in its photon-placed
  positions and its values, as what optimizing on subsequent photons
  reduces.

## 2026-10-07 14:47 — Plan written and repository initialized

User direction (2026-10-07): "In this repository, I want to create a
research project idea" to "Recover a flux image from a very spatially sparse
photon stream" of "100-500 photons" with "an expressive parametric
representation" optimized with "Maximum likelihood estimation", "Density
ratio estimation" and "Noise contrastive estimation"; "Create a plan in
docs/plans elaborating on this idea" and "Create an initial commit".

User directions during the same task (2026-10-07):

- "For the record, the initial voronoi fit should be able to be computed in
  O(NlogN) time, where N is the number of received photons."
- "Please use FAISS for any KNN related utilities"
- "It would be nice if part of the optimization process enabled topology
  changes to the mesh/diagram" and "Potentially using something like
  hamiltonian MCMC to optimize the objectives could be a good idea,
  especially if topology changes are involved".

The first two are recorded as rules in the plan and in both agent files;
the third became the topology and sampler todos and research question Q5.

- Landed: the plan, the concept, this tracker, index and navigation
  entries, and the initial commit of the template repository.
- Next: plan todo 2.
