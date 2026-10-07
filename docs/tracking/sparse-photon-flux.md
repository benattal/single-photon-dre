# Sparse-photon flux reconstruction: tracker

[Plan](../plans/sparse-photon-flux.md) ·
[Concept](../concepts/sparse-photon-flux.md)

Current state: the application scaffold (todo 3) has landed; the 24 Kodak
images are downloaded. Resume point: plan todo 4, the simulator gates.

## 2026-10-07 16:05 — Todo 3 landed: application scaffold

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
