# Sparse-photon flux reconstruction: tracker

[Plan](../plans/sparse-photon-flux.md) ·
[Concept](../concepts/sparse-photon-flux.md)

Current state: the plan, concept and tracker are written and the repository
has its initial commit. No application code exists yet. Resume point: plan
todo 2, the application scaffold.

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
the third became plan todos 9 and 10 and research question Q5.

Readings of the idea that the user may want to revisit:

- "Mesh vertex positions" and "Voronoi cell" are one structure: the sites
  (photons) are the vertices of the Delaunay triangulation dual to their
  Voronoi diagram, and "colors interpolated between" is linear
  interpolation on its triangles. The concept explains why linear
  interpolation, rather than one value per cell, gives the sites a gradient.
- "Ground truth solution" among the step options became two arms: S∞, the
  converged empirical optimum of the objective (values only, because the
  empirical objective has no minimizer once positions are free), and the
  oracle fit to the true flux, which measures what the mesh can express.
- "Mesh vertex colors" are luminance values first; color as a marked
  process is an extension (todo 14).

- Landed: the plan, the concept, this tracker, index and navigation
  entries, and the initial commit of the template repository.
- Next: plan todo 2.
