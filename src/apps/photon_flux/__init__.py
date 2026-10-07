"""Photon-flux application: a flux image recovered from a sparse photon stream.

A Voronoi-corner mesh is initialized from the first photons and fitted to
the subsequent ones by maximum likelihood, density ratio estimation or noise
contrastive estimation, and compared with kernel-family baselines against
the true image. See ``docs/concepts/sparse-photon-flux.md``.
"""
