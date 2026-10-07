# Third-party code

Standalone baselines, reference implementations, and vendored dependencies.
Maintained source under `src/` never imports from here; a baseline runs
through its own entry point and environment.

Prefer a git submodule pinned to a commit (`git submodule add <url>
third_party/<name>`) over a copied tree. When code must be vendored, record
its upstream URL, commit, and license in a README beside it, and keep local
modifications in separate commits.

## Components

- `bidirectional-radiance-caching`: submodule on the `adjoint` branch of
  github.com/benattal/bidirectional-radiance-caching. It is the reference
  for the weighted-sample density ratio and noise contrastive objectives
  (its radiance-measure DRE concept and shared density-ratio objectives).
  It is read, not run or imported. After cloning this repository, fetch it
  with `git submodule update --init`.
