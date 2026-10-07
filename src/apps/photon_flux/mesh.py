"""The Voronoi-corner mesh: initial fit, field, location, quadrature, limits, topology.

The mesh tiles the unit square with convex cells. Its vertices are the cell
corners; each corner carries a position and a log-color ``u`` (color
``c = exp(u)``, a flux in photons per unit area per unit time). Inside a
cell the colors are interpolated with mean value coordinates, so the field
is linear along every edge and continuous across cells. Cells are lists of
corner indices in counterclockwise order of the ``(x, y)`` coordinates.

Corner kinds fix which coordinates move: interior corners move in the
plane, corners on an image edge slide along it, and the four image corners
stay fixed. Cells stay convex: every displacement is limited so that no
corner angle reaches ``pi``, which with the fixed outer boundary keeps the
cells from overlapping and the mean value coordinates positive.

The field and the quadrature are written in PyTorch so that objectives can
be differentiated with respect to positions and log-colors; geometry that
is not differentiated (location, limits, topology) is NumPy.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import Voronoi

from src.apps.photon_flux.neighbors import NearestPointIndex, exact_nearest


INTERIOR, LEFT, RIGHT, BOTTOM, TOP, FIXED = range(6)
# Free coordinates of each corner kind, indexed by kind.
FREE_COORDINATES = np.array(
    [[1, 1], [0, 1], [0, 1], [1, 0], [1, 0], [0, 0]], np.float64)
BOUNDARY_SNAP = 1e-9
COLLINEAR_AREA = 1e-15
INSIDE_TOLERANCE = 1e-13
MAX_WALK_STEPS = 256

# Dunavant's degree-5 rule on the reference triangle, barycentric points.
_DUNAVANT_A, _DUNAVANT_B = 0.059715871789770, 0.470142064105115
_DUNAVANT_C, _DUNAVANT_D = 0.797426985353087, 0.101286507323456
DUNAVANT_POINTS = np.array([
    [1 / 3, 1 / 3, 1 / 3],
    [_DUNAVANT_A, _DUNAVANT_B, _DUNAVANT_B],
    [_DUNAVANT_B, _DUNAVANT_A, _DUNAVANT_B],
    [_DUNAVANT_B, _DUNAVANT_B, _DUNAVANT_A],
    [_DUNAVANT_C, _DUNAVANT_D, _DUNAVANT_D],
    [_DUNAVANT_D, _DUNAVANT_C, _DUNAVANT_D],
    [_DUNAVANT_D, _DUNAVANT_D, _DUNAVANT_C],
])
DUNAVANT_WEIGHTS = np.array(
    [0.225] + [0.132394152788506] * 3 + [0.125939180544827] * 3)


def triangle_rule(subdivisions: int) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric points ``(Q, 3)`` and weights ``(Q,)`` summing to one.

    The reference triangle is split into ``4 ** subdivisions`` congruent
    triangles by midpoints, and the degree-5 rule is applied to each.
    """
    triangles = [np.eye(3)]
    for _ in range(subdivisions):
        refined = []
        for vertices in triangles:
            a, b, c = vertices
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            refined += [np.array(t) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]
        triangles = refined
    points = np.concatenate([DUNAVANT_POINTS @ vertices for vertices in triangles])
    weights = np.tile(DUNAVANT_WEIGHTS, len(triangles)) / len(triangles)
    return points, weights


def cross_2d(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The z-component of the cross product of 2-vectors (broadcast)."""
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


@dataclass
class CornerMesh:
    """Corners and convex cells of one mesh, with derived adjacency.

    Attributes:
        positions: ``(K, 2)`` corner positions.
        log_colors: ``(K,)`` corner log-colors.
        kinds: ``(K,)`` corner kinds (``INTERIOR`` ... ``FIXED``).
        cells: Corner indices of each cell, counterclockwise.

    ``rebuild`` derives the padded cell array (rows padded by repeating the
    last corner, which leaves mean value coordinates unchanged), the cell
    across each edge, the corner triples whose signed areas must stay
    positive, and the fan edges used by the quadrature. Call it after any
    change of ``cells``.
    """

    positions: np.ndarray
    log_colors: np.ndarray
    kinds: np.ndarray
    cells: list[np.ndarray]

    def __post_init__(self) -> None:
        self.rebuild()

    def rebuild(self) -> None:
        """Recompute every structure derived from ``cells``."""
        self.degrees = np.array([len(cell) for cell in self.cells])
        width = int(self.degrees.max())
        self.padded = np.empty((len(self.cells), width), np.int64)
        self.edge_owner: dict[tuple[int, int], tuple[int, int]] = {}
        self.corner_cells: list[list[int]] = [[] for _ in range(len(self.positions))]
        triples, fan_cells, fan_a, fan_b = [], [], [], []
        for index, cell in enumerate(self.cells):
            degree = len(cell)
            self.padded[index, :degree] = cell
            self.padded[index, degree:] = cell[-1]
            for k in range(degree):
                a, b = int(cell[k]), int(cell[(k + 1) % degree])
                self.edge_owner[(a, b)] = (index, k)
                self.corner_cells[a].append(index)
                triples.append((int(cell[k - 1]), a, b))
                fan_cells.append(index)
                fan_a.append(a)
                fan_b.append(b)
        # Neighbors are indexed by padded edge: a cell's closing edge (its last
        # corner back to its first) is the padded row's last edge.
        self.neighbors = np.full(self.padded.shape, -1, np.int64)
        for (a, b), (index, k) in self.edge_owner.items():
            twin = self.edge_owner.get((b, a))
            if twin is not None:
                padded_edge = k if k < self.degrees[index] - 1 else width - 1
                self.neighbors[index, padded_edge] = twin[0]
        self.triples = np.array(triples, np.int64)
        self.fan_cells = np.array(fan_cells, np.int64)
        self.fan_a = np.array(fan_a, np.int64)
        self.fan_b = np.array(fan_b, np.int64)
        self.free_mask = FREE_COORDINATES[self.kinds]

    def copy(self) -> "CornerMesh":
        """An independent copy (positions, colors, kinds and cells)."""
        return CornerMesh(self.positions.copy(), self.log_colors.copy(),
                          self.kinds.copy(), [cell.copy() for cell in self.cells])

    @property
    def cell_count(self) -> int:
        return len(self.cells)

    @property
    def corner_count(self) -> int:
        return len(self.positions)

    def centers(self) -> np.ndarray:
        """Mean of each cell's corners, ``(C, 2)``."""
        return np.stack([self.positions[cell].mean(axis=0) for cell in self.cells])

    def areas(self) -> np.ndarray:
        """Signed area of each cell (positive for counterclockwise cells)."""
        return np.array([0.5 * cross_2d(self.positions[cell],
                                      self.positions[np.roll(cell, -1)]).sum()
                         for cell in self.cells])

    def triple_areas(self, positions: np.ndarray | None = None) -> np.ndarray:
        """Twice the signed area of every consecutive corner triple."""
        positions = self.positions if positions is None else positions
        a, b, c = (positions[self.triples[:, i]] for i in range(3))
        return cross_2d(b - a, c - b)

    def is_valid(self) -> bool:
        """Whether every cell is convex and counterclockwise."""
        return bool((self.triple_areas() >= -COLLINEAR_AREA).all()
                    and (self.areas() > 0.0).all())

    def interior_edges(self) -> list[tuple[int, int]]:
        """Each edge shared by two cells, once, as ``(a, b)`` with ``a < b``."""
        return sorted((a, b) for (a, b) in self.edge_owner
                      if a < b and (b, a) in self.edge_owner)


# Initial Voronoi fit ---------------------------------------------------------

def _snap_to_boundary(points: np.ndarray) -> np.ndarray:
    snapped = points.copy()
    snapped[np.abs(snapped) < BOUNDARY_SNAP] = 0.0
    snapped[np.abs(snapped - 1.0) < BOUNDARY_SNAP] = 1.0
    return snapped


def corner_kinds(points: np.ndarray) -> np.ndarray:
    """Kind of each corner from its (snapped) position."""
    x, y = points[:, 0], points[:, 1]
    on_x = (x == 0.0) | (x == 1.0)
    on_y = (y == 0.0) | (y == 1.0)
    kinds = np.full(len(points), INTERIOR, np.int64)
    kinds[on_x & ~on_y] = np.where(x[on_x & ~on_y] == 0.0, LEFT, RIGHT)
    kinds[on_y & ~on_x] = np.where(y[on_y & ~on_x] == 0.0, BOTTOM, TOP)
    kinds[on_x & on_y] = FIXED
    return kinds


def voronoi_cells(sites: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Voronoi diagram of ``sites`` clipped to the unit square.

    Each site is reflected across the four sides; the bisector between a site
    and its reflection is the side itself, so the cells of the original sites
    are their cells clipped to the square. Returns the corner positions and,
    for each site, its cell's corner indices counterclockwise. Cost is that of
    one Voronoi diagram of ``5 N`` points, ``O(N log N)``.
    """
    x, y = sites[:, 0], sites[:, 1]
    mirrored = np.concatenate([sites, np.c_[-x, y], np.c_[2.0 - x, y],
                               np.c_[x, -y], np.c_[x, 2.0 - y]])
    diagram = Voronoi(mirrored)
    regions = [np.asarray(diagram.regions[diagram.point_region[i]], np.int64)
               for i in range(len(sites))]
    if any((region < 0).any() for region in regions):
        raise RuntimeError("an original site has an unbounded Voronoi cell")
    used = np.unique(np.concatenate(regions))
    snapped = _snap_to_boundary(diagram.vertices[used])
    # Coincident Voronoi vertices (cocircular sites) become one corner.
    unique_points, inverse = np.unique(np.round(snapped, 12), axis=0, return_inverse=True)
    remap = np.full(len(diagram.vertices), -1, np.int64)
    remap[used] = inverse.ravel()
    positions = np.zeros((len(unique_points), 2))
    positions[inverse.ravel()] = snapped
    cells = []
    for site, region in zip(sites, regions):
        corners = np.unique(remap[region])
        angles = np.arctan2(*(positions[corners] - site).T[::-1])
        cells.append(corners[np.argsort(angles)])
    return positions, cells


def initial_voronoi_fit(photons: np.ndarray, exposure: float) -> CornerMesh:
    """The colored mesh of the initial photons, computed all at once.

    Each cell gets the Voronoi flux estimate ``1 / (exposure * area)``; each
    corner's color is the mean flux of the cells that share it.
    """
    positions, cells = voronoi_cells(photons)
    kinds = corner_kinds(positions)
    mesh = CornerMesh(positions, np.zeros(len(positions)), kinds, cells)
    cell_flux = 1.0 / (exposure * mesh.areas())
    corner_flux = np.array([cell_flux[incident].mean() for incident in mesh.corner_cells])
    mesh.log_colors = np.log(corner_flux)
    return mesh


# Field ------------------------------------------------------------------------

def mean_value_weights(positions: torch.Tensor, padded: torch.Tensor,
                       cells: torch.Tensor, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean value coordinates of points in their cells.

    Returns ``(weights, corners)`` of shape ``(P, D)``: each point's
    normalized coordinate for every (padded) corner of its cell and the
    corner indices. Differentiable in ``positions``.
    """
    corners = padded[cells]
    offsets = positions[corners] - points[:, None, :]
    radii = torch.linalg.vector_norm(offsets, dim=-1).clamp_min(1e-15)
    next_offsets = torch.roll(offsets, -1, dims=1)
    next_radii = torch.roll(radii, -1, dims=1)
    cross = offsets[..., 0] * next_offsets[..., 1] - offsets[..., 1] * next_offsets[..., 0]
    dot = (offsets * next_offsets).sum(-1)
    # tan(alpha / 2) of the angle each edge subtends at the point.
    tan_half = cross / (radii * next_radii + dot).clamp_min(1e-300)
    raw = (torch.roll(tan_half, 1, dims=1) + tan_half) / radii
    return raw / raw.sum(dim=1, keepdim=True), corners


def field_values(positions: torch.Tensor, log_colors: torch.Tensor, padded: torch.Tensor,
                 cells: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """The field (flux) at points located in ``cells``, shape ``(P,)``."""
    weights, corners = mean_value_weights(positions, padded, cells, points)
    return (weights * torch.exp(log_colors)[corners]).sum(dim=1)


@dataclass(frozen=True)
class QuadratureRule:
    """Barycentric points and weights of the fan-triangle quadrature."""

    points: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def build(cls, subdivisions: int, dtype: torch.dtype = torch.float64) -> "QuadratureRule":
        points, weights = triangle_rule(subdivisions)
        return cls(torch.tensor(points, dtype=dtype), torch.tensor(weights, dtype=dtype))


def quadrature_nodes(mesh: CornerMesh, positions: torch.Tensor,
                     rule: QuadratureRule) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nodes ``(Q, 2)``, weights ``(Q,)`` and cells ``(Q,)`` integrating over the square.

    Each cell is fanned into triangles from the mean of its corners; the rule
    is mapped onto each triangle, so nodes and weights move with the corners
    and the quadrature is differentiable in ``positions``.
    """
    fan_cells = torch.as_tensor(mesh.fan_cells)
    degrees = torch.as_tensor(mesh.degrees, dtype=positions.dtype)
    sums = torch.zeros((mesh.cell_count, 2), dtype=positions.dtype).index_add(
        0, fan_cells, positions[torch.as_tensor(mesh.fan_a)])
    centers = (sums / degrees[:, None])[fan_cells]
    a = positions[torch.as_tensor(mesh.fan_a)]
    b = positions[torch.as_tensor(mesh.fan_b)]
    area = 0.5 * ((a - centers)[:, 0] * (b - centers)[:, 1]
                  - (a - centers)[:, 1] * (b - centers)[:, 0])
    bary = rule.points
    nodes = (bary[None, :, 0, None] * centers[:, None, :]
             + bary[None, :, 1, None] * a[:, None, :]
             + bary[None, :, 2, None] * b[:, None, :])
    weights = area[:, None] * rule.weights[None, :]
    node_cells = fan_cells[:, None].expand(-1, len(rule.weights))
    return nodes.reshape(-1, 2), weights.reshape(-1), node_cells.reshape(-1)


def field_integral(mesh: CornerMesh, positions: torch.Tensor, log_colors: torch.Tensor,
                   rule: QuadratureRule) -> torch.Tensor:
    """The quadrature integral of the field over the unit square."""
    nodes, weights, node_cells = quadrature_nodes(mesh, positions, rule)
    padded = torch.as_tensor(mesh.padded)
    return (weights * field_values(positions, log_colors, padded, node_cells, nodes)).sum()


# Location ---------------------------------------------------------------------

def _edge_cross(mesh: CornerMesh, cells: np.ndarray, points: np.ndarray) -> np.ndarray:
    vertices = mesh.positions[mesh.padded[cells]]
    edges = np.roll(vertices, -1, axis=1) - vertices
    return cross_2d(edges, points[:, None, :] - vertices)


def contains(mesh: CornerMesh, cells: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Whether each point lies in its given (convex) cell."""
    return (_edge_cross(mesh, cells, points) >= -INSIDE_TOLERANCE).all(axis=1)


def walk(mesh: CornerMesh, points: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Cells containing ``points``, walking from ``seeds`` across violated edges.

    The walk is exact whatever the seeds; points it cannot finish in
    ``MAX_WALK_STEPS`` are located by testing every cell.
    """
    cells = np.asarray(seeds, np.int64).copy()
    active = np.arange(len(points))
    for _ in range(MAX_WALK_STEPS):
        if not len(active):
            return cells
        cross = _edge_cross(mesh, cells[active], points[active])
        outside = (cross < -INSIDE_TOLERANCE).any(axis=1)
        active = active[outside]
        if not len(active):
            return cells
        edges = np.argmin(cross[outside], axis=1)
        steps = mesh.neighbors[cells[active], edges]
        movable = steps >= 0
        cells[active[movable]] = steps[movable]
        if not movable.all():
            stuck = active[~movable]
            cells[stuck] = _locate_exhaustively(mesh, points[stuck])
            active = active[movable]
    if len(active):
        cells[active] = _locate_exhaustively(mesh, points[active])
    return cells


def _locate_exhaustively(mesh: CornerMesh, points: np.ndarray) -> np.ndarray:
    found = np.full(len(points), -1, np.int64)
    best = np.full(len(points), -np.inf)
    for cell in range(mesh.cell_count):
        margin = _edge_cross(mesh, np.full(len(points), cell), points).min(axis=1)
        better = margin > best
        found[better], best[better] = cell, margin[better]
    return found


def locate(mesh: CornerMesh, points: np.ndarray) -> np.ndarray:
    """Cells containing ``points``: FAISS nearest cell center, then the walk."""
    if not len(points):
        return np.zeros(0, np.int64)
    return walk(mesh, points, exact_nearest(mesh.centers(), points))


def locate_in_initial_mesh(mesh: CornerMesh, sites_index: NearestPointIndex,
                           points: np.ndarray) -> np.ndarray:
    """Cells of points in an unmoved initial mesh: the nearest site's cell.

    Cell ``i`` of the initial fit belongs to site ``i``. An approximate index
    may return a wrong site; the walk corrects it.
    """
    return walk(mesh, points, sites_index.nearest(points))


# Convexity limits ---------------------------------------------------------------

def first_nonpositive(a0: np.ndarray, a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
    """Smallest ``t >= 0`` with ``a0 + a1 t + a2 t^2 <= 0``, or ``inf``.

    A triple that starts collinear (``a0`` within ``COLLINEAR_AREA`` of zero)
    may only open, so a closing direction returns zero.
    """
    t = np.full(a0.shape, np.inf)
    collinear = a0 <= COLLINEAR_AREA
    closing = collinear & ((a1 < 0.0) | ((a1 == 0.0) & (a2 < 0.0)))
    t[closing] = 0.0
    reopening = collinear & ~closing & (a2 < 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t[reopening] = -a1[reopening] / a2[reopening]
        open_ = ~collinear
        linear = open_ & (np.abs(a2) <= 1e-300)
        t[linear & (a1 < 0.0)] = -a0[linear & (a1 < 0.0)] / a1[linear & (a1 < 0.0)]
        quadratic = open_ & ~linear
        disc = a1 ** 2 - 4.0 * a2 * a0
        real = quadratic & (disc >= 0.0)
        root = np.sqrt(np.where(real, disc, 0.0))
        q = -0.5 * (a1 + np.where(a1 >= 0.0, root, -root))
        r1 = np.where(real, q / a2, np.inf)
        r2 = np.where(real & (q != 0.0), a0 / q, np.inf)
        r1 = np.where(r1 > 0.0, r1, np.inf)
        r2 = np.where(r2 > 0.0, r2, np.inf)
        t[real] = np.minimum(r1, r2)[real]
    return t


def _triple_polynomials(mesh: CornerMesh, step: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b, c = mesh.triples.T
    p = mesh.positions
    e1, e2 = p[b] - p[a], p[c] - p[b]
    f1, f2 = step[b] - step[a], step[c] - step[b]
    return cross_2d(e1, e2), cross_2d(e1, f2) + cross_2d(f1, e2), cross_2d(f1, f2)


def largest_joint_step(mesh: CornerMesh, direction: np.ndarray) -> float:
    """Largest multiple of a joint displacement that keeps every cell convex."""
    allowed = first_nonpositive(*_triple_polynomials(mesh, direction * mesh.free_mask))
    return float(allowed.min()) if len(allowed) else float("inf")


def limit_displacement(mesh: CornerMesh, displacement: np.ndarray,
                       fraction: float) -> np.ndarray:
    """Limit corner displacements so that every cell stays convex.

    Coordinates a corner may not move are zeroed. Each corner in a triple
    that the displacement would close within the step is scaled to
    ``fraction`` of the largest step that triple allows; repeated until no
    triple closes, which keeps the others moving at full length.
    """
    step = displacement * mesh.free_mask
    a, b, c = mesh.triples.T
    for _ in range(64):
        allowed = first_nonpositive(*_triple_polynomials(mesh, step))
        closing = allowed <= 1.0
        if not closing.any():
            return step
        limit = np.where(closing, fraction * allowed, 1.0)
        scale = np.ones(mesh.corner_count)
        for column in (a, b, c):
            np.minimum.at(scale, column, limit)
        step = step * scale[:, None]
    frozen = np.zeros(mesh.corner_count, bool)
    frozen[mesh.triples[closing].ravel()] = True
    step[frozen] = 0.0
    return step


# Topology moves -------------------------------------------------------------------

def _cells_valid(mesh: CornerMesh, cells: list[int]) -> bool:
    for index in cells:
        cell = mesh.cells[index]
        p = mesh.positions[cell]
        turns = cross_2d(p - np.roll(p, 1, axis=0), np.roll(p, -1, axis=0) - p)
        if (turns < -COLLINEAR_AREA).any() or 0.5 * cross_2d(p, np.roll(p, -1, axis=0)).sum() <= 0.0:
            return False
    return True


def exchanged(mesh: CornerMesh, a: int, b: int, turn: int = 1) -> CornerMesh | None:
    """The mesh after a neighbor exchange (T1) of edge ``(a, b)``, or ``None``.

    The edge is turned by a quarter turn about its midpoint, counterclockwise
    for ``turn = 1`` and clockwise for ``turn = -1``: the two cells it
    separated stop being neighbors, and the two cells at its ends become
    neighbors. An exchange followed by the opposite turn of the new edge
    restores the mesh, so a proposal that picks the turn uniformly is
    symmetric. Both corners must be interior corners shared by three cells;
    the four affected cells must stay convex.
    """
    if turn not in (1, -1):
        raise ValueError("turn must be 1 or -1")
    if (a, b) not in mesh.edge_owner or (b, a) not in mesh.edge_owner:
        return None
    if mesh.kinds[a] != INTERIOR or mesh.kinds[b] != INTERIOR:
        return None
    if len(mesh.corner_cells[a]) != 3 or len(mesh.corner_cells[b]) != 3:
        return None
    left, right = mesh.edge_owner[(a, b)][0], mesh.edge_owner[(b, a)][0]
    behind_a = next(c for c in mesh.corner_cells[a] if c not in (left, right))
    behind_b = next(c for c in mesh.corner_cells[b] if c not in (left, right))
    if behind_a == behind_b or mesh.degrees[left] <= 3 or mesh.degrees[right] <= 3:
        return None
    result = mesh.copy()
    cells = result.cells
    # A counterclockwise turn moves b into the left cell and a into the right
    # cell; the edge then runs from a to b with the cell behind a on its left.
    # A clockwise turn mirrors every role.
    kept_left, kept_right = (b, a) if turn == 1 else (a, b)
    cells[left] = cells[left][cells[left] != (a if turn == 1 else b)]
    cells[right] = cells[right][cells[right] != (b if turn == 1 else a)]
    position_a = int(np.flatnonzero(cells[behind_a] == a)[0])
    cells[behind_a] = np.insert(cells[behind_a], position_a + (1 if turn == 1 else 0), b)
    position_b = int(np.flatnonzero(cells[behind_b] == b)[0])
    cells[behind_b] = np.insert(cells[behind_b], position_b + (1 if turn == 1 else 0), a)
    pa, pb = mesh.positions[a], mesh.positions[b]
    middle, length = 0.5 * (pa + pb), np.linalg.norm(pb - pa)
    direction = (pb - pa) / length
    normal = turn * np.array([-direction[1], direction[0]])
    result.positions[a] = middle - 0.5 * length * normal
    result.positions[b] = middle + 0.5 * length * normal
    result.rebuild()
    if not _cells_valid(result, [left, right, behind_a, behind_b]):
        return None
    return result


def _edge_line_kind(mesh: CornerMesh, a: int, b: int) -> int:
    pa, pb = mesh.positions[a], mesh.positions[b]
    for kind, axis, value in ((LEFT, 0, 0.0), (RIGHT, 0, 1.0), (BOTTOM, 1, 0.0), (TOP, 1, 1.0)):
        if pa[axis] == value and pb[axis] == value:
            return kind
    raise ValueError(f"edge ({a}, {b}) has no neighbor but is not on the image boundary")


def divided(mesh: CornerMesh, cell: int, point: np.ndarray,
            normal: np.ndarray) -> tuple[CornerMesh, list[int]] | None:
    """The mesh after cutting ``cell`` along a line, or ``None``.

    The line passes through ``point`` with unit ``normal``. Its two crossings
    of the cell's edges become new corners whose colors interpolate the edge
    colors linearly, so the field on those edges is unchanged; a neighbor
    across a cut edge gains the corner on that edge. Returns the mesh and the
    two new corner indices.
    """
    corners = mesh.cells[cell]
    side = (mesh.positions[corners] - point) @ normal
    if (np.abs(side) < 1e-12).any():
        return None
    negative = side < 0.0
    changes = np.flatnonzero(negative != np.roll(negative, -1))
    if len(changes) != 2:
        return None
    result = mesh.copy()
    colors = np.exp(mesh.log_colors)
    new_corners, cut_edges = [], []
    for k in changes:
        i, j = int(corners[k]), int(corners[(k + 1) % len(corners)])
        t = side[k] / (side[k] - side[(k + 1) % len(corners)])
        position = mesh.positions[i] + t * (mesh.positions[j] - mesh.positions[i])
        color = (1.0 - t) * colors[i] + t * colors[j]
        kind = INTERIOR if (j, i) in mesh.edge_owner else _edge_line_kind(mesh, i, j)
        if kind in (LEFT, RIGHT):
            position[0] = 0.0 if kind == LEFT else 1.0
        elif kind in (BOTTOM, TOP):
            position[1] = 0.0 if kind == BOTTOM else 1.0
        result.positions = np.vstack([result.positions, position])
        result.log_colors = np.append(result.log_colors, np.log(color))
        result.kinds = np.append(result.kinds, kind)
        new_corners.append(result.corner_count - 1)
        cut_edges.append((i, j))
    for corner, (i, j) in zip(new_corners, cut_edges):
        twin = mesh.edge_owner.get((j, i))
        if twin is not None:
            neighbor, k = twin
            result.cells[neighbor] = np.insert(result.cells[neighbor], k + 1, corner)
    first, second = int(changes[0]), int(changes[1])
    degree = len(corners)
    piece_a = [new_corners[0]] + [int(corners[(first + 1 + s) % degree])
                                  for s in range((second - first) % degree)] + [new_corners[1]]
    piece_b = [new_corners[1]] + [int(corners[(second + 1 + s) % degree])
                                  for s in range((first - second) % degree)] + [new_corners[0]]
    result.cells[cell] = np.array(piece_a, np.int64)
    result.cells.append(np.array(piece_b, np.int64))
    result.rebuild()
    touched = [cell, result.cell_count - 1] + [
        mesh.edge_owner[(j, i)][0] for (i, j) in cut_edges if (j, i) in mesh.edge_owner]
    if not _cells_valid(result, touched):
        return None
    return result, new_corners


def merged(mesh: CornerMesh, a: int, b: int) -> CornerMesh | None:
    """The mesh after removing interior edge ``(a, b)``, or ``None``.

    The two cells sharing the edge become one. At a corner shared by three
    cells the union's angle is reflex (the three angles sum to ``2 pi``), so
    each end of the edge that is left on only one other cell is removed and
    its two neighbors are joined by a straight edge: the third cell loses
    that corner (which keeps it convex) and the union gains the triangle it
    gave up. This is the inverse of a division. Image corners are never
    removed. Removed corners stay in the arrays, in no cell. The union must
    be convex.
    """
    if (a, b) not in mesh.edge_owner or (b, a) not in mesh.edge_owner:
        return None
    first, k_first = mesh.edge_owner[(a, b)]
    second, k_second = mesh.edge_owner[(b, a)]
    cell_first = np.roll(mesh.cells[first], -k_first)    # a, b, ...
    cell_second = np.roll(mesh.cells[second], -k_second)  # b, a, ...
    union = np.concatenate([[cell_first[1]], cell_first[2:], [cell_first[0]], cell_second[2:]])
    if len(np.unique(union)) != len(union):
        return None
    result = mesh.copy()
    result.cells[first] = union.astype(np.int64)
    touched = [first]
    for corner in (a, b):
        others = [c for c in mesh.corner_cells[corner] if c not in (first, second)]
        removable = (mesh.kinds[corner] != FIXED
                     and (len(others) == 1 or (len(others) == 0 and mesh.kinds[corner] != INTERIOR)))
        if not removable:
            continue
        for index in [first, *others]:
            result.cells[index] = result.cells[index][result.cells[index] != corner]
            touched.append(index)
    if any(len(result.cells[index]) < 3 for index in touched):
        return None
    del result.cells[second]
    result.rebuild()
    renumber = [index if index < second else index - 1 for index in set(touched)]
    if not _cells_valid(result, renumber):
        return None
    return result


def compacted(mesh: CornerMesh) -> tuple[CornerMesh, np.ndarray]:
    """The mesh without corners that belong to no cell, and the old-to-new map.

    Merges leave removed corners in the arrays; compaction renumbers the
    remaining corners. The map holds ``-1`` for removed corners.
    """
    used = np.zeros(mesh.corner_count, bool)
    for cell in mesh.cells:
        used[cell] = True
    renumber = np.full(mesh.corner_count, -1, np.int64)
    renumber[used] = np.arange(int(used.sum()))
    result = CornerMesh(mesh.positions[used].copy(), mesh.log_colors[used].copy(),
                        mesh.kinds[used].copy(), [renumber[cell] for cell in mesh.cells])
    return result, renumber


# Rasterization ------------------------------------------------------------------

def sample_grid(resolution: int, supersample: int) -> np.ndarray:
    """Centers of a ``(resolution * supersample)``-square grid on the unit square."""
    side = resolution * supersample
    coordinates = (np.arange(side) + 0.5) / side
    x, y = np.meshgrid(coordinates, coordinates)
    return np.stack([x.ravel(), y.ravel()], axis=1)


def rasterize(mesh: CornerMesh, resolution: int, supersample: int,
              chunk: int = 262144) -> np.ndarray:
    """Pixel averages of the field, ``(resolution, resolution)``, by supersampling."""
    points = sample_grid(resolution, supersample)
    cells = locate(mesh, points)
    positions = torch.as_tensor(mesh.positions)
    log_colors = torch.as_tensor(mesh.log_colors)
    padded = torch.as_tensor(mesh.padded)
    values = np.empty(len(points))
    with torch.no_grad():
        for start in range(0, len(points), chunk):
            stop = start + chunk
            values[start:stop] = field_values(
                positions, log_colors, padded, torch.as_tensor(cells[start:stop]),
                torch.as_tensor(points[start:stop])).numpy()
    return values.reshape(resolution, supersample, resolution, supersample).mean(axis=(1, 3))
