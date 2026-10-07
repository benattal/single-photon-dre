"""Every nearest-neighbor query of the application, answered by FAISS.

Two kinds of query exist. Where a neighbor enters an estimate (a photon-map
radius, Voronoi cell membership, kernel truncation), the index is exact
(``IndexFlatL2``) and distances are recomputed in float64 from the
coordinates, because FAISS computes float32 squared distances by expansion,
which loses precision for close points. Where an exact step corrects the
answer (the seed of a point-location walk), an approximate HNSW index may be
used; its build and queries cost ``O(log N)`` per point.
"""

from __future__ import annotations

import faiss
import numpy as np


HNSW_LINKS = 32


def set_threads(count: int) -> None:
    """Bound FAISS's OpenMP threads (one per worker process)."""
    faiss.omp_set_num_threads(count)


def _float32(points: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(points, dtype=np.float32)


def exact_knn(points: np.ndarray, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` nearest ``points`` of every query, exactly.

    Returns ``(indices, distances)`` of shape ``(len(queries), k)``, sorted by
    the float64 distance recomputed from the coordinates.
    """
    if k <= 0 or k > len(points):
        raise ValueError(f"k = {k} needs 1 <= k <= {len(points)}")
    index = faiss.IndexFlatL2(points.shape[1])
    index.add(_float32(points))
    _, indices = index.search(_float32(queries), k)
    differences = points[indices] - queries[:, None, :]
    distances = np.sqrt(np.einsum("qkd,qkd->qk", differences, differences))
    order = np.argsort(distances, axis=1, kind="stable")
    return (np.take_along_axis(indices, order, axis=1),
            np.take_along_axis(distances, order, axis=1))


def exact_nearest(points: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Index of the nearest point of every query (exact)."""
    indices, _ = exact_knn(points, queries, 1)
    return indices[:, 0]


class NearestPointIndex:
    """A reusable nearest-point index over fixed points.

    With ``approximate`` the index is HNSW and answers may be wrong; callers
    use them only as seeds that an exact step corrects.
    """

    def __init__(self, points: np.ndarray, approximate: bool) -> None:
        self.points = np.asarray(points, np.float64)
        dimension = self.points.shape[1]
        self.index = (faiss.IndexHNSWFlat(dimension, HNSW_LINKS) if approximate
                      else faiss.IndexFlatL2(dimension))
        self.index.add(_float32(self.points))

    def nearest(self, queries: np.ndarray) -> np.ndarray:
        """Index of the (possibly approximate) nearest point of every query."""
        _, indices = self.index.search(_float32(queries), 1)
        return indices[:, 0]
