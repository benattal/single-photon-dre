"""Scoring reconstructions against the true image, and the registered views.

Every reconstruction is a ``(resolution, resolution)`` array of pixel-average
flux in the true image's units. The headline metric is the relative squared
error ``sum (F - L)^2 / sum L^2`` at full resolution; the same quantity at
every level of a 2x2 box pyramid shows the scale below which detail is
unresolved. Replicate streams of one image accumulate into mean, bias and
standard-deviation maps whose integrated squares split the expected error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.apps.photon_flux.data import box_downsample


def relative_squared_error(estimate: np.ndarray, truth: np.ndarray) -> float:
    """``sum (estimate - truth)^2 / sum truth^2`` over all pixels."""
    difference = np.asarray(estimate, np.float64) - truth
    return float((difference * difference).sum() / (truth * truth).sum())


def error_pyramid(estimate: np.ndarray, truth: np.ndarray, smallest_side: int) -> dict[int, float]:
    """Relative squared error at each 2x2 box-pyramid level, keyed by side."""
    errors = {}
    side, current_estimate, current_truth = truth.shape[0], np.asarray(estimate, np.float64), truth
    while side >= smallest_side:
        errors[side] = relative_squared_error(current_estimate, current_truth)
        if side % 2:
            break
        current_estimate = box_downsample(current_estimate, 2)
        current_truth = box_downsample(current_truth, 2)
        side //= 2
    return errors


@dataclass
class ReplicateMaps:
    """Running sums of replicate reconstructions of one true image."""

    truth: np.ndarray
    count: int = 0
    total: np.ndarray | None = None
    total_squares: np.ndarray | None = None

    def add(self, estimate: np.ndarray) -> None:
        estimate = np.asarray(estimate, np.float64)
        if self.total is None:
            self.total = np.zeros_like(estimate)
            self.total_squares = np.zeros_like(estimate)
        self.total += estimate
        self.total_squares += estimate * estimate
        self.count += 1

    @property
    def mean(self) -> np.ndarray:
        return self.total / self.count

    @property
    def standard_deviation(self) -> np.ndarray:
        variance = self.total_squares / self.count - self.mean ** 2
        return np.sqrt(np.clip(variance * self.count / max(self.count - 1, 1), 0.0, None))

    def decomposition(self) -> dict[str, float]:
        """Integrated squared bias and variance, relative to ``sum truth^2``."""
        energy = float((self.truth ** 2).sum())
        bias = self.mean - self.truth
        return {"relative_squared_bias": float((bias ** 2).sum() / energy),
                "relative_variance": float((self.standard_deviation ** 2).sum() / energy)}


def summarize(values: list[float]) -> dict[str, float]:
    """Mean and standard error of replicate values."""
    array = np.asarray(values, np.float64)
    error = float(array.std(ddof=1) / np.sqrt(len(array))) if len(array) > 1 else float("nan")
    return {"mean": float(array.mean()), "standard_error": error, "count": int(len(array))}


@dataclass
class ViewPanels:
    """The registered views of one experiment: truth, reconstruction, mean, difference."""

    truth: np.ndarray
    reconstruction: np.ndarray
    mean: np.ndarray
    title: str
    mesh_segments: list[np.ndarray] = field(default_factory=list)

    def save(self, path: Path) -> None:
        """Write the panel figure; one display scale from the truth for all flux panels."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection

        scale = float(np.percentile(self.truth, 99.5))
        difference = self.reconstruction - self.truth
        bound = float(np.abs(difference).max())
        figure, axes = plt.subplots(1, 4, figsize=(16, 4.4), constrained_layout=True)
        panels = [("true image", self.truth), ("one reconstruction", self.reconstruction),
                  ("replicate mean", self.mean)]
        extent = (0.0, 1.0, 1.0, 0.0)
        for axis, (label, image) in zip(axes, panels):
            axis.imshow(image, cmap="gray", vmin=0.0, vmax=scale, extent=extent)
            axis.set_title(label)
        if self.mesh_segments:
            axes[1].add_collection(LineCollection(self.mesh_segments, colors="tab:orange", linewidths=0.5))
        shown = axes[3].imshow(difference, cmap="RdBu_r", vmin=-bound, vmax=bound, extent=extent)
        axes[3].set_title(f"reconstruction - truth, range +/-{bound:.3g}")
        figure.colorbar(shown, ax=axes[3], fraction=0.046)
        for axis in axes:
            axis.set_xticks([])
            axis.set_yticks([])
        figure.suptitle(f"{self.title}   (flux panels share the scale 0 to {scale:.3g})")
        figure.savefig(path, dpi=110)
        plt.close(figure)
