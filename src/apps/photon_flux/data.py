"""True flux images: the Kodak Photo CD images and the analytic gate images.

The flux of an image is its linear luminance, constant on each pixel of a
``resolution x resolution`` grid over the unit square, read as photons per
unit area per unit time. Pixel ``(row, column)`` covers
``x in [column, column + 1] / resolution`` and
``y in [row, row + 1] / resolution``; arrays are indexed ``[row, column]``.

Kodak images come from the Purdue mirror of the Kodak Photo CD Photo Sampler
(3072 x 2048 RGB, converted with a D65 white point; see ``data/kodak/README.md``
for the source, rights statement and checksums). Each is sRGB-decoded to
linear RGB, reduced to luminance, center-cropped to 2048 x 2048, and
box-averaged to the target resolution in linear space.
"""

from __future__ import annotations

from math import sqrt
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import erf


KODAK_IMAGES = tuple(f"kodim{index:02d}" for index in range(1, 25))
ANALYTIC_IMAGES = ("test-constant", "test-ramp", "test-bump")
KODAK_MIRROR = "https://www.math.purdue.edu/~lucier/PHOTO_CD/D65_TIFF_IMAGES"
KODAK_CROP = 2048

# Rec. 709 luminance weights of linear sRGB primaries.
LUMINANCE_WEIGHTS = np.array([0.2126, 0.7152, 0.0722])

# Analytic gate images: the ramp lies in the span of any linear-precision
# interpolant, the bump does not.
RAMP_OFFSET, RAMP_SLOPE = 0.2, 0.8
BUMP_FLOOR, BUMP_CENTER, BUMP_SIGMA = 0.1, (0.45, 0.55), 0.15


def kodak_filename(image: str) -> str:
    """The mirror's file name of a ``kodimNN`` image (Photo CD order)."""
    if image not in KODAK_IMAGES:
        raise ValueError(f"{image!r} is not one of the 24 Kodak images")
    return f"IMG{int(image[5:]):04d}.tif"


def srgb_to_linear(encoded: np.ndarray) -> np.ndarray:
    """Decode sRGB values in [0, 1] to linear values in [0, 1]."""
    encoded = np.asarray(encoded, np.float64)
    return np.where(encoded <= 0.04045, encoded / 12.92,
                    ((encoded + 0.055) / 1.055) ** 2.4)


def box_downsample(image: np.ndarray, factor: int) -> np.ndarray:
    """Average non-overlapping ``factor x factor`` blocks of a square array."""
    side = image.shape[0]
    if image.shape != (side, side) or side % factor:
        raise ValueError(f"cannot box-downsample shape {image.shape} by {factor}")
    blocks = side // factor
    return image.reshape(blocks, factor, blocks, factor).mean(axis=(1, 3))


def load_kodak_flux(image: str, resolution: int, data_root: str | Path) -> np.ndarray:
    """Linear luminance of one Kodak image at ``resolution``, float64."""
    path = Path(data_root) / kodak_filename(image)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing; run python scripts/install/download_kodak.py")
    with Image.open(path) as handle:
        encoded = np.asarray(handle.convert("RGB"), np.float64) / 255.0
    height, width, _ = encoded.shape
    top, left = (height - KODAK_CROP) // 2, (width - KODAK_CROP) // 2
    crop = encoded[top:top + KODAK_CROP, left:left + KODAK_CROP]
    luminance = srgb_to_linear(crop) @ LUMINANCE_WEIGHTS
    if KODAK_CROP % resolution:
        raise ValueError(f"resolution {resolution} must divide {KODAK_CROP}")
    return box_downsample(luminance, KODAK_CROP // resolution)


def load_training_luminance(path: str | Path, reduction: int) -> np.ndarray:
    """Linear luminance of a training photograph, box-averaged by ``reduction``, float32.

    Training photographs (DIV2K, ``data/div2k/README.md``) train the deep
    prior's meta-learned initialization only. The image is decoded as the
    Kodak images are (sRGB to linear, Rec. 709 luminance) and trimmed to a
    multiple of ``reduction`` on each side before averaging.
    """
    with Image.open(path) as handle:
        encoded = np.asarray(handle.convert("RGB"), np.float32) / 255.0
    height, width = (encoded.shape[0] // reduction) * reduction, (encoded.shape[1] // reduction) * reduction
    luminance = (srgb_to_linear(encoded[:height, :width]) @ LUMINANCE_WEIGHTS).astype(np.float32)
    return luminance.reshape(height // reduction, reduction, width // reduction, reduction).mean(axis=(1, 3))


def random_flux_crop(luminance: np.ndarray, crop: int, resolution: int, rng: np.random.Generator) -> np.ndarray:
    """A random ``crop x crop`` square of ``luminance``, flipped and turned at random, box-averaged to ``resolution``.

    Float64, a flux image on the unit square as ``load_kodak_flux`` returns.
    Random draws: the crop's corner, a flip and a quarter-turn count from ``rng``.
    """
    if crop % resolution or min(luminance.shape) < crop:
        raise ValueError(f"crop {crop} must be a multiple of {resolution} and fit in {luminance.shape}")
    top = int(rng.integers(luminance.shape[0] - crop + 1))
    left = int(rng.integers(luminance.shape[1] - crop + 1))
    square = luminance[top:top + crop, left:left + crop].astype(np.float64)
    if rng.random() < 0.5:
        square = square[:, ::-1]
    square = np.rot90(square, int(rng.integers(4)))
    return box_downsample(np.ascontiguousarray(square), crop // resolution)


def _gaussian_cell_mass(lower: np.ndarray, upper: np.ndarray, center: float,
                        sigma: float) -> np.ndarray:
    scale = 1.0 / (sigma * sqrt(2.0))
    lo = erf((lower - center) * scale)
    hi = erf((upper - center) * scale)
    return 0.5 * (hi - lo)


def analytic_flux(image: str, resolution: int) -> np.ndarray:
    """Exact pixel averages of an analytic gate image, float64."""
    edges = np.arange(resolution + 1) / resolution
    centers = 0.5 * (edges[:-1] + edges[1:])
    if image == "test-constant":
        return np.ones((resolution, resolution))
    if image == "test-ramp":
        # A linear function's pixel average is its value at the pixel center.
        return np.broadcast_to(RAMP_OFFSET + RAMP_SLOPE * centers[None, :],
                               (resolution, resolution)).copy()
    if image == "test-bump":
        width = 1.0 / resolution
        mass_x = _gaussian_cell_mass(edges[:-1], edges[1:], BUMP_CENTER[0], BUMP_SIGMA)
        mass_y = _gaussian_cell_mass(edges[:-1], edges[1:], BUMP_CENTER[1], BUMP_SIGMA)
        peak_normalizer = 2.0 * np.pi * BUMP_SIGMA ** 2
        return BUMP_FLOOR + np.outer(mass_y, mass_x) * peak_normalizer / width ** 2
    raise ValueError(f"{image!r} is not one of {ANALYTIC_IMAGES}")


def analytic_flux_at(image: str, points: np.ndarray) -> np.ndarray:
    """Pointwise value of an analytic gate image at ``(n, 2)`` points."""
    x, y = points[:, 0], points[:, 1]
    if image == "test-constant":
        return np.ones(len(points))
    if image == "test-ramp":
        return RAMP_OFFSET + RAMP_SLOPE * x
    if image == "test-bump":
        squared = (x - BUMP_CENTER[0]) ** 2 + (y - BUMP_CENTER[1]) ** 2
        return BUMP_FLOOR + np.exp(-0.5 * squared / BUMP_SIGMA ** 2)
    raise ValueError(f"{image!r} is not one of {ANALYTIC_IMAGES}")


def load_true_flux(image: str, resolution: int, data_root: str | Path) -> np.ndarray:
    """The true flux image, pixel averages on the unit square, float64."""
    if image in ANALYTIC_IMAGES:
        return analytic_flux(image, resolution)
    return load_kodak_flux(image, resolution, data_root)
