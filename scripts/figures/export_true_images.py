"""Export the true flux images as PNG files and a contact sheet.

Usage:

    python scripts/figures/export_true_images.py [--destination data/resources/kodak/png]

For every Kodak image the experiments use, writes the processed 512 x 512
linear luminance (``src/apps/photon_flux/data.py``) twice:

- ``<image>_display.png``: 8-bit, sRGB-encoded, for viewing;
- ``<image>_linear16.png``: 16-bit, linear luminance times 65535, the exact
  values the simulator reads (to 1/65535).

and ``contact_sheet.png`` with all 24 display images labelled, tuning images
marked.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from src.apps.photon_flux.data import KODAK_IMAGES, load_true_flux  # noqa: E402
from src.apps.photon_flux.presets import TUNING_IMAGES  # noqa: E402


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    root = Path(__file__.rsplit("/scripts/", 1)[0])
    parser.add_argument("--destination", default=str(root / "data" / "resources" / "kodak" / "png"))
    parser.add_argument("--data-root", default=str(root / "data" / "resources" / "kodak"))
    args = parser.parse_args()
    destination = Path(args.destination)
    destination.mkdir(parents=True, exist_ok=True)
    thumbnails = []
    for image in KODAK_IMAGES:
        flux = load_true_flux(image, 512, args.data_root)
        display = np.round(linear_to_srgb(flux) * 255.0).astype(np.uint8)
        Image.fromarray(display, mode="L").save(destination / f"{image}_display.png")
        linear = np.round(np.clip(flux, 0.0, 1.0) * 65535.0).astype(np.uint16)
        Image.fromarray(linear).save(destination / f"{image}_linear16.png")
        thumbnails.append((image, Image.fromarray(display, mode="L").resize((192, 192), Image.BOX)))
    sheet = Image.new("L", (6 * 200, 4 * 216), color=255)
    draw = ImageDraw.Draw(sheet)
    for index, (image, thumbnail) in enumerate(thumbnails):
        column, row = index % 6, index // 6
        x, y = column * 200 + 4, row * 216 + 4
        sheet.paste(thumbnail, (x, y))
        label = image + ("  (tuning)" if image in TUNING_IMAGES else "")
        draw.text((x, y + 194), label, fill=0)
    sheet.save(destination / "contact_sheet.png")
    print(f"wrote {2 * len(thumbnails) + 1} files to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
