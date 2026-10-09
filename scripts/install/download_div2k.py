"""Download the DIV2K training images into ``data/resources/div2k/``.

Usage:

    python scripts/install/download_div2k.py [--destination data/resources/div2k] [--split train]

Source: the DIV2K dataset (Agustsson and Timofte, NTIRE 2017), high-resolution
PNGs from the ETH mirror (``data/div2k/README.md`` records the terms). The
800 training images (``--split train``) or 100 validation images
(``--split valid``) are disjoint from the Kodak evaluation images; they train
the meta-learned initialization of the deep image prior only. The archive is
extracted beside itself and recorded in ``manifest.json`` with its size and
SHA-256. An existing extracted split is not downloaded again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__.rsplit("/scripts/", 1)[0]).resolve()
MIRROR = "https://data.vision.ee.ethz.ch/cvl/DIV2K"
COUNTS = {"train": 800, "valid": 100}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--destination", default=str(ROOT / "data" / "resources" / "div2k"))
    parser.add_argument("--split", choices=sorted(COUNTS), default="train")
    args = parser.parse_args()
    destination = Path(args.destination)
    destination.mkdir(parents=True, exist_ok=True)
    folder = destination / f"DIV2K_{args.split}_HR"
    if folder.is_dir() and len(list(folder.glob("*.png"))) == COUNTS[args.split]:
        print(f"{COUNTS[args.split]} images already in {folder}")
        return 0
    archive = destination / f"DIV2K_{args.split}_HR.zip"
    url = f"{MIRROR}/{archive.name}"
    print(f"downloading {url}", flush=True)
    urllib.request.urlretrieve(url, archive)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(destination)
    images = sorted(folder.glob("*.png"))
    if len(images) != COUNTS[args.split]:
        print(f"expected {COUNTS[args.split]} images in {folder}, found {len(images)}", file=sys.stderr)
        return 1
    manifest = {"url": url, "archive_bytes": archive.stat().st_size, "archive_sha256": sha256(archive),
                "images": [image.name for image in images]}
    (destination / f"manifest-{args.split}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(images)} images in {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
