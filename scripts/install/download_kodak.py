"""Download the 24 Kodak Photo CD images into ``data/resources/kodak/``.

Usage:

    python scripts/install/download_kodak.py [--destination data/resources/kodak]

Source: the Purdue mirror of the Kodak Photo CD Photo Sampler, 3072 x 2048
RGB TIFFs converted with a D65 white point (``data/kodak/README.md`` records
the rights statement). Each file's SHA-256 is checked against
``data/kodak/SHA256SUMS`` when that file lists it, and every download is
recorded in ``manifest.json`` beside the images. Existing files whose
checksum matches are not downloaded again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])
ROOT = Path(__file__.rsplit("/scripts/", 1)[0]).resolve()

from src.apps.photon_flux.data import KODAK_IMAGES, KODAK_MIRROR, kodak_filename  # noqa: E402

CHECKSUMS = ROOT / "data" / "kodak" / "SHA256SUMS"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_checksums() -> dict[str, str]:
    if not CHECKSUMS.is_file():
        return {}
    entries = {}
    for line in CHECKSUMS.read_text().splitlines():
        if line.strip():
            checksum, name = line.split()
            entries[name] = checksum
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--destination", default=str(ROOT / "data" / "resources" / "kodak"))
    args = parser.parse_args()
    destination = Path(args.destination)
    destination.mkdir(parents=True, exist_ok=True)
    expected = expected_checksums()
    manifest = []
    for image in KODAK_IMAGES:
        name = kodak_filename(image)
        url = f"{KODAK_MIRROR}/{name}"
        path = destination / name
        if not (path.is_file() and (name not in expected or sha256(path) == expected[name])):
            print(f"downloading {url}", flush=True)
            urllib.request.urlretrieve(url, path)
        checksum = sha256(path)
        if name in expected and checksum != expected[name]:
            print(f"checksum mismatch for {name}: {checksum}", file=sys.stderr)
            return 1
        manifest.append({"image": image, "file": name, "url": url,
                         "bytes": path.stat().st_size, "sha256": checksum})
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(manifest)} images in {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
