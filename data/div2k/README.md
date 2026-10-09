# DIV2K images

Training images for the meta-learned initialization of the deep image
prior only; no result is scored on them, and they are disjoint from the
Kodak evaluation images.

- **Source**: the DIV2K dataset of the NTIRE 2017 challenge on single-image
  super-resolution (E. Agustsson and R. Timofte, "NTIRE 2017 Challenge on
  Single Image Super-Resolution: Dataset and Study", CVPR Workshops 2017),
  https://data.vision.ee.ethz.ch/cvl/DIV2K/: 800 training and 100
  validation RGB PNGs, about 2040 pixels on the long side.
- **Download**: `python scripts/install/download_div2k.py [--split train]`
  writes them to the ignored `data/resources/div2k/` and records the
  archive's SHA-256 in `manifest-<split>.json`.
- **Terms**: the dataset is provided for academic research purposes.
- **Processing**: as the Kodak images (sRGB decoded to linear luminance), on
  random square crops box-averaged to the flux resolution.
