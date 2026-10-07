# Kodak Photo CD images

The true flux images of the sparse-photon flux experiments are the 24 images
of the Kodak Photo CD Photo Sampler (the images of the Kodak Lossless True
Color Image Suite, `kodim01` to `kodim24`, in Photo CD order).

- **Source**: the Purdue mirror maintained by Brad Lucier,
  https://www.math.purdue.edu/~lucier/PHOTO_CD/D65_TIFF_IMAGES/, files
  `IMG0001.tif` to `IMG0024.tif`: 3072 x 2048 RGB, converted from the Photo
  CD files by `pcdtoppm` with a D65 white point.
- **Download**: `python scripts/install/download_kodak.py` writes them to
  the ignored `data/resources/kodak/` and checks them against
  [SHA256SUMS](SHA256SUMS).
- **Rights**: the sampler's rights statement (RIGHTS/RIGHTS.USE on the
  mirror) lets authorized holders use, manipulate, store, transmit,
  reproduce and display the images for any purpose associated with
  electronic imaging; a reproduction carries a picture credit unless the
  image was altered other than by cropping, enlarging, dodging and burning,
  or changing the overall color balance. The experiments convert the images
  to luminance, so no picture credits are attached to results.
- **Processing**: `src/apps/photon_flux/data.py` decodes sRGB to linear RGB,
  takes Rec. 709 luminance, crops the central 2048 x 2048 square, and
  box-averages it to 512 x 512 in linear space.
