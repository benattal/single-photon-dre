# Sparse-photon flux reconstruction: tracker

[Plan](../plans/sparse-photon-flux.md) ·
[Concept](../concepts/sparse-photon-flux.md)

Current state: no runs (user directions, 2026-10-09: "No more runs please,
just wrap up"; "Okay no more runs, please just add the observations to each
row thanks!"). Resume point: the averaging lever (plan todo 14), then todos
12 to 16 (entry 2026-10-09 01:00).

## 2026-10-09 01:00 — Observations column and Voronoi row on the results page

User directions (2026-10-09): "For all the comparisons, could also include
another column that has the sparse observations (right next to GT)?"; "I
would also like you to include the best voronoi results as well"; "Okay no
more runs, please just add the observations to each row thanks!".

- Convergence figures (`docs/pages/photon-flux/comparison/<image>-crops.png`,
  `-strip.png`): one row per photon count; columns true image, photons
  received (each pixel's count over the exposure), KDE, hash grid, deep
  prior. The method panels are cut from the existing strips (same stream,
  layout reproduced to locate them); nothing was refitted. The strip
  script still renders the old method-per-row layout.
- Voronoi row at 500 photons: resample-smoothed Voronoi and DTFE sweeps on
  kodim01 and kodim24 (CPU, 8 streams; `oracle/voronoi-tuning.json`):
  resample-smoothed 0.203 and 0.277, DTFE 0.207 and 0.317. Best Voronoi
  result per image (constant chosen against the truth): kodim05 0.477,
  kodim23 0.182, kodim01 0.203, kodim24 0.277, against the cross-validated
  KDE's 0.460, 0.162, 0.198, 0.286. kodim24 is the one exception to the
  KDE leading; the Voronoi baselines were stopped before their 500,000-photon
  runs finished. Board v25.

## 2026-10-09 00:40 — Results page restructured around KDE, deep prior and hash grid

User direction (2026-10-09): "Please re-structure the web page to
highlight the visual and numerical comparisons between (a) the best KDE
method, (b) the best deep image prior method, (c) the best grid ngp method
-- showing convergence from 500-500k photons. Remove other fill content. At
the top, state the main takeaway (which is, I believe that cross-validated
KDE performs the best, though I could be wrong)"; "Commit and push to
git@github.com:benattal/single-photon-dre.git"; "No more runs please, just
wrap up".

- `scripts/pages/build_photon_flux_board.py` rewritten: takeaway at the
  top, checked against the tables; the 8-stream errors at 500 photons on
  four images (the KDE with a cross-validated bandwidth against the best
  measured deep prior and hash-grid configuration per image); the
  one-stream convergence table and figures from 500 to 500,000 photons;
  short method descriptions. Everything else removed.
- Convergence on the page: the hash-grid strip (`convergence-v3`) and the
  deep-prior strip (`convergence-prior`) ran on the same stream 0 and report
  identical KDE errors, so the page merges them into one table and one
  error plot (`docs/pages/photon-flux/comparison/curves.png`, plotted from
  the stored numbers) and shows each strip's reconstructions. The KDE is
  lowest at every count on both images (kodim05: 0.451, 0.275, 0.135, 0.051
  against grid 0.482, 0.316, 0.152, 0.067 and deep prior 0.486, 0.410,
  0.216, 0.114; kodim23: 0.150, 0.074, 0.036, 0.018 against 0.212, 0.091,
  0.042, 0.019 and 0.254, 0.098, 0.055, 0.025). Board v24.
- `scripts/figures/convergence_strip_photon_flux.py` fits several field
  arms on one stream (`--field ARM:BATCH=LABEL`), saves the frames and can
  re-render from them (`--render-only`); a combined three-method strip was
  started with it and stopped before writing.
- At 500 photons the best measured learned settings have 1.02 to 1.35
  times the KDE's error on all four images. At 100 photons the meta-learned
  deep prior beats the KDE on kodim05 (0.565 against 0.579) and kodim01
  (0.255 against 0.270).
- The tiny-cuda-nn unit tests now skip at module level without a GPU
  (the import raises OSError there, which `importorskip` does not catch).
- Redraw meta-training readings before the pause (tuning images, 2
  streams, 100 / 300 / 500 photons): iteration 300 kodim01 0.290 / 0.225 /
  0.201, kodim24 0.519 / 0.378 / 0.315.

## 2026-10-08 22:25 — Deep prior: noise, not capacity, limits convergence; meta-learning levers

- Capacity probe (`scripts/probes/probe_prior_capacity.py`, preset
  `prior-dre-a1-r512`, exact target: the full output against the true
  image): 3000 steps with a cosine decay reach kodim05 0.0070, kodim23
  0.0011; the convergence strip's schedule (31,250 steps, the online rate
  decay) reaches kodim05 0.0047, kodim23 0.0005. The strips from 500,000
  photons reached 0.114 and 0.025: the gradient noise of the photon steps,
  not capacity or schedule, sets the error at large counts. The grid's
  capacity (0.0005 against 0.067 at 5e5) points the same way. Lever
  (plan todo 14): averaging over a growing window, then the step-size
  exponent.
- Inner rate from the meta-learned initialization, 8 streams, at 100 /
  300 / 500 photons: rate 1e-4 kodim05 0.573 / 0.524 / 0.510, kodim23
  0.319 / 0.238 / 0.208, kodim24 0.500 / 0.381 / 0.346; rate 1e-3 worse
  everywhere (kodim24 0.432 at 500). Neither recovers kodim24's 0.305 from
  the random initialization.
- Meta-learned hidden layers with the output layer zeroed (flat start), 8
  streams: kodim23 0.389 / 0.286 / 0.238, kodim05 0.614 / 0.556 / 0.531,
  kodim01 0.285 / 0.237 / 0.214, kodim24 0.611 / 0.407 / 0.339: worse than
  both initializations, as zero-initializing the random network's output
  was.
- Added `PriorMetaConfig.redraw_input` (a fresh input for every inner
  fit, so the initialization cannot store structure tied to one input;
  unit test) and started that run.

## 2026-10-08 21:40 — Meta-learned deep prior initialization

- Reptile, 1000 iterations on 785 DIV2K photographs (1024-pixel crops
  averaged to 256, random flips and quarter turns), inner fit 500 photons
  with `prior-dre-a1`, meta rate 0.1 decaying linearly to 0; 4.4 hours.
  Validation (tuning images, 2 streams) at 100 / 300 / 500 photons:
  kodim01 0.314 / 0.247 / 0.211 at iteration 0, 0.270 / 0.221 / 0.206 at
  1000; kodim24 0.484 / 0.360 / 0.320 at 0, 0.459 / 0.382 / 0.367 at 1000
  (worse at 300 and 500 from iteration 300 on).
- 8 streams, meta-learned against random initialization (DRE a = 1 / NCE
  nu = 16 / MLE at 500 photons): kodim05 at 100 photons 0.567 (random
  0.593), at 500 0.510 / 0.508 / 0.509 (0.502 / 0.504 / 0.500); kodim23 at
  100 0.292 (0.347), at 500 0.214 / 0.215 / 0.218 (0.218 / 0.218 / 0.223);
  kodim01 at 100 0.257 (0.331), at 500 0.208 / 0.209 / 0.206 (0.224 /
  0.218 / 0.215); kodim24 at 100 0.463 (0.531), at 500 0.357 / 0.368 /
  0.360 (0.305 / 0.314 / 0.301). Cross-validated KDE at 100 / 500: kodim05
  0.578 / 0.460, kodim23 0.275 / 0.162, kodim01 0.270 / 0.198, kodim24
  0.441 / 0.286.
- The fits from the meta-learned initialization share a dark spot at the
  left edge and similar large shapes on every kodim23 stream. The
  initialization's own output is flatter than the random network's
  (relative std 0.14 against 0.22) but carries that fixed pattern: the input
  is a fixed array, so Reptile can store position-specific structure that
  the crop flips and turns do not average out.
- Measurements that ruled out other causes of the kodim24 loss: weight
  norms grew 6 percent on average (13 percent at most), too little to slow
  the fit materially; DIV2K crops are not smoother than Kodak (median 16
  percent of variance above 1/8 cycle per pixel against 5 to 23 percent
  for the four Kodak images; kodim24 12 percent).
- Running: the inner rate (1e-4, 1e-3) from the meta-learned
  initialization; the same initialization with its output layer zeroed
  (flat start, learned hidden layers kept). Board v22.

## 2026-10-08 16:45 — Deep prior converges, more slowly than the KDE

- Convergence strips (`docs/pages/photon-flux/convergence-prior/`; one
  stream, preset `prior-dre-a1-r512`: 512 pixels, 5 levels, DRE a = 1, 16
  photons per step), error at 500, 5e3, 5e4, 5e5 photons: kodim05 0.486,
  0.410, 0.216, 0.114; kodim23 0.254, 0.098, 0.055, 0.025. Cross-validated
  KDE on the same streams: kodim05 0.451, 0.275, 0.135, 0.051; kodim23
  0.150, 0.074, 0.036, 0.018. The error falls by about 2 per decade and the
  reconstructions sharpen at every count; at 5e5 the prior is smooth and
  clean where the KDE is grainy, but it lacks fine detail (kodim05).
- Candidate causes of the slower rate, untested: the rate decays to 0.04
  of its start by 5e5 photons (31k batches), and a convolutional network
  fits fine detail slowly at small rates; 16-photon gradient noise without
  averaging; capacity at 64 channels. The capacity reference (a least
  squares fit to the true image with the same steps and schedule)
  separates the first two from the third.
- Initial output of the random network: a cloudy texture with relative
  standard deviation 0.24 (17 percent of its variance above a quarter of
  the Nyquist frequency), still visible at 500 photons on kodim23. The
  meta-learned initialization is expected to flatten it if it costs error.
- Board v21.

## 2026-10-08 16:05 — Deep image prior at 500 photons; fp32 convolutions

- Probes on kodim05 (2 to 4 streams): network rate 1e-2 carves the image
  into blobs, 1e-3 0.526, 3e-4 0.498, 1e-4 0.491 (barely moved from the
  initial texture); zero-initialized output layer 0.519 at 3e-4; levels 2,
  3, 4 and wider skips within noise (0.501 to 0.532). Reusing every
  received photon at every step (4 steps per photon) fits a spike at each
  photon: error 32 to 42. Constant image at the true mean: 0.578.
- Level against shape at 100 photons (kodim05, 4 streams, error after
  rescaling to the true mean): deep prior 0.582, grid 0.572, KDE 0.547,
  constant 0.578; the learned fields' shapes beat a constant only after
  100 photons.
- Measurement: runs are not bitwise reproducible (same stream and seed:
  0.548 to 0.564 at 300 photons, also with deterministic cuDNN): atomic
  adds in the backward passes of grid sampling, upsampling and reflection
  padding, amplified by one-photon steps. Decisions use 8 streams.
- cuDNN's TF32 mode (PyTorch's default on the A100) differs from float64 by
  1.4e-3 relative on the network output, float32 by 1.9e-6; the deep prior
  now turns TF32 off (unit test), and the fp32 direction is recorded in the
  agent files. The comparison was restarted in fp32.
- Comparison, rate 3e-4, 8 streams, error at 500 photons (DRE a = 1 / NCE
  nu = 16 / MLE): kodim05 0.502 / 0.504 / 0.500; kodim23 0.218 / 0.218 /
  0.223; kodim01 0.224 / 0.218 / 0.215; kodim24 0.305 / 0.314 / 0.301.
  Level with the grid and mixture; cross-validated KDE 0.460, 0.162,
  0.198, 0.286. Reconstructions keep a fine grain from the random
  network's initial output (`docs/pages/photon-flux/oracle/prior-*.png`).
- Mixture scale selection, kodim24: 0.295 against 0.294 fixed (KDE 0.286);
  figure `selection-ab-mixture.png`. Board v20.
- Added: `PriorMetaConfig`, `deep_prior.meta_train` (Reptile over online
  fits, stored initializations stamped with the architecture),
  `scripts/install/download_div2k.py` (800 DIV2K training photographs,
  disjoint from Kodak), `scripts/regression/meta_train_photon_flux_prior.py`
  (validation on the tuning images only), preset `prior-dre-a1-r512`, and
  the convergence strip's `--field-arm` for any field fitted from the first
  photon.

## 2026-10-08 14:50 — Deep image prior started; mixture selection on kodim23

User direction (2026-10-08): "I would also like you to try a deep image
prior, fitted online using DRE/NCE/MLE. That may give stronger priors for
fewer photons. Initializing with something pertained/meta learned could
also be good" (plan todo 11).

- `deep_prior.py`: an encoder-decoder with skips (4 levels, 64 channels,
  4-channel skips, normalization from the single image) from a fixed
  uniform input (16 x 256 x 256) to one output channel, read at points by
  bilinear interpolation, softplus with a learned log-scale; fitted by the
  same `FieldFitter` as the grid and mixture from the first photon with
  unbiased weighting. Arms `prior-dre-a1`, `prior-nce-nu16`, `prior-mle`
  (256-point quadrature). GPU unit tests pass (bump image, 2000 photons:
  better than a constant under DRE, NCE and MLE; output independent of
  query order).
- Mixture scale selection, kodim23, 8 streams, error at 500 photons: 0.189
  (chose 32 x 32 width 4 on 4 streams, width 2 on 4) against 0.218 for the
  fixed tuned mixture and 0.162 for the cross-validated KDE. kodim24 running.
- Baseline prequential selection on the tuning images finished
  (`outputs/selection-v2/baselines.json`): kde bandwidth scale 0.18,
  abramson 0.18, kde-adaptive neighbors 0.2, progressive radius 0.18, rdp
  penalty 0.25, voronoi-resampled and dtfe cell scale 0.12, knn 0.4.

## 2026-10-08 14:01 — Grid scale selection: no change; honest selection started

- Grid scale selection (finest 32, 64, 128, 256; prequential), 8 streams,
  error at 500 photons: kodim23 0.224 (chose level 128 on 7 streams, 256 on
  1), kodim05 0.490 (128 on 6, 256 on 2), kodim01 0.211, kodim24 0.328;
  fixed settings 0.219, 0.481, 0.212, 0.323; cross-validated KDE 0.162,
  0.460, 0.198, 0.286. The prequential choice agrees with the oracle
  controls (coarser grids were worse): for the grid the scale is not what
  separates it from the KDE.
- Mixture scale selection restarted with a 128-point scoring quadrature
  (the 256-point one took over an hour per image: a nearest-neighbor search
  of 65k points per batch).
- `selection.py` extended to the grid (rates x finest level), mixture
  (rates x initial width) and feature mesh (rates). Running: prequential
  selection of the baselines on the tuning images (4 streams each,
  `outputs/selection-v2/baselines.json`).

## 2026-10-08 13:00 — Per-stream scale selection (user choice)

User decision (2026-10-08), asked how to proceed with the 500-photon gap
to the cross-validated KDE: "Per-stream scale (Recommended)" — add
per-stream selection of the learned field's effective scale by prequential
likelihood on the stream's own photons, with an A/B against the fixed
tuned settings on 4 images.

- `SelectedFieldMethod` (config) and `run_selected_field` (experiment):
  candidates fitted on the same stream with their prequential scores; each
  checkpoint reports the highest cumulative score. Arms `grid-selected`
  (finest levels 32, 64, 128, 256; softplus; ramped EMA 0.99; 256-point
  quadrature for the score) and `mixture-selected` (32 x 32 width 4, 32 x 32
  width 2, 64 x 64 width 2; tuned rates). GPU unit test passes.
- Running: the grid A/B on kodim23, kodim05, kodim01, kodim24 (8 streams).

## 2026-10-08 05:59 — Ramped EMA; levers exhausted at 500 photons on smooth images

- EMA decay now ramps as min(d, (1 + t) / (10 + t)) (field fits). 8
  streams, error at 500 photons (kodim05 / kodim23): grid softplus 4 per
  step 0.484 / 0.219; with ramped EMA 0.99 0.497 / 0.226; grid softplus one
  per step with ramped EMA 0.99 0.481 / 0.219 (kodim23 streams 0.20 to
  0.25: the failing stream is fixed); mixture tuned with ramped EMA 0.472 /
  0.221; with 4 per step 0.487 / 0.230. Cross-validated KDE 0.461 / 0.162.
- Levers tried at 500 photons: objective (DRE a = 1, 2, NCE nu = 4, 16,
  MLE), rates, decay horizon and exponent, EMA (fixed and ramped), batch
  size, finest level, reference count, output activation, scale rate,
  mixture width and density, feature-mesh rates. The learned methods reach
  the KDE within 2 to 6 percent on kodim05, kodim01 and kodim24 and stay 35
  percent behind on kodim23. Not yet tried: choosing the effective scale
  per stream from its own photons (prequential likelihood); it is a new
  component and needs the user's consent.

## 2026-10-08 05:51 — kodim23 gap: controls

- Coarser representations on kodim23 (8 streams, 500 photons): grid finest
  128 / 64 / 32: 0.266 / 0.295 / 0.283 (stream 4 at 0.67 to 0.69, the
  others 0.18 to 0.29); mixture width 2: 0.219, width 4: 0.219, 32 x 32
  width 2: 0.206, 32 x 32 width 4: 0.205; cross-validated KDE 0.162 (every
  stream 0.14 to 0.18). The scale explanation holds partly for the
  mixture and not for the grid.
- Grid stream 4: error 0.215 at 450 photons, 0.490 at 500 with the field's
  mean flux at 1.55 of the truth; the mean flux swings 0.73 to 1.55 over
  150 to 500 photons while the photons' count over time stays 0.97 to
  1.07. Softplus output removes spikes (worst along a stream 0.7 against
  1.3) but not the swing.
- Level levers on kodim23 (grid, softplus, 8 streams): base 0.248; scale
  rate x0.1 0.243; 1024 references 0.260; 4 photons per step 0.219 (stream
  4 at 0.26); all three 0.227. The level spread over 300 to 500 photons
  stays 0.24 to 0.29 of the mean: the level is carried by the grid and
  decoder, not only the scale. Batch size helps most.
- Reading: at 500 photons the cross-validated KDE leads on all four images;
  the learned fields keep photon-scale noise that the KDE's
  cross-validated bandwidth removes. Levers not yet tried inside the
  method: choosing the effective scale per stream from the photons
  (prequential likelihood, the analog of cross-validation), EMA with a
  ramped decay, batch size per image.

## 2026-10-08 05:41 — Tuned methods on four images: the cross-validated KDE leads

- Confirmation, 8 streams, error at 500 photons (`docs/pages/photon-flux/
  oracle/tuned-confirmation.json`): kodim23: cross-validated KDE 0.162,
  mixture DRE 0.218, NCE 0.219, feature mesh 0.240, grid DRE 0.258 (se
  0.050), NCE 0.270, color mesh 0.271. kodim01: KDE 0.198, feature mesh
  0.209, grid NCE 0.210, DRE 0.212, mixture 0.219, color mesh 0.289.
  kodim24: KDE 0.286, mixture DRE 0.294, NCE 0.299, grid NCE 0.312,
  feature mesh 0.312, grid DRE 0.323, color mesh 0.342.
- Candidate cause of the kodim23 gap: the learned fields' finest scale,
  tuned on the textured kodim05, keeps photon-scale detail a smooth image
  lacks (the KDE picks its bandwidth per stream by cross-validation).
  Control running: coarser grids (finest 64, 32) and mixtures (width 4,
  32 x 32) on kodim23. If they close the gap, the fix inside the method is
  to choose that scale per stream by prequential likelihood.

## 2026-10-08 05:20 — Tuned learned methods; strip v3

- Strip v3 (tuned grid: DRE a = 1, finest level 256, 4 photons per step,
  unbiased), errors at 500, 5e3, 5e4, 5e5: kodim05 0.482, 0.316, 0.152,
  0.067; kodim23 0.212, 0.091, 0.042, 0.019 (cross-validated KDE: 0.451,
  0.275, 0.135, 0.051 and 0.150, 0.074, 0.036, 0.018).
  `docs/pages/photon-flux/convergence-v3/`.
- Color mesh tuning (8 streams, 500 photons): 4 photons per step 0.528
  (mean flux 0.78 of the truth), DRE a = 2 0.551, NCE nu = 16 0.560, DRE
  a = 1 0.561, MLE 0.576, color rate x0.5 0.572, x2 0.597, position rate
  x0.5 0.578, x2 0.581.
- Mixture tuning (softplus, unbiased): preset 0.507; initial width 2
  spacings 0.488; Gaussian rates x0.5 0.492; grid and decoder rates x0.5
  0.494; 32 x 32 Gaussians 0.496; 8 neighbors 0.499; 96 x 96 0.522; 32
  neighbors 0.517; 4 photons per step 0.523. Combined (width 2, every rate
  halved): DRE 0.470, NCE nu = 16 0.473 (worst checkpoint 0.64).
- Feature mesh tuning: DRE a = 1 0.495, NCE nu = 16 0.499, DRE a = 2 0.500,
  MLE 0.504, position rate x0.5 0.492 (best), x2 0.496, 4 photons per step
  0.496, feature and decoder rates x0.5 0.495, x2 0.515.
- New arms: `mixture-dre-a1-tuned`, `mixture-nce-nu16-tuned`,
  `feature-dre-a1-tuned` (chosen on kodim05, an evaluation image).
- Insets of the tuned methods on streams 0, 1, 3
  (`docs/pages/photon-flux/oracle/kodim05-insets.png`): grid 0.456 /
  0.464 / 0.493; mixture 0.443 / 0.478 / 0.498; feature mesh 0.476 /
  0.486 / 0.516; color mesh 0.514 / 0.539 / 0.544; cross-validated KDE
  0.444 / 0.461 / 0.451.
- Next: confirm on kodim23 and the tuning images kodim01 and kodim24.

## 2026-10-08 04:15 — Grid tuning under unbiased weighting; color mesh A/B

- Grid tuning stage A (kodim05, 8 streams, 500 photons, 60 configurations:
  objective x rates x finest level x EMA; `docs/pages/photon-flux/oracle/
  kodim05-grid-tuning-a.json`): best per objective at rates 1x, finest
  level 128, no EMA: DRE a = 1 0.470, NCE nu = 16 0.472, MLE (256-point
  quadrature) 0.476, DRE a = 2 0.496; NCE nu = 4 best at rates 2x, 0.473.
  Level 256 and EMA 0.99 are worse at 500 photons everywhere.
- Stage B (one stream to 5e4): every objective's best setting reaches
  0.159 to 0.167 at 5e4 (0.152 to 0.160 with EMA 0.999); EMA 0.999 costs
  0.11 to 0.16 at 500 photons (its window exceeds the step count).
- Stage C (batch size and finest level, DRE a = 1, to 5e4): 4 photons per
  step, level 256: 0.493 / 0.291 / 0.147; 10 per step, level 256: 0.504 /
  0.293 / 0.144; one per step, level 128: 0.507 / 0.390 / 0.159; the
  cross-validated KDE on that stream 0.451 / 0.275 / 0.135 (500 / 5e3 /
  5e4).
- Color mesh weighting A/B (kodim05, 8 streams, 500 photons): unbiased
  0.576 against earlier-flux 0.603; parity of the earlier-flux arm with
  the first animation run on stream 0: 0.571982 against 0.572. Both still
  end at 0.60 to 0.64 of the true mean flux (the Adam drift, todo 11).
- Gaussian mixture, unbiased weighting and softplus output, 8 streams: DRE
  a = 1 0.505 (streams 0.48 to 0.56, worst checkpoint 0.70), NCE nu = 16
  0.516.
- Running: strip v3 to 5e5 photons with 4 photons per step and finest
  level 256 (unbiased); queued: mixture tuning (one factor at a time).

## 2026-10-08 03:18 — 500k strips; capacity is not the gap; mixture stable; tuning under unbiased weights

User directions (2026-10-07 to 2026-10-08): "Why are convergence plots
still not published on the page yet"; "What is the biased approach you
were using previously? How was it biased?"; "How goes it?"; "Page
updated?"; "Are the latest renderings posted on the page? I see lots of
stale visuals"; "Also, somehow the recovery after 500k photons looks way
worse than before? Please tune the parameters for the DRE/NCE/MLE based
approaches".

- Strip v2 (one stream, unbiased grid DRE a = 1, finest level 128, one
  photon per step; corrected cross-validated KDE), errors at 500, 5e3,
  5e4, 5e5: kodim05 grid 0.430, 0.326, 0.152, 0.090, KDE 0.451, 0.275,
  0.135, 0.051; kodim23 grid 0.194, 0.089, 0.039, 0.019, KDE 0.150,
  0.074, 0.036, 0.018 (`docs/pages/photon-flux/convergence-v2/`). The
  earlier biased run (10 photons per step, finest level 256) reached 0.059
  at 5e5 on kodim05.
- Capacity of the grid fitted to kodim05 by least squares: finest level
  128 0.011, 256 0.0005, 512 below 1e-4; the 0.090 at 5e5 is not the
  representation's limit.
- Schedule sweep, kodim05 to 5e4 photons (500 / 5e3 / 5e4): preset 0.482 /
  0.356 / 0.157; decay horizon 500 0.468 / 0.373 / 0.156; 5000 0.462 /
  0.345 / 0.167; kappa 1 (horizon 500) 0.472 / 0.329 / 0.187; EMA 0.999
  0.154 at 5e4, with horizon 500 0.146 (best). The EMA average started
  from the unscaled constructed state (errors 5.5 to 6.0 at 500 photons);
  fixed: the average starts from the live parameters after the first step.
- Weighting A/B, kodim05, 8 streams, 500 photons (unbiased against
  earlier-flux): grid DRE a = 1 f128 0.470 against 0.472; grid NCE nu = 16
  f128 0.469 against 0.474; mixture DRE a = 1 (exp) 0.545 against 0.703;
  mixture NCE nu = 16 (exp) 0.839 against 0.889. Mixture with unbiased
  weighting and softplus output: DRE 0.505 (streams 0.48 to 0.56, worst
  checkpoint 0.70), NCE nu = 16 0.516.
- kodim23 oracle, 8 streams, 500 photons: oracle KDE 0.160, cross-validated
  KDE 0.162, progressive 0.162, Abramson 0.166, kde-adaptive 0.171, ppm
  0.181, rdp 0.186, voronoi-resampled 0.182, dtfe 0.211, knn 0.201;
  learned arms at old presets and weights: feature mesh 0.221, grid 0.321,
  mixture 0.880 (not retuned).
- The mesh fitters (color and feature mesh) moved to the typed `Weighting`
  (`OptimizerConfig.weighting`, default `exposure`); A/B arm
  `base-earlier-flux`. CPU unit tests pass; the A/B and the old-weighting
  parity check are queued.
- Board: visuals from before the unbiased weighting removed (version 9).
- Running: grid tuning stage A (objective x rates x finest level x EMA,
  8 streams at 500 photons).

## 2026-10-07 21:08 — Unbiased Bregman steps; strip rerun

User directions (2026-10-07): "The *gradients* that we get from NCE/DRE
should be *unbiased*. The bias in MLE should only come from the
quadrature estimate"; "Please take a look at the third party
bidirectional-radiance-caching theory. If we use a bregman generator, we
can build an unbiased estimator for the loss/loss gradient"; "Our
gradients need to be unbiased, even for small photon counts. So even if it
performs worse, that's the approach we want to use (though it *should*
perform better)"; "Make sure the TODO doc is updated, and the page updated
with the latest results. Then continue."; "Update the board now"; "Why
isn't the convergence plot in yet?".

- Mixture failures localized (control): streams 3 and 4 are the two whose
  first photon arrived early (flux estimate at one photon 22 and 130 times
  the truth); with the scale started at the true mean (diagnostic) they
  reach 0.513 and 0.503, with the unbiased (n - 1) / t_n estimate 0.510 and
  0.516, against 1.075 and 1.366 at the preset start.
- Weighting `exposure` (concept: unbiased weighting) is the default for the
  feature grid and mixture: unit photon weights, the reference (or
  integral) term times the batch's duration, NCE's reference scale the
  field's current scale; the first photon starts the clock, the second sets
  the scale 1 / t_2. Gate `tests/unit/test_photon_flux_unbiased.py`: over
  200,000 simulated streams the mean one-photon step equals the population
  gradient within 4 standard errors at photons 2, 3 and 5 for DRE a = 1, 2
  and NCE nu = 4; n / t_n weighting misses by more than 10. Recorded in
  both agent files (numerical contracts) and plan todo 6. A/B arms
  `*-earlier-flux` keep the old weighting.
- Workflow modules are imported at module load in `experiment.py`; the
  kodim05 oracle rerun had crashed again at its learned arms by importing a
  newer `field_fitting` into an older `config` (its baseline sweeps were
  saved).
- Convergence strip v2 with the unbiased grid (DRE a = 1, finest level 128,
  one photon per step) and the corrected cross-validated KDE, kodim05 to
  5e4 photons: grid 0.482, 0.357, 0.157; KDE 0.449, 0.277, 0.135 (at 500,
  5e3, 5e4). The 5e5 pass and the kodim23 pass are running; the weighting
  A/B on 8 streams is running.

## 2026-10-07 20:43 — Best grid setting; KDE wins at 500 photons; mixture instability localized

User directions (2026-10-07): "How goes it? Any new visual results that I
can look at?"; "Again, why are you using feature grid dre a=1 as a point of
comparison, when this is not the best approach with the feature grid?"; "I
want visualize results/insets for the best feature grid approach. Also KDE
lscv seems to be the best. Why isn't that used for inset/convergence
comparisons?"; "Please remove stale results from the page".

- Learned oracle, kodim05, 8 streams, error at 500 photons
  (`docs/pages/photon-flux/oracle/kodim05-learned.json`): grid DRE a = 1
  preset 0.498; rates x0.5 0.490; x2 0.559; x4 0.577; 256, 1024, 4096
  references 0.505, 0.508, 0.507; finest level 64, 128, 512: 0.478, 0.471,
  0.476; EMA 0.9 0.497, 0.99 0.505; decay horizon 10 0.496, 200 0.517.
- Grid objectives at finest levels 256 and 128, same streams
  (`kodim05-grid-objectives.json`): DRE a = 1 0.498 / 0.471 (se 0.004);
  DRE a = 2 0.531 / 0.500; NCE nu = 4 0.548 / 0.475; NCE nu = 16 0.503 /
  0.473. The finest level matters; the three best objectives tie. New arms
  `grid-dre-a1-f128`, `grid-nce-nu16-f128`, `grid-nce-nu4-f128` (chosen on
  kodim05, an evaluation image; to confirm on the tuning images).
- Fair comparison at 500 photons on kodim05 (8 streams): oracle KDE 0.459,
  cross-validated KDE 0.461, best grid 0.471. Insets on streams 0, 1, 3
  (`kodim05-insets.png`): KDE 0.443 to 0.463, grid 0.476 to 0.488; the grid
  keeps photon-sized speckle at this count.
- Softplus output (`output_activation`): over 8 streams grid 0.499 (exp)
  against 0.502 (softplus); it removes the mixture's runaway regions (worst
  error along a stream 22136 with exp, 0.78 with softplus) but not the
  mixture's failing streams: mixture DRE a = 1, 8 streams, 0.696 mean
  (exp and softplus alike; streams 3 and 4 at 1.10 to 1.42, the others 0.47
  to 0.62). Probe of stream 3: flux level 1.56 of the truth, Gaussians
  widened to 7 to 20 px, blob-and-hole texture; that stream's first 100
  photons over-estimated the flux by 28% (candidate trigger, not
  confirmed).
- The runaway mechanism (probe): the decoder output grows about 1.7x per
  photon in one region (peak 16 to 16000 times the mean between photons
  350 and 392) while 64 uniform references hit a region of that size about
  once every 40 steps; more references shrink it (1024: worst 11), softplus
  removes it.
- Cross-validated KDE: binned FFT pair sums over all photons above 2000
  photons (exact below; identical bandwidths at 500 and 1500); selected
  bandwidths 4.9, 1.84, 1.48 px at 5e3, 5e4, 1e5 photons on kodim05,
  matching the floor's optimal bandwidths.
- Board stale sections removed (preset galleries, free-feature mixture,
  first strip); queued: corrected cross-validated KDE curves and the best
  grid setting in the real-image convergence plots, then the convergence
  strip v2 (best grid, one photon per step, against the cross-validated
  KDE) on kodim05 and kodim23.

## 2026-10-07 20:19 — Convergence strips to 5e5 photons; oracle baselines; Gaussian mixture

User directions (2026-10-07): "Please be publishing visual results! And
also remember that DRE can be tuned as well. Also, suspicious that error is
so high at 10k photons"; "Dude you are not publishing visually
interpretable results or telling me where they are. Please be doing. This
You have not showed me the results proving that models converge as photons
-> infinity, just visual plots that look like they level out"; "Another
representation I would like you to try/add to the TODO list: -
unstructured points + associated features - point centers initialized at
grid centers, but are optimizable, and have optimizable covariance
matrices/gaussian weights, as well as magnitudes - at query time, use fast
KNN to get nearby points, get (unnormalized) sum, feed through nn with tcnn
Basically, a feature-mixture-of-gaussians, with centers initialized at grid
centers, covariances initialized reasonably"; "Also, please make sure tcnn
is compiled with FP32!!!! Please triple check this!!! This can greatly
impact quality"; "Please show the visual results for convergence"; "Please
confirm again that the build is fp32"; "Also, why are you evaluating the
dre a=1 approach? That was not the best feature grid approach with
NCE/MLE/DRE was it?"; "Make sure remaining TODOs are clear. Continue."; "I
am quite curious about the new representation (mixture of feature
gaussians) so please try that"; "Btw for the mixture of Gaussian approach,
I want the features for each Gaussian to be grounded in an underlying hash
grid (queried based on the point position from the hash grid). The MLP head
occurs after accumulation from the KNN though, not when getting the
feature"; "How are things going overall? Major findings?".

- Results board (Artifact): https://claude.ai/artifact/PNCub8YfehaEVUDS1xHuPF,
  built by `scripts/pages/build_photon_flux_board.py`.
- Error floor (`docs/pages/photon-flux/diagnostics/error_floor.png`):
  the best fixed-bandwidth KDE's expected error, min over the bandwidth of
  blur bias plus rho / (4 pi N sigma^2): kodim05 0.452 (500 photons),
  0.227 (1e4), 0.102 (1e5); kodim23 0.149, 0.058, 0.029; kodim15 0.166,
  0.058, 0.026. The measured errors at 1e4 on kodim05 sit on this floor.
- Convergence strips (`docs/pages/photon-flux/convergence/`), one stream
  to 5e5 photons, errors at 500, 5e3, 5e4, 5e5: kodim05: grid DRE a = 1
  (10 photons per step) 0.503, 0.294, 0.141, 0.059; cross-validated KDE
  0.452, 0.280, 0.190, 0.134; per-pixel PPM 0.526, 0.311, 0.224, 0.163.
  kodim23: grid 0.233, 0.081, 0.041, 0.017; cross-validated KDE 0.149,
  0.075, 0.043, 0.029; PPM 0.308, 0.095, 0.038, 0.023. The cross-validated
  KDE leaves the floor at large N because its bandwidth is chosen on a
  2000-photon subsample and rescaled by N^(-1/6), slower than the optimal
  bandwidth's decrease on textured images; to fix.
- Oracle baselines on kodim05, 8 streams, error at 100, 300, 500 photons
  at the best constant: kde 0.676, 0.501, 0.459 (h0 0.093); progressive
  0.674, 0.501, 0.459; kde-lscv (no oracle) 0.581, 0.504, 0.461; Abramson
  1/2 0.464, 1 0.474; kde-adaptive 0.477; rdp 0.478; voronoi-resampled
  0.477; ppm 0.488; dtfe 0.502; knn 0.505 (all at 500). Learned arms on
  the same streams next, then the learned oracle sweep.
- tiny-cuda-nn fp32 verified: build flags (TCNN_HALF_PRECISION=0 in every
  compile command), reported precision Fp32 for the MLP and HashGrid, and
  agreement with a float32 reference to 3e-7 (float16 would differ by
  9e-4); guarded by `test_tiny_cuda_nn_runs_in_full_precision` and the
  install script.
- Gaussian feature mixture (`mixture_field.py`; the grid and mixture
  share `field_fitting.FieldFitter`): free per-Gaussian features reached
  0.581 (DRE a = 1), 0.588 (NCE nu = 16), 0.632 (NCE nu = 4) on kodim05 at
  500 photons, untuned; replaced by hash-grid features at the centers (user
  direction), unit tests pass; its kodim05 run is queued.

## 2026-10-07 19:43 — Real-image convergence; cross-validated KDE beats the learned arms on one stream

User directions (2026-10-07): "Oh, no. please use a real image for
comparisons here, to evaluate convergence error. A plot as you have shown
it (on a synthetic bump image) is absolutely not sufficient."; "Also, in
additions to the animations, I want to be seeing the final output (after
500 photons) compared to the reference. No overlays on the predicted
images. The gif with overlays is nice but hard to use for visual
comparison sometimes"; "Again, make sure the plan is updated. Continue."

- Learned convergence on kodim05 (one stream to 2e4 photons; capacity
  references: grid 0.00054, feature mesh 0.097), errors at 100, 500, 2e3,
  2e4: grid DRE a = 1, kappa 1/2: 0.551, 0.494, 0.365, 0.195 (mean flux
  0.91); kappa 1: 0.551, 0.509, 0.451, 0.304; grid NCE nu = 4: 0.553,
  0.497, 0.376, 0.198; feature mesh DRE a = 1, kappa 1/2: 0.567, 0.483,
  0.439, 0.325; kappa 1: 0.567, 0.484, 0.430, 0.343; feature mesh NCE
  nu = 4: 0.567, 0.492, 0.439, 0.342. Every curve falls; none rises on
  this horizon. Baselines on the same streams running.
- New baselines: `kde-lscv`, `ppm`, `rdp`, Abramson sensitivity
  (`abramson-a0.75`, `abramson-a1`). On the kodim05 500-photon stream
  (100, 300, 500 photons): kde-lscv 0.559, 0.494, 0.442; ppm (initial
  radius 0.05) 1.129, 0.612, 0.517; rdp (penalty log N) 0.579, 0.578,
  0.566; Abramson 1/2, 3/4, 1 all 0.508 to 0.509 at the preset bandwidth.
  The cross-validated KDE beats every learned arm on this stream (best
  learned 0.463): the preset KDE bandwidth (h0 = 0.3, about 55 pixels at
  500 photons) is too wide. Oracle sweeps over 8 streams queued.
- Queued, one at a time: kodim05 baselines merged into the control;
  oracle study on kodim05 (`docs/pages/photon-flux/oracle/`, including
  overlay-free final comparisons); control on kodim23 and kodim15; oracle
  study on kodim23.

## 2026-10-07 19:34 — Plan todos condensed; fair-baseline study next

User directions (2026-10-07): "Where is the full gallery image? I cannot
open it?"; "I also think for DRE/NCE increasing number of reference
samples could be useful."; "Also please please please implement a
spatially adaptive KDE baseline (kernel size depends on density of points)
and it to the comparisons"; "What is the abramson method?"; "Sorry, you
have posted images/gifs that are labeled "abramson method". Is this not
already implemented?"; "Also, another baseline with a much much smaller
*initial* KDE (but which is still consistent) would be good to show. E.g.
closer to the size of a few pixels"; "Can you please show me where these
results are saved?"; "Where is the KDE small result?"; "Once this is
rendered, something I want you to look into: - I am honestly quite
puzzled as to why the feature approaches seem to do better than KDE - KDE
adaptive should likely have a far larger range of adaptive kernel sizes.
Some regions in the image have far higher density than others - Please
look into other KDE approaches that improve performance It's nice if
DRE/NCE does better. But I don't buy it/don't buy that the comparisons are
exhaustive at this point"; "Please make the TODO list more concise/remove
stale items. Update it with the above. Continue."

- Feature grid on kodim05 at 500 photons (seed 0, untuned): DRE a = 1
  0.463, DRE a = 2 0.487, NCE nu = 4 0.472, NCE nu = 16 0.464, 512-level
  grid 0.482. Quadrature MLE on the grid diverged (error 1.4e5): the hash
  grid puts flux between the fixed 128 x 128 midpoint nodes; the arm is
  removed (DRE a = 1 with uniform references is MLE with a Monte Carlo
  integral).
- Added: `kde-adaptive` (per-photon width the distance to the k-th
  nearest other photon, k = 0.3 N^(2/3)): kodim05 0.558 to 0.499 over 100
  to 500 photons; bump 0.086, 0.030, 0.0054, 0.0023 at 2e2 to 1e5.
  `kde-small` (h = 3 pixels at 100 photons, 2.3 at 500): kodim05 10.4 to
  3.7; bump 8.5, 2.5, 0.49, 0.090. Arms with 256 and 1024 reference
  samples per step (grid DRE a = 1 and NCE nu = 16; feature mesh and color
  mesh at 1024).
- Learned convergence control, bump image (capacity references: grid
  7e-9, feature mesh 4e-6), grid errors at 100, 500, 2e3, 2e4 photons:
  DRE a = 1, kappa 1/2: 0.390, 0.118, 0.073, 0.013; kappa 1: 0.438, 0.135,
  0.069, 0.025; NCE nu = 4: 0.393, 0.123, 0.075, 0.012 (falling toward
  zero). The fixed KDE (untuned) is lower on this image (about 0.006 at
  2e4 by interpolation of the gate). Feature mesh and kodim05 running.
- Plan: the todo list condensed (done 1 to 5, open 6 to 13); todo 6 is
  the fair and stronger baselines.
- Results: `docs/pages/photon-flux/animations-v2/` (feature mesh, color
  mesh, consistent baselines), `animations-grid/`, `animations-kde/`,
  `diagnostics/`, with copies in `animations/`.

## 2026-10-07 19:17 — Feature grid; convergence control queued

User directions (2026-10-07): "Can you please run some controls
showing/making sure that the feature approaches rouhgly converge after
enough training? They absolutely should"; "At the moment, error increases
after a certain amount of training"; "I think, also, a potentially
different approach to take is to have a 2D feature image at full/part
resolution. Please look at the 2D representations that are used in
bidirectional-radiance-caching (multires hash grids)."; "I would try this
right now please"; "Please update the plan"; "For these pixel
representation approaches, no burn in should be required. What I would
like to show is: - Reasonable performance for ~500 photons - A solution
that converges as number of photons -> infinity".

- Feature mesh on kodim05 at 500 photons (seed 0, untuned): DRE a = 1
  0.498, DRE a = 2 0.492, NCE nu = 4 0.506, NCE nu = 16 0.506, MLE
  reference 0.499; mean flux 0.94 to 1.06 of the truth. The error curves
  of single streams rise over parts of 100 to 500 photons (the user's
  observation); candidate causes listed in plan todo 14.
- Feature grid (plan todo 15) in `src/apps/photon_flux/grid_field.py`:
  tiny-cuda-nn HashGrid (8 levels of 2 features, 16 to 256 cells per side,
  2^20 table) and CutlassMLP (64 x 2, LeakyReLU), Adam (0.9, 0.999),
  epsilon 1e-15, rate 5e-3, following the reference repository's 2D
  caches; flux `exp(b + g(enc(x)))` with a learned log-scale; fitted from
  the first photon. Arms `grid-dre-a1` (base), `grid-dre-a2`,
  `grid-nce-nu4`, `grid-nce-nu16`, `grid-mle` (reference),
  `grid-dre-a1-full` (10 levels to 512). Unit tests pass on GPU 0; a
  one-photon step takes about 7 ms.
- New optimizer field `lr_decay_exponent` (kappa, default 1/2, unchanged
  behavior); the grid's training config carries its own.
- Queued, one at a time: the grid animations on kodim05
  (`docs/pages/photon-flux/animations-grid/`), then
  `scripts/verify/verify_learned_convergence.py` on the bump image and
  kodim05 to 2e4 photons (grid with one-photon steps, feature mesh with
  10-photon batches; kappa 1/2 and 1; capacity references by least
  squares to the true image).

## 2026-10-07 19:07 — Consistent baselines verified; first feature-mesh fits

User directions (2026-10-07): "How are things going. Point me towards some
results"; "Show me the results please. I do not see any early new results
in the animation folder."; "Sorry, what is the feature mesh MLE fit doing?
It's being supervised directly from the photon stream right?"; "For
photons 100-500"; "Also, you should be using NCE/DRE which *do* work with
unnormalized representations that have no known partition function"; "It
is not sent. There is nothing in the folder."; "Okay it's there now".

- Gate `baseline-consistency` (bump image, 256 x 256, three seeds; error
  at 2e2, 1e3, 1e4, 1e5 photons; slope over [1e3, 1e5]): fixed KDE
  0.094 to 0.0030 (-0.55); k-NN 0.116 to 0.0013 (-0.71); Abramson 0.053
  to 0.0015 (-0.54); progressive 0.077 to 0.0018 (-0.58); Voronoi with
  growing cells 0.288 to 0.0122 (-0.52); DTFE with growing cells 0.119 to
  0.0033 (-0.59); resample-smoothed with shrinking retention 0.189 to
  0.0023 (-0.70). References: one-photon-per-cell Voronoi 0.39, 0.41,
  0.40, 0.60 (+0.09); one-photon-per-cell DTFE 0.49, 0.52, 0.56, 0.53
  (0.00). The fixed-retention resample reference was stopped unfinished so
  the animations could start (no JSON written; the log
  `logs/gate-baseline-consistency.log` has the numbers). Abramson took 28
  minutes at 1e5 photons: its pilot is a dense N^2 sum.
- tiny-cuda-nn installed (`scripts/install/install_tcnn.sh`); feature-mesh
  unit tests pass on GPU 0.
- Feature mesh on kodim05 (seed 0, untuned: 16 features, 2 x 64
  CutlassMLP, one photon per Adam step, photons 100 to 500; the initial
  fit reproduces the 100-photon Voronoi fit to relative error 2e-6): MLE
  reference 0.499 (mean flux 1.04 of the truth), DRE a = 1 0.498 (1.06).
  Unlike the color mesh (0.66 to 0.70 of the true mean), the feature mesh
  holds the flux level; consistent with, not yet confirmed as, the
  per-corner Adam normalization explanation of the color mesh's drift (the
  decoder's weights see a gradient at every photon).
- Plan todo 14: DRE and NCE are the feature mesh's main arms; MLE is a
  reference.
- Results: `docs/pages/photon-flux/animations-v2/` (new run, also copied
  into `animations/`).

## 2026-10-07 18:18 — Animations, cell counts, baseline consistency, feature mesh

User directions (2026-10-07): "Again, we still appear to have diagrams
with far fewer than 100 photons to begin with What is going on here?";
"Why does docs/pages/photon-flux/animations/kodim05-dre-a2.gif appear to
have far fewer cells"; "Maybe I'm miscounting"; "A couple more
suggestions/ideas for representations that you should try: - Have a
learned feature associated with each mesh vertex - Interpolate and feed
through an nn with tcnn - This should give more representational capacity
- Look at the third party library for more inspiration - Fit with
NCE/DRE/MLE (KNN doesn't make sense here)"; "I would actually like you to
add this to the plan and try immediately"; "What is dtfe btw?"; "I also
have to be honest: I'm not sure the KDE/voronoi estimators that you've
designed are consistent? They should converge to the true solution with
enough samples. Make sure they are consistent"; "This means shrinking the
radius as iteration increases, in such a way that the reconstruction
converges".

- Animations and gallery (kodim05, seed 0, untuned, one-photon Adam
  steps), `docs/pages/photon-flux/animations/`: errors at 500 photons:
  initial fit 0.602, mesh fitted to the true image 0.355, MLE 0.572,
  DRE a = 1 0.557, DRE a = 2 0.534, NCE nu = 4 0.547, NCE nu = 16 0.544,
  fixed KDE 0.513, k-NN 0.538, Abramson 0.509, progressive 0.499,
  Voronoi 0.622, DTFE 0.714, resample-smoothed Voronoi 0.455 (the last
  three with one photon per cell or fixed retention, before the
  consistency change). Mean flux at 500 photons: 0.66 to 0.70 of the true
  mean for every mesh objective, 1.04 to 1.10 for the baselines.
- Cell counts: the initial mesh has 100 cells (one per initial photon,
  202 corners); these arms make no topology moves, so the count stays
  100. Readings at 500 photons: 7 (MLE) and 10 (DRE a = 2) cells below
  0.1% of the square; corner travel median 0.26, maximum 1.56 photon
  spacings. The animation drew edges 0.35 px wide; it now draws them
  0.9 px wide and titles each frame with its cell and collapsed-cell
  counts.
- Consistency audit: the fixed and Abramson KDE, k-NN and the progressive
  radii shrink with N as consistency needs; the Voronoi estimator, DTFE
  and the fixed-retention resample-smoothed estimator hold one photon (or
  a fixed number) per cell, so their relative variance does not fall.
  Change: the Voronoi family's photons per cell grow as
  `kappa = max(1, kappa0 * N ** gamma)` (Voronoi on the first N / kappa
  photons with counts per cell, gamma 1/2; DTFE with star photon mass,
  gamma 2/3; resampling with retention 1 / kappa and ceil(16 kappa)
  thinnings, gamma 2/3). `kappa = 1` reproduces the classical estimators
  exactly (unit tests). Gate `baseline-consistency` running.
- Feature mesh (plan todo 14): tiny-cuda-nn build in progress (fp32,
  sm_80, CUDA 13.0 toolchain from pip wheels to match torch 2.14+cu130;
  setup.py patched for setuptools 84 and C++20).
- Stopped work: none. Not yet run: the total-flux probe
  (`scripts/probes/probe_photon_flux_level.py`), waiting its turn.

## 2026-10-07 17:56 — Selection stopped; verification first, one run at a time

User directions (2026-10-07): "Hmm. I don't know if I buy that. I'm more
comfortable with using Adam. I'm sure there are Adam hyperparams that you
can play with to get things working better. As well as EMA, etc."; "I think
before a sweep we need to verify that things are working"; "Run things
sequentially, also, not all at once. Please produce visual
results/animations for MLE, NCE, DRE. Please produce visual results for
baselines".

- Stopped: the stage-one selection (PID 138866 and its 28 workers), at
  about 15 minutes of an hour; it wrote no result.
- Plan todo 13 rewritten: verification before selection; the momentum
  rebase clause removed (momentum SGD stays a comparison arm); the Adam
  levers listed (moment rates, epsilon on the flux-normalized gradient,
  rate and decay, warmup, an EMA of the corners).
- Code, uncommitted: `adam_epsilon` (applied to the gradient divided by the
  flux estimate; the default 1e-8 leaves steps unchanged up to epsilon) and
  `ema_decay` (default 0, which records the live mesh). The unit test
  `test_multiple_steps_with_fixed_corners_converge_to_the_em_solution`
  passes a stale third argument to `AdamState.update` and fails until
  fixed.
- Running: `scripts/figures/animate_photon_flux.py` on kodim05, one arm
  after another (initial fit, ground truth, MLE, DRE a = 1 and 2, NCE
  nu = 4 and 16, seven baselines), PID 147408, writing
  `docs/pages/photon-flux/animations/`.

## 2026-10-07 17:43 — Redesign landed; Adam drifts the flux down; selection running

User directions (2026-10-07): "Btw what i am most interested in re:
MLE/DRE/NCE is smaller photon batches with one gradient descent step per
batch. Other things can/should be tried but just wanted this noted"; "Sorry
why fixed times over fixed photon counts?"; "I'd prefer fixed photon
counts"; "Sorry — 'exact EM colors'? Why is this needed? ..."; "Is 0.513
really better than baselines? I thought KDE had ~0.2 error?"; "Can you also
produce animations of the evolution of the mesh/flux for each optimization
based approach? Same for KDE baselines"; "Also, TODO later: explore other
parametric representations. Maybe meshes with smooth edges controlled by
beside curves. Maybe a set of curves that get integrated via poisson image
reconstruction ..."; "I would also run some tests as N-> infinity as well to
make sure the different methods converge. Comparison occurs at low photons
though."; "Update the plan. Continue."

- Landed (commit "Redesign: ..."): initial mesh of the first M >= 100
  photons; 500-photon streams scored at 100 to 500; fixed-count batches
  weighted by the earlier flux estimate over the batch size; base arm one
  Adam step per photon; new arms (batch sizes, several steps per batch,
  exact EM colors, momentum SGD, initial counts 150 and 200); plan rewritten
  with todos 12 to 18 (convergence, animations, other representations).
- Answered: the 0.513 was the fixed KDE on kodim05, whose constant-image
  error is 0.578 (kodim01: 0.231); errors depend strongly on the image. The
  exact EM colors are the arm read from "full analytical solution"; the
  gradient arms need no floor.
- Reading (kodim05, seed 0, untuned): Adam drifts the total flux down (mean
  0.057 at 500 photons against a true 0.084 and a photon estimate of 0.088;
  0.051 to 0.066 for other moment rates); momentum SGD keeps it at the
  initial estimate (0.094) and reaches error 0.514 at rate 0.03, the best
  mesh reading so far (fixed KDE 0.513). Candidate cause: Adam's
  per-coordinate normalization with sparse, skewed gradients (a corner sees
  a large upward photon pull rarely and a small downward integral pull every
  step), which breaks the balance that sets the flux level. Next: compare
  the selected Adam and momentum arms; if momentum wins, rebase the
  objective comparison on it.
- L-BFGS stalled when one triple approached collinear under the global step
  cap; it now limits each corner separately and moves (it overfits early,
  error 17.7 at 200 photons before selection).
- Animation script works (`scripts/figures/animate_photon_flux.py`);
  convergence runner written (`scripts/regression/run_photon_flux_convergence.py`).
- Launched: selection of all arms, 4 streams per tuning image, 28 workers
  (PID 138866).

## 2026-10-07 17:06 — Initial mesh of 100 photons; parameters to explore

User directions (2026-10-07): "Got it. Have you tried different optimizers?
Single gradient step per batch with many smaller batches of the arriving
photons? Multiple gradients steps per batch? Full analytical solution? More
hyperparams for optimization are available here for optimization based
methods"; "Show me some images please"; "Then you can continue with
comparisons"; "Show me reconstructed images first"; "Stop. In the initial
results you shared, the mesh has nowhere near 100 cells. I asked you to
construct the initial mesh from the first 100 photons. What happened here?";
"This can also be a free parameter. Please use 100 as the minimum for now.";
"Please note the suggestions I've made — parameters that can be played
with, and then continue".

- Reconstructions of kodim05, kodim15 and kodim23 at 500 photons (untuned)
  were sent. Reading: the mesh beat every KDE on kodim15 (0.303 against
  0.320 to 0.375) and was close on the others; bright wedges spread from
  single corners; the mesh fitted to the true image reached 0.10 to 0.40.
- The initial mesh had 19 to 32 cells because the plan set the initial count
  to 4 N^(1/3) photons, a choice of mine listed among the plan's additions.
  The user's intent: the initial mesh is built from the first 100 photons,
  the count is a free parameter with minimum 100, and results run up to 500
  photons in total.
- Parameters the user named for the optimization-based methods: the
  optimizer itself; a single gradient step per batch with many smaller
  batches of arriving photons; multiple gradient steps per batch; the full
  analytical solution; more optimization hyperparameters.
- Stopped the selection run (PIDs 67906, 67908 and its workers); it tuned
  the old design.
- Next: initial count >= 100 (default 100), streams to exactly 500 photons
  scored at 100, 200, 300, 400 and 500; new step programs (several steps on
  each batch, colors solved exactly per batch, SGD with momentum); selection
  over learning rates, then over decay horizon, moment rates and step
  fraction; then the main grid.

## 2026-10-07 17:00 — Results stay within 500 photons

User directions (2026-10-07): "How are things going?"; "Can you show me the
best results so far?"; "Why are we running NCE with such high counts? The
goal was to produce results with up to 500 total photons"; "Answer my
questions first".

- Answered: the counts above 500 were only correctness gates (objective
  agreement at 1e5 and 1e6, the KDE slope to 1e5, the O(N log N) timing to
  1e6); every comparison uses 100, 200 and 500 photons. Untuned readings on
  kodim01 were shown; no main-grid results exist yet.
- Dropped the planned fixed-KDE curve to 1e5 photons. Photon efficiency now
  reads the KDE arm's own 100 to 500 curve from the main grid.
- Fitter: a step whose objective or gradient is non-finite leaves the mesh
  unchanged and is counted (`skipped_steps`); selection ignores candidates
  with a non-finite mean score. Two overflow warnings appeared during
  selection.
- Next: selection results, then the main grid.

## 2026-10-07 16:41 — Gates of todos 4 to 11; sampler; selection launched

User directions (2026-10-07): "Could you please share copies of the data
used as pngs as well?"; "How are things going?". The 24 processed true
images were sent as PNGs (8-bit display and 16-bit linear) with a contact
sheet; `scripts/figures/export_true_images.py` regenerates them.

- Unit gates pass (71 tests): Poisson dispersion at 1e6 photons; weighted
  photons average to the true flux for equal and unequal periods; seeds
  reproduce; sRGB decoding; evaluation zero and closed form; FAISS
  neighbors and float64 radii equal brute force; initial fit tiles the
  square; mean value coordinates equal barycentric on triangles and
  reproduce the ramp; 200 random large steps keep every cell convex;
  tracked cells equal exhaustive location; quadrature converges (level 1
  below 1e-5 relative); derivatives of every objective match central
  differences to 1e-6, total and reference term; sampled reference term
  converges to the quadrature integral as R^-1/2; every objective's
  population gradient vanishes at F = L; EM reaches KKT residual below
  1e-8; multiple Adam steps with fixed corners reach the EM colors;
  exchanges, divisions and merges keep cells convex; promoted photons leave
  the objective; objective-driven moves never raise it; a merge exactly
  inverts a division (log-ratios cancel to 1e-6); an exchange is undone by
  the opposite turn; an exchange-only chain visits states in proportion to
  the posterior.
- Heavy gates (`scripts/verify/verify_photon_flux_gates.py`,
  `outputs/gates/*.json`): KDE slope -0.651 and progressive -0.642 against
  -2/3 (bump image, 1e2 to 1e5 photons), raw Voronoi tail slope -0.025;
  initial fit time over N log N within a factor 1.63 for N = 1e3 to 1e6
  (268 s at 1e6); ground-truth fit 3.6e-10 (constant) and 6.3e-11 (ramp);
  Geweke z = -1.17 and -0.86.
- Objective agreement at 1e5 photons: median relative color error 0.028 to
  0.048 for every objective (sampling noise about 0.04). The first version
  required NCE's colors to agree across nu within 0.03; they agreed within
  0.043, at the sampling-noise level, because each objective's fit drew
  its own minibatches. The gate now fits nu = 1 and nu = 64 on the same
  photons with the same minibatches: median difference 0.0014 at 1e5
  photons and 0.0007 at 1e6 (PASS, 1683 s).
- Found and fixed: the mesh stored each cell's closing-edge neighbor at the
  wrong padded index, so the location walk fell back to exhaustive search
  (results unchanged, location about 3x faster). Merges must remove the
  edge's reflex corners; merges as first written never applied on a Voronoi
  mesh.
- Readings (not verdicts): the generalized posterior strongly penalizes new
  corners (unit prior density per coordinate against a proposal confined
  near an edge), so chains rarely accept divisions; the Geweke chain sits at
  3.9 cells for a Poisson prior mean of 6. Accumulated-photon arms
  (multiple steps, L-BFGS) overfit at default rates, as the well-posedness
  argument predicts.
- Speed: one sample per pixel for smooth fields (error change 7e-7), 4 x 4
  for the Voronoi estimate (4% change), 2 x 2 for its resampled form;
  streams cached by configuration and seed (identical results).
- Launched: `scripts/regression/select_photon_flux.py`, all selectable arms,
  counts 100/200/500, 8 replicates on kodim01 and kodim24, 24 workers.
- Next: fill `SELECTED`, run the main grid.

## 2026-10-07 15:57 — Todo 3 landed: application scaffold

Stop-hook direction (2026-10-07): "Polish the plan, then execute it
(complete the tasks in it)".

- Landed: `src/apps/photon_flux/` (config, presets, entry, data, photons,
  neighbors, mesh, objectives, fitting, baselines, evaluation, experiment),
  replacing the template's example application; pinned requirements; the
  Kodak download script and `data/kodak/` (source, rights, checksums).
- The usual Kodak host refuses scripted downloads (HTTP 401); the images
  come from the Purdue mirror of the Photo CD sampler at 3072 x 2048, so
  the plan's data section now names that source and its rights statement.
- Drafted for the user's approval: the contribution and project-model
  paragraphs and the representation-form lever in both agent files.
- Gate: source-tree audit 0 findings; architecture and unit tests pass;
  `flux-smoke` runs on CPU.
- Readings (kodim01, 500 expected photons, untuned, three seeds; not
  verdicts): full-resolution relative squared error 0.24 for the base arm
  and colors-only, against 0.231 for the constant true mean and 0.205 to
  0.21 for fixed KDE, k-NN and progressive KDE. One base run shrank a cell
  to area 4e-16. A fit takes 2 to 3 s on one core.
- Next: todo 4, the simulator gates.

## 2026-10-07 15:28 — Flux in absolute units over exposure periods

User directions (2026-10-07): "I see, you were accounting for exposure
time? I suppose that is okay"; "Yeah i think absolute units might be
better, since subsequent photons might not come in at uniform times (e.g.
same exposure period for each photon). I would still fit the parametric
representation to flux"; "And recover flux from the KDE approaches".

- Photons are collected over exposure periods: an initial period of
  duration $T_0$ and subsequent periods of unequal durations. Each photon is
  weighted by one over the exposure that collected it, so the weighted
  photons estimate the flux in absolute units.
- The initial Voronoi fit stays all at once over the initial period's $M$
  photons, with cell flux $1/(T_0 \cdot \text{cell area})$.
- The mesh and every KDE baseline recover the flux and are compared with
  the true image in those units. A single gradient step per period scales
  its learning rate by the period's duration (inverse-variance weighting).
- Next: plan todo 3.

## 2026-10-07 15:23 — Initial fit from the M photons at once; no time

User directions (2026-10-07): "Excuse me? Why is t_M appearing in the
denominator here"; "Compute the initial fit from the initial M photons all
at once. I have no idea why you are putting time in the denominator".

- Arrival times are gone from the method. The initial fit gives each cell
  the Voronoi estimate $1/(M \cdot \text{cell area})$ from the $M$ initial
  photons at once; the subsequent photons enter through their sample mean;
  every method estimates the true image normalized to unit integral and is
  compared with it.
- Next: plan todo 3.

## 2026-10-07 15:19 — Spec vetted; Voronoi corners, weighted DRE, no closed forms

User directions (2026-10-07): "Concerning that this wasn't obvious to you.
We're comparing the reconstructed fit to the true image."; "I clearly
stated linearly interpolated colors across vertices."; asked which points
are the mesh vertices, the user chose "Voronoi cell corners"; "A closed
form integral is also not required for DRE/NCE"; "Please vet the plan
against my initial message. Please make sure: what the initial voronoi fit
is and how it is computed is obvious; what is being optimized is obvious;
please pull bidirectional-radiance-caching from my GitHub (username
benattal), and checkout the adjoint branch. This should provide some
context in DRE/NCE, especially in the weighted sample setting"; "Put the
pulled repo in third party"; "We are avoiding using closed form integrals
so that we can use general representations. DRE NCE support this. MLE
requires quadrature".

- The mesh vertices are the Voronoi cell corners; colors are interpolated
  across each cell from its corners (mean value coordinates), and cells stay
  convex.
- The objectives use only point evaluations: DRE and NCE estimate their
  integrals with reference samples, maximum likelihood with quadrature.
- Following the radiance-measure DRE concept of the reference repository,
  the subsequent photons are weighted by one over the remaining exposure and
  the fit targets the flux itself; the power family uses that repository's
  parameterization $a$.
- The plan opens with the initial Voronoi fit and the optimized parameters,
  and maps every item of the initial direction to its place in the plan,
  with the plan's own additions listed separately.
- Landed: `third_party/bidirectional-radiance-caching` as a submodule at
  `88abdd9`, the adjoint branch.
- Next: plan todo 3.

## 2026-10-07 15:03 — Ground truth, data and noise clarified

User direction (2026-10-07): "The ground truth is the actual image..is that
not clear?"; "You do not need to use an astronomy image. Use natural images.
The underlying image structure need not be sparse. The photon stream
observations are."; "Yes the vertex positions are noisy. That is the point."

- The "ground truth solution" arm is the mesh fitted to the actual image.
  The separate converged-empirical-optimum arm is gone; its closed forms
  remain as gates of the objectives todo.
- The data are the 24 Kodak images (two tuning, 22 evaluation). The
  astronomy image and the sparse-structure test images are gone; a
  constant, a linear ramp and a Gaussian bump remain for the gates only.
- The concept states the noise in the initial mesh, in its photon-placed
  positions and its values, as what optimizing on subsequent photons
  reduces.

## 2026-10-07 14:47 — Plan written and repository initialized

User direction (2026-10-07): "In this repository, I want to create a
research project idea" to "Recover a flux image from a very spatially sparse
photon stream" of "100-500 photons" with "an expressive parametric
representation" optimized with "Maximum likelihood estimation", "Density
ratio estimation" and "Noise contrastive estimation"; "Create a plan in
docs/plans elaborating on this idea" and "Create an initial commit".

User directions during the same task (2026-10-07):

- "For the record, the initial voronoi fit should be able to be computed in
  O(NlogN) time, where N is the number of received photons."
- "Please use FAISS for any KNN related utilities"
- "It would be nice if part of the optimization process enabled topology
  changes to the mesh/diagram" and "Potentially using something like
  hamiltonian MCMC to optimize the objectives could be a good idea,
  especially if topology changes are involved".

The first two are recorded as rules in the plan and in both agent files;
the third became the topology and sampler todos and research question Q5.

- Landed: the plan, the concept, this tracker, index and navigation
  entries, and the initial commit of the template repository.
- Next: plan todo 2.
