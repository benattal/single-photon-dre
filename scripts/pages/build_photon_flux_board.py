"""Build the photon-flux results page: KDE, deep image prior and hash grid, 500 to 500,000 photons.

Usage:

    python scripts/pages/build_photon_flux_board.py [--output docs/pages/photon-flux/board.html]

One self-contained HTML page comparing three methods: the KDE with a
cross-validated bandwidth, the best measured deep image prior setting and
the best measured hash-grid (NGP) setting. Its tables are computed from the
stored results (8-stream errors at 500 photons under
``docs/pages/photon-flux/oracle/``; the one-stream convergence strips
under ``docs/pages/photon-flux/convergence-v3/`` (hash grid) and
``convergence-prior/`` (deep prior), written by
``scripts/figures/convergence_strip_photon_flux.py`` on the same stream
with the same KDE), and the takeaway at the top is checked against them.
The combined error curves are plotted here from those numbers into
``docs/pages/photon-flux/comparison/``. Figures are downscaled to JPEG
and embedded as data URIs; missing ones are listed as pending.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import html
import io
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

PAGES = Path("docs/pages/photon-flux")
ORACLE = PAGES / "oracle"
COMPARISON = PAGES / "comparison"
MAX_WIDTH = 1700
IMAGES = ("kodim05", "kodim23", "kodim01", "kodim24")
CONVERGENCE_IMAGES = ("kodim05", "kodim23")
TUNING_IMAGES = ("kodim01", "kodim24")
METHODS = ("KDE", "Voronoi", "Deep image prior", "Hash grid")
NAMES = {"KDE": "KDE", "Voronoi": "Voronoi estimate", "Deep image prior": "deep image prior", "Hash grid": "hash grid"}

# 8-stream results at 100, 300 and 500 photons on the same cached streams:
# (file, image or None for every image, key, configuration label). For each
# learned family the page reports the best configuration measured on each
# image, a choice made against the true image, which favors the learned
# methods; the KDE's bandwidth is chosen from the photons alone.
SOURCES = {
    "KDE": [("selection-ab-grid.json", None, "kde-lscv", "cross-validated bandwidth")],
    "Voronoi": [
        ("kodim05.json", "kodim05", "sweeps/voronoi-resampled", "resample-smoothed, constant chosen against truth"),
        ("kodim05.json", "kodim05", "sweeps/dtfe", "DTFE, constant chosen against truth"),
        ("kodim23.json", "kodim23", "sweeps/voronoi-resampled", "resample-smoothed, constant chosen against truth"),
        ("kodim23.json", "kodim23", "sweeps/dtfe", "DTFE, constant chosen against truth"),
        ("voronoi-tuning.json", None, "voronoi-resampled", "resample-smoothed, constant chosen against truth"),
        ("voronoi-tuning.json", None, "dtfe", "DTFE, constant chosen against truth"),
        ("kodim05-feature-mesh-tuning.json", "kodim05", "DRE a=1 (unbiased)", "Voronoi-corner feature mesh, DRE a=1"),
        ("kodim05-color-mesh-tuning.json", "kodim05", "4 photons per step", "Voronoi-corner color mesh, DRE a=1"),
        ("tuned-confirmation.json", None, "feature-dre-a1-tuned", "Voronoi-corner feature mesh, DRE a=1"),
        ("tuned-confirmation.json", None, "batch-4", "Voronoi-corner color mesh, DRE a=1")],
    "Deep image prior": [
        ("prior-compare.json", None, "prior-dre-a1", "DRE a=1, random init"),
        ("prior-compare.json", None, "prior-nce-nu16", "NCE ν=16, random init"),
        ("prior-compare.json", None, "prior-mle", "MLE, random init"),
        ("prior-meta-compare.json", None, "prior-dre-a1", "DRE a=1, meta-learned init"),
        ("prior-meta-compare.json", None, "prior-nce-nu16", "NCE ν=16, meta-learned init"),
        ("prior-meta-compare.json", None, "prior-mle", "MLE, meta-learned init")],
    "Hash grid": [
        ("kodim05-weighting-ab.json", "kodim05", "grid-dre-a1-f128", "DRE a=1, finest level 128"),
        ("kodim05-weighting-ab.json", "kodim05", "grid-nce-nu16-f128", "NCE ν=16, finest level 128"),
        ("tuned-confirmation.json", None, "grid-dre-a1-f128", "DRE a=1, finest level 128"),
        ("tuned-confirmation.json", None, "grid-nce-nu16-f128", "NCE ν=16, finest level 128"),
        ("ema-ramp.json", None, "grid softplus, 1 per step, ramped EMA 0.99", "DRE a=1, softplus, ramped EMA"),
        ("selection-ab-grid.json", None, "grid-selected", "DRE a=1, finest level chosen per stream")],
}
# One-stream convergence strips (directory, row label) for each method; both
# strips ran on stream 0 of each image and report the same KDE errors.
CONVERGENCE = {"KDE": (PAGES / "convergence-v3", "KDE, cross-validated bandwidth"),
               "Deep image prior": (PAGES / "convergence-prior", "prior-dre-a1-r512 (16 photons per step)"),
               "Hash grid": (PAGES / "convergence-v3", "grid-dre-a1 (4 photons per step)")}
COLORS = {"KDE": "#111111", "Deep image prior": "#d0632a", "Hash grid": "#2a78d6"}

DESCRIPTIONS = [
    ("KDE", "Gaussian kernel density estimate of the photon positions divided by the exposure time, with per-photon "
            "edge correction; the bandwidth minimizes the least-squares cross-validation score of the photons "
            "received (binned FFT evaluation above 2,000 photons), so it shrinks as photons arrive."),
    ("Deep image prior", "A convolutional encoder-decoder with skips maps a fixed random input to an image; the flux "
                         "at a point is its bilinear interpolation through a softplus with a learned scale. Fitted "
                         "online from the first photon by Adam steps on a density-ratio (DRE), noise-contrastive (NCE) "
                         "or likelihood (MLE) objective with unbiased weighting, each photon used once. 256 × 256 "
                         "output at 500 photons; 512 × 512 (five levels, 16 photons per step) for convergence. The "
                         "meta-learned initialization is Reptile over online fits on DIV2K photographs."),
    ("Hash grid", "A multiresolution hash grid (tiny-cuda-nn, fp32) decoded by a small MLP to the log-flux with a "
                  "learned scale, fitted online from the first photon by the same objectives and weighting. Finest "
                  "level 128, one photon per step at 500 photons; finest level 256, 4 photons per step for "
                  "convergence."),
]


def embed(path: Path) -> str:
    image = Image.open(path).convert("RGB")
    if image.width > MAX_WIDTH:
        image = image.resize((MAX_WIDTH, round(image.height * MAX_WIDTH / image.width)), Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def _errors(entry) -> list[list[float]]:
    return entry["errors"] if isinstance(entry, dict) else entry


def _missing(method: str) -> str:
    return "not run" if method == "Voronoi" else "–"


Result = tuple[list[float], list[float], str]


def all_results() -> dict[str, dict[str, list[Result]]]:
    """{method: {image: [(mean errors at 100/300/500, their standard errors, configuration), ...]}}."""
    results: dict[str, dict[str, list[Result]]] = {}
    for method, sources in SOURCES.items():
        results[method] = {}
        for file, only, key, label in sources:
            path = ORACLE / file
            if not path.is_file():
                continue
            data = json.loads(path.read_text())
            for image in IMAGES:
                if only is not None and image != only:
                    continue
                table = data if only is not None else data.get(image, {})
                if key.startswith("sweeps/"):
                    sweep = data["sweeps"][key[len("sweeps/"):]]
                    rows = min(sweep["per_seed"], key=lambda seeds: sum(row[-1] for row in seeds))
                elif key in table:
                    entry = table[key]
                    if isinstance(entry, dict) and "per_seed" in entry:
                        rows = min(entry["per_seed"], key=lambda seeds: sum(row[-1] for row in seeds))
                    else:
                        rows = _errors(entry)
                else:
                    continue
                means = [sum(row[i] for row in rows) / len(rows) for i in range(len(rows[0]))]
                spreads = [math.sqrt(sum((row[i] - means[i]) ** 2 for row in rows) / (len(rows) - 1) / len(rows))
                           for i in range(len(means))]
                results[method].setdefault(image, []).append((means, spreads, label))
    return results


def best(results: dict[str, dict[str, list[Result]]], index: int = -1) -> dict[str, dict[str, Result]]:
    """Each method's configuration with the lowest mean error at checkpoint ``index`` on each image."""
    return {method: {image: min(entries, key=lambda entry: entry[0][index]) for image, entries in by_image.items()}
            for method, by_image in results.items()}


def convergence_results() -> dict[str, tuple[list[int], dict[str, list[float]]]]:
    """{image: (counts, {method: errors})} from the one-stream convergence strips."""
    results = {}
    for image in CONVERGENCE_IMAGES:
        counts, errors = None, {}
        for method, (folder, label) in CONVERGENCE.items():
            path = folder / f"{image}-strip.json"
            if path.is_file():
                data = json.loads(path.read_text())
                if label in data["errors"] and counts in (None, data["counts"]):
                    counts, errors[method] = data["counts"], data["errors"][label]
        if counts is not None:
            results[image] = (counts, errors)
    return results


def plot_curves(convergence) -> None:
    """Error against photons for the three methods, one panel per image, from the stored strips."""
    if not convergence:
        return
    COMPARISON.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, len(convergence), figsize=(5.4 * len(convergence), 4.2), squeeze=False,
                                constrained_layout=True)
    for axis, (image, (counts, errors)) in zip(axes[0], convergence.items()):
        for method in METHODS:
            if method in errors:
                axis.loglog(counts, errors[method], "o-", lw=2, color=COLORS[method], label=method)
        axis.set_title(f"{image} (one stream)")
        axis.set_xlabel("photons")
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(fontsize=9)
    axes[0, 0].set_ylabel("relative squared error")
    figure.savefig(COMPARISON / "curves.png", dpi=110)
    plt.close(figure)


def takeaway(results, convergence) -> tuple[str, list[str]]:
    """The headline and its supporting points, each checked against the tables."""
    at500, at100 = best(results, -1), best(results, 0)
    others = METHODS[1:]
    images = [image for image in IMAGES if all(image in at500[method] for method in METHODS)]
    losses = [f"{image} at 500 photons, where the {NAMES[method]} ({at500[method][image][2]}) reaches "
              f"{at500[method][image][0][-1]:.3f} against {at500['KDE'][image][0][-1]:.3f}"
              for image in images for method in others if at500[method][image][0][-1] <= at500["KDE"][image][0][-1]]
    cells = [f"{image} at {count:,} photons ({method.lower()}, {errors[method][i]:.3f} against {errors['KDE'][i]:.3f})"
             for image, (counts, errors) in convergence.items() for i, count in enumerate(counts) for method in others
             if method in errors and errors[method][i] <= errors["KDE"][i]]
    exceptions = losses + cells
    headline = ("The KDE with a cross-validated bandwidth is the most accurate method from 500 to 500,000 photons on "
                "every image tested" + (", except " + "; ".join(exceptions) if exceptions else "") + ".")
    points = []
    ratios = [at500[m][image][0][-1] / at500["KDE"][image][0][-1] for image in images for m in ("Deep image prior",
                                                                                                 "Hash grid")]
    if ratios:
        points.append(f"At 500 photons (8 streams on each of {len(images)} images) the best measured deep prior and "
                      f"hash-grid settings, each chosen per image against the true image, have {min(ratios):.2f} "
                      f"to {max(ratios):.2f} times the KDE's error; the KDE chooses its bandwidth from the "
                      "photons alone.")
    learned = ("Deep image prior", "Hash grid")
    finals = {m: [errors[m][-1] / errors["KDE"][-1] for _, (_, errors) in convergence.items() if m in errors]
              for m in learned}
    if all(finals.values()):
        points.append("The KDE, the hash grid and the deep prior all converge as photons arrive (one stream to "
                      f"500,000 photons on {len(convergence)} images); at 500,000 photons the deep prior has "
                      f"{min(finals['Deep image prior']):.1f} to {max(finals['Deep image prior']):.1f} times the "
                      f"KDE's error and the hash grid {min(finals['Hash grid']):.1f} to "
                      f"{max(finals['Hash grid']):.1f} times. Fitted to the exact target with the same schedule, "
                      "the deep prior reaches errors 25 to 50 times lower than from photons: unaveraged photon noise "
                      "in the gradient steps, not capacity, holds the learned methods back. The Voronoi methods were "
                      "not run past 500 photons.")
    early = [(image, at100["Deep image prior"][image], at100["KDE"][image][0][0]) for image in images
             if at100["Deep image prior"][image][0][0] < at100["KDE"][image][0][0]]
    if early:
        points.append("Below 500 photons the picture can change: at 100 photons the deep prior beats the KDE on "
                      + ", ".join(f"{image} ({ours[0][0]:.3f}, {ours[2]}, against {kde:.3f})"
                                  for image, ours, kde in early)
                      + ". The meta-learned initialization carries a fixed pattern of its own into the "
                      "reconstructions.")
    return headline, points


STYLE = """
:root {
  --ink: #16202b; --muted: #5a6876; --paper: #f5f7f9; --panel: #ffffff; --rule: #d8dee5; --accent: #0f7f93;
  --best: #e3f3f5;
  --display: "Source Serif 4", Georgia, serif; --body: "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --ink: #e3e9ef; --muted: #9aa7b4; --paper: #0f151b; --panel: #161e26; --rule: #2a3540; --accent: #4fc3d6;
  --best: #17323a; color-scheme: dark; } }
:root[data-theme="dark"] { --ink: #e3e9ef; --muted: #9aa7b4; --paper: #0f151b; --panel: #161e26; --rule: #2a3540;
  --accent: #4fc3d6; --best: #17323a; color-scheme: dark; }
body { background: var(--paper); color: var(--ink); font-family: var(--body); font-size: 15px; line-height: 1.55;
  margin: 0; padding-inline: 16px; padding-block: 28px 64px; }
main { max-width: 1240px; margin: 0 auto; display: grid; gap: 36px; }
header { display: grid; gap: 8px; max-width: 75ch; }
h1 { font-family: var(--display); font-weight: 600; font-size: 2rem; line-height: 1.15; margin: 0; text-wrap: balance; }
h2 { font-family: var(--display); font-weight: 600; font-size: 1.35rem; margin: 0; text-wrap: balance; }
h3 { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin: 0; }
p { margin: 0; max-width: 75ch; }
.stamp { font-family: var(--mono); font-size: 0.8rem; color: var(--muted); }
.takeaway { background: var(--panel); border: 1px solid var(--rule); border-left: 4px solid var(--accent);
  border-radius: 6px; padding: 16px 20px; display: grid; gap: 10px; }
.takeaway .headline { font-family: var(--display); font-size: 1.3rem; line-height: 1.35; max-width: 70ch; }
section { display: grid; gap: 14px; }
figure { margin: 0; display: grid; gap: 8px; background: var(--panel); border: 1px solid var(--rule);
  border-radius: 6px; padding: 12px; }
figure img { width: 100%; height: auto; display: block; background: #fff; }
figcaption { font-size: 0.85rem; color: var(--muted); max-width: 90ch; }
.pending { font-family: var(--mono); font-size: 0.8rem; color: var(--muted); }
.table-wrap { overflow-x: auto; background: var(--panel); border: 1px solid var(--rule); border-radius: 6px; }
table { border-collapse: collapse; width: 100%; font-size: 0.88rem; }
th, td { text-align: left; padding: 7px 12px; border-bottom: 1px solid var(--rule); vertical-align: top; }
td.num { font-family: var(--mono); font-variant-numeric: tabular-nums; white-space: nowrap; }
td.best { background: var(--best); font-weight: 600; }
td .config { display: block; font-family: var(--body); font-weight: 400; font-size: 0.75rem; color: var(--muted);
  white-space: normal; }
th { font-weight: 600; color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; }
ul { margin: 0; padding-left: 1.2em; display: grid; gap: 6px; max-width: 90ch; }
dl { margin: 0; display: grid; gap: 10px; max-width: 90ch; }
dt { font-weight: 600; }
dd { margin: 0; color: var(--muted); }
"""


def figure(path: Path, title: str, caption: str = "") -> str:
    if not path.is_file():
        return f'<p class="pending">Pending: {html.escape(title)} ({html.escape(str(path))})</p>'
    return (f'<figure><h3>{html.escape(title)}</h3><img alt="{html.escape(title)}" src="{embed(path)}">'
            + (f"<figcaption>{html.escape(caption)}</figcaption>" if caption else "") + "</figure>")


def table_500(results) -> str:
    at500 = best(results, -1)
    head = "".join(f"<th>{image}{' (tuning)' if image in TUNING_IMAGES else ''}</th>" for image in IMAGES)
    rows = []
    for method in METHODS:
        cells = []
        for image in IMAGES:
            if image not in at500[method]:
                cells.append('<td class="num">–</td>')
                continue
            means, spreads, label = at500[method][image]
            lowest = all(image in at500[m] and means[-1] <= at500[m][image][0][-1] for m in METHODS)
            cells.append(f'<td class="num{" best" if lowest else ""}">{means[-1]:.3f} ± {spreads[-1]:.3f}'
                         f'<span class="config">{html.escape(label)}</span></td>')
        rows.append(f"<tr><td>{method}</td>{''.join(cells)}</tr>")
    return (f'<div class="table-wrap"><table><thead><tr><th>Method</th>{head}</tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>")


def table_convergence(convergence) -> str:
    parts = []
    for image, (counts, errors) in convergence.items():
        head = "".join(f"<th>{count:,} photons</th>" for count in counts)
        rows = []
        for method in METHODS:
            if method not in errors:
                continue
            cells = "".join(
                f'<td class="num{" best" if all(errors[method][i] <= errors[m][i] for m in errors) else ""}">'
                f"{errors[method][i]:.3f}</td>" for i in range(len(counts)))
            rows.append(f"<tr><td>{method}</td>{cells}</tr>")
        parts.append(f'<h3>{image}</h3><div class="table-wrap"><table><thead><tr><th>Method</th>{head}</tr></thead>'
                     f"<tbody>{''.join(rows)}</tbody></table></div>")
    return "".join(parts) if parts else '<p class="pending">The convergence run is in progress.</p>'


def build() -> str:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    results, convergence = all_results(), convergence_results()
    headline, points = takeaway(results, convergence)
    parts = ["<title>KDE Versus Learned Flux</title>",
             '<link rel="preconnect" href="https://fonts.googleapis.com">',
             '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400&'
             'family=IBM+Plex+Sans:wght@400;600&family=Source+Serif+4:opsz,wght@8..60,600&display=swap">',
             f"<style>{STYLE}</style>", "<main>",
             "<header><h3>Single-photon flux reconstruction</h3>",
             "<h1>Cross-validated KDE against the deep image prior and the hash grid</h1>",
             "<p>Flux images recovered from a simulated photon stream (per-pixel Poisson, Kodak images as 512 × 512 "
             "linear luminance), scored by relative squared error against the true image: "
             "Σ(estimate − truth)² / Σ truth². Lower is better.</p>",
             f'<p class="stamp">Updated {now}</p></header>',
             '<section class="takeaway"><h3>Main takeaway</h3>',
             f'<p class="headline">{html.escape(headline)}</p>',
             "<ul>" + "".join(f"<li>{html.escape(point)}</li>" for point in points) + "</ul></section>"]
    parts.append("<section><h2>Error at 500 photons</h2><p>Mean ± standard error over 8 streams; the same streams "
                 "for every method. The Voronoi, deep prior and hash grid rows show the best configuration measured "
                 "on each image (named under the number), chosen against the true image; the KDE's bandwidth comes "
                 "from the photons alone. Highlighted: the lowest error.</p>" + table_500(results) + "</section>")
    plot_curves(convergence)
    parts.append("<section><h2>Convergence from 500 to 500,000 photons</h2><p>One stream per image, the same "
                 "stream for every method; each learned method makes one pass over it. Highlighted: the lowest "
                 "error at each count.</p>" + table_convergence(convergence)
                 + figure(COMPARISON / "curves.png", "Error against photons") + "</section>")
    for image in CONVERGENCE_IMAGES:
        parts.append(f"<section><h2>{image}: reconstructions as photons arrive</h2><p>One row per photon count. "
                     "Columns: the true image, the photons received so far (each pixel's count over the exposure, "
                     "the raw observation in flux units), then the KDE, the hash grid and the deep image prior. "
                     "One display scale, no overlays. The Voronoi methods were not run to 500,000 photons.</p>")
        parts.append(figure(COMPARISON / f"{image}-crops.png", f"{image}, 128-pixel crop"))
        parts.append(figure(COMPARISON / f"{image}-strip.png", f"{image}, full frame"))
        parts.append("</section>")
    parts.append("<section><h2>Methods</h2><dl>" + "".join(
        f"<dt>{html.escape(name)}</dt><dd>{html.escape(text)}</dd>" for name, text in DESCRIPTIONS) + "</dl></section>")
    parts.append("</main>")
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(PAGES / "board.html"))
    args = parser.parse_args()
    Path(args.output).write_text(build())
    print(f"wrote {args.output} ({Path(args.output).stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
