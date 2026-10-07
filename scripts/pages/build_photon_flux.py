"""Build the sparse-photon flux results page.

Usage:

    python scripts/pages/build_photon_flux.py --grid outputs/grid --selection outputs/selection/selection.json \
        --gates outputs/gates --summary outputs/grid/summary.json \
        [--output docs/pages/photon-flux]

Writes a standalone page (``index.html`` and ``assets/``): the headline table
per expected count, error against photon count and against scale, the paired
differences of the mesh arms against the base arm, the registered views of a
few images, the gate results and the selected constants. Every number is read
from the runs' ``metrics.json`` files and the scoring summary; view panels are
copied from the run directories. The page shows a build stamp and, for each
source, its newest record.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])

import numpy as np  # noqa: E402

# Reference categorical palette (dataviz skill), fixed order, light / dark.
SERIES = [("#2a78d6", "#3987e5"), ("#eb6834", "#d95926"), ("#1baf7a", "#199e70"), ("#eda100", "#c98500"),
          ("#e87ba4", "#d55181"), ("#008300", "#008300"), ("#4a3aa7", "#9085e9"), ("#e34948", "#e66767")]
VIEW_IMAGES = ("kodim05", "kodim15", "kodim23")
LEVELS = ("512", "256", "128", "64", "32", "16")

STYLE = """
:root { color-scheme: light; --surface: #fcfcfb; --page: #f6f5f2; --ink: #0b0b0b; --ink-2: #52514e;
  --ink-3: #8a8984; --grid: #e4e3df; --rule: #d6d5d0;
  %LIGHT% }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) { color-scheme: dark;
  --surface: #1a1a19; --page: #121211; --ink: #ffffff; --ink-2: #c3c2b7; --ink-3: #8f8e86; --grid: #2c2c2a;
  --rule: #3a3a37; %DARK% } }
:root[data-theme="dark"] { color-scheme: dark; --surface: #1a1a19; --page: #121211; --ink: #ffffff;
  --ink-2: #c3c2b7; --ink-3: #8f8e86; --grid: #2c2c2a; --rule: #3a3a37; %DARK% }
body { background: var(--page); color: var(--ink); font: 15px/1.5 system-ui, -apple-system, Segoe UI, sans-serif;
  margin: 0; padding: 24px clamp(16px, 4vw, 48px); }
main { max-width: 1100px; margin: 0 auto; }
h1 { font-size: 1.6rem; margin: 0 0 4px; } h2 { font-size: 1.15rem; margin: 32px 0 8px; }
p, li { color: var(--ink-2); max-width: 75ch; }
.stamp { color: var(--ink-3); font-size: 0.85rem; }
.card { background: var(--surface); border: 1px solid var(--rule); border-radius: 8px; padding: 16px; margin: 12px 0; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-size: 0.86rem; font-variant-numeric: tabular-nums; }
th, td { padding: 4px 10px; border-bottom: 1px solid var(--grid); text-align: right; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--ink-2); font-weight: 600; }
svg text { fill: var(--ink-2); font-size: 11px; } svg .axis { stroke: var(--rule); } svg .gridline { stroke: var(--grid); }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 0.82rem; color: var(--ink-2); margin-top: 6px; }
.legend span::before { content: ""; display: inline-block; width: 12px; height: 3px; border-radius: 2px;
  background: var(--c); vertical-align: middle; margin-right: 6px; }
#tip { position: fixed; pointer-events: none; background: var(--surface); color: var(--ink); border: 1px solid var(--rule);
  border-radius: 6px; padding: 4px 8px; font-size: 0.8rem; display: none; box-shadow: 0 2px 8px rgba(0,0,0,.15); }
img { max-width: 100%; border-radius: 6px; }
"""

SCRIPT = """
const tip = document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el => {
  el.addEventListener('mousemove', e => { tip.style.display = 'block'; tip.textContent = el.dataset.tip;
    tip.style.left = (e.clientX + 12) + 'px'; tip.style.top = (e.clientY + 12) + 'px'; });
  el.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
});
"""


def palette_css(dark: bool) -> str:
    return " ".join(f"--s{i + 1}: {pair[1 if dark else 0]};" for i, pair in enumerate(SERIES))


def line_chart(series: list[tuple[str, list[tuple[float, float]]]], x_label: str, y_label: str,
               x_log: bool = True, width: int = 640, height: int = 320) -> str:
    """Log-log line chart; each series is (label, [(x, y)]); colors by fixed slot order."""
    left, right, top, bottom = 64, 150, 16, 44
    xs = [x for _, points in series for x, _ in points]
    ys = [y for _, points in series for _, y in points if y > 0]
    fx = (lambda v: math.log10(v)) if x_log else (lambda v: v)
    x0, x1 = fx(min(xs)), fx(max(xs))
    y0, y1 = math.log10(min(ys)) - 0.05, math.log10(max(ys)) + 0.05
    sx = lambda v: left + (fx(v) - x0) / max(x1 - x0, 1e-9) * (width - left - right)
    sy = lambda v: top + (y1 - math.log10(v)) / (y1 - y0) * (height - top - bottom)
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{html.escape(y_label)}">']
    for exponent in range(math.floor(y0), math.ceil(y1) + 1):
        for mantissa in (1, 2, 5):
            value = mantissa * 10 ** exponent
            if y0 <= math.log10(value) <= y1:
                y = sy(value)
                parts.append(f'<line class="gridline" x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}"/>')
                parts.append(f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end">{value:g}</text>')
    for x in sorted(set(xs)):
        parts.append(f'<text x="{sx(x):.1f}" y="{height - bottom + 16}" text-anchor="middle">{x:g}</text>')
    parts.append(f'<line class="axis" x1="{left}" x2="{width - right}" y1="{height - bottom}" y2="{height - bottom}"/>')
    parts.append(f'<text x="{(left + width - right) / 2}" y="{height - 6}" text-anchor="middle">{html.escape(x_label)}</text>')
    parts.append(f'<text x="14" y="{(top + height - bottom) / 2}" text-anchor="middle" '
                 f'transform="rotate(-90 14 {(top + height - bottom) / 2})">{html.escape(y_label)}</text>')
    for index, (label, points) in enumerate(series):
        color = f"var(--s{index + 1})"
        path = " ".join(f"{'M' if k == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for k, (x, y) in enumerate(points))
        parts.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2"/>')
        for x, y in points:
            parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" fill="{color}" stroke="var(--surface)" '
                         f'stroke-width="2" data-tip="{html.escape(label)}: {y:.4f} at {x:g}"/>')
        x_last, y_last = points[-1]
        parts.append(f'<text x="{sx(x_last) + 8:.1f}" y="{sy(y_last) + 4:.1f}">{html.escape(label)}</text>')
    parts.append("</svg>")
    legend = "".join(f'<span style="--c: var(--s{i + 1})">{html.escape(label)}</span>' for i, (label, _) in enumerate(series))
    return "".join(parts) + f'<div class="legend">{legend}</div>'


def difference_chart(rows: list[tuple[str, float, float]], width: int = 640) -> str:
    """Paired differences with two-standard-error whiskers; a zero rule; one series."""
    height = 26 * len(rows) + 50
    left, right = 170, 30
    bound = max(abs(m) + 2 * s for _, m, s in rows) * 1.1
    sx = lambda v: left + (v + bound) / (2 * bound) * (width - left - right)
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="paired differences">']
    parts.append(f'<line class="axis" x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="8" y2="{height - 34}"/>')
    for tick in np.linspace(-bound, bound, 5):
        parts.append(f'<text x="{sx(tick):.1f}" y="{height - 18}" text-anchor="middle">{tick:+.3f}</text>')
    for index, (label, mean, error) in enumerate(rows):
        y = 20 + 26 * index
        parts.append(f'<text x="{left - 8}" y="{y + 4}" text-anchor="end">{html.escape(label)}</text>')
        parts.append(f'<line x1="{sx(mean - 2 * error):.1f}" x2="{sx(mean + 2 * error):.1f}" y1="{y}" y2="{y}" '
                     f'stroke="var(--s1)" stroke-width="2"/>')
        parts.append(f'<circle cx="{sx(mean):.1f}" cy="{y}" r="5" fill="var(--s1)" stroke="var(--surface)" stroke-width="2" '
                     f'data-tip="{html.escape(label)}: {mean:+.4f} ± {2 * error:.4f} (2 SE)"/>')
    parts.append(f'<text x="{(left + width - right) / 2}" y="{height - 2}" text-anchor="middle">'
                 'paired difference in full-resolution relative squared error (negative is better)</text>')
    parts.append("</svg>")
    return "".join(parts)


def newest_runs(grid: Path) -> dict[tuple[str, str], Path]:
    runs: dict[tuple[str, str], Path] = {}
    for metrics in sorted(grid.glob("*/flux-*/metrics.json")):
        run = metrics.parent
        _, image, arm = run.name.rsplit("_", 2)[0].split("-", 2)
        key = (arm, image)
        if key not in runs or run.name > runs[key].name:
            runs[key] = run
    return runs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grid", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--gates", required=True)
    parser.add_argument("--output", default="docs/pages/photon-flux")
    args = parser.parse_args()
    output = Path(args.output)
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    summary = json.loads(Path(args.summary).read_text())
    selection = json.loads(Path(args.selection).read_text())
    runs = newest_runs(Path(args.grid))
    counts = sorted({int(key.split("/n")[1]) for key in summary})
    arms = sorted({key.split("/n")[0] for key in summary})
    newest = max(path.stat().st_mtime for path in runs.values())
    sections = []

    # Headline tables.
    for count in counts:
        rows = []
        for arm in sorted(arms, key=lambda a: summary.get(f"{a}/n{count}", {}).get("error_512", {}).get("mean", 9)):
            entry = summary.get(f"{arm}/n{count}")
            if entry is None:
                continue
            paired = entry.get("paired_difference_512")
            paired_text = "" if not paired else "{:+.4f} ± {:.4f}".format(paired["mean"], paired["standard_error"])
            efficiency = entry.get("photon_efficiency", {}).get("median")
            efficiency_text = "" if efficiency is None or not math.isfinite(efficiency) else f"{efficiency:.2f}"
            error = entry["error_512"]
            bias, variance = entry.get("relative_squared_bias"), entry.get("relative_variance")
            rows.append(
                f"<tr><td>{html.escape(arm)}</td><td>{error['mean']:.4f} ± {error['standard_error']:.4f}</td>"
                f"<td>{entry['error_64']['mean']:.4f}</td><td>{entry['error_16']['mean']:.4f}</td>"
                f"<td>{paired_text}</td>"
                f"<td>{'' if bias is None else f'{bias:.4f}'}</td><td>{'' if variance is None else f'{variance:.4f}'}</td>"
                f"<td>{entry['replicates']}</td><td>{efficiency_text}</td></tr>")
        sections.append(
            f"<h2>{count} photons</h2><div class='card scroll'><table><tr><th>arm</th>"
            "<th>error, 512²</th><th>error, 64²</th><th>error, 16²</th><th>paired vs base</th>"
            "<th>bias²</th><th>variance</th><th>replicates</th><th>photon efficiency</th></tr>"
            + "".join(rows) + "</table></div>")

    # Error against photon count.
    chart_arms = [a for a in ("ground-truth", "base", "initial-fit", "kde", "knn", "progressive", "abramson",
                              "voronoi-resampled") if any(f"{a}/n{c}" in summary for c in counts)]
    series = [(arm, [(c, summary[f"{arm}/n{c}"]["error_512"]["mean"]) for c in counts if f"{arm}/n{c}" in summary])
              for arm in chart_arms]
    error_chart = line_chart(series, "photons received", "relative squared error, 512²")
    # Error against scale at the largest count.
    largest = counts[-1]
    scale_series = [(arm, [(int(level), summary[f"{arm}/n{largest}"][f"error_{level}"]["mean"]) for level in LEVELS])
                    for arm in ("ground-truth", "base", "kde", "knn") if f"{arm}/n{largest}" in summary]
    scale_chart = line_chart(scale_series, "pyramid side (pixels)", f"relative squared error, n = {largest}")
    differences = sorted(
        [(arm, summary[f"{arm}/n{largest}"]["paired_difference_512"]["mean"],
          summary[f"{arm}/n{largest}"]["paired_difference_512"]["standard_error"])
         for arm in arms if arm != "base" and "paired_difference_512" in summary.get(f"{arm}/n{largest}", {})],
        key=lambda row: row[1])
    sections.insert(0, "<h2>Error against photon count</h2><div class='card'>" + error_chart + "</div>"
                    "<h2>Error against scale</h2><div class='card'>" + scale_chart + "</div>"
                    f"<h2>Paired differences against the base arm, n = {largest}</h2><div class='card'>"
                    + difference_chart(differences) + "</div>")

    # Views.
    gallery = []
    for image in VIEW_IMAGES:
        for arm in ("base", "kde", "ground-truth"):
            run = runs.get((arm, image))
            if run and (run / "views.png").is_file():
                target = assets / f"{image}-{arm}.png"
                shutil.copyfile(run / "views.png", target)
                gallery.append(f"<figure class='card'><img src='assets/{target.name}' alt='{image} {arm}'>"
                               f"<figcaption class='stamp'>{image}, {arm}, n = {largest}: true image, one "
                               "reconstruction, replicate mean, signed difference</figcaption></figure>")
    sections.append("<h2>Registered views</h2>" + "".join(gallery))

    # Gates and selection.
    gate_rows = []
    for path in sorted(Path(args.gates).glob("*.json")):
        for name, entry in json.loads(path.read_text()).items():
            gate_rows.append(f"<tr><td>{html.escape(name)}</td><td>{'pass' if entry['pass'] else 'FAIL'}</td>"
                             f"<td>{entry.get('seconds', float('nan')):.0f} s</td></tr>")
    sections.append("<h2>Heavy gates</h2><div class='card scroll'><table><tr><th>gate</th><th>result</th><th>time</th></tr>"
                    + "".join(gate_rows) + "</table></div>")
    selection_rows = "".join(
        f"<tr><td>{html.escape(entry['arm'])}</td><td>{html.escape(json.dumps(entry['selected']))}</td></tr>"
        for entry in selection)
    sections.append("<h2>Constants selected by prequential score</h2><div class='card scroll'><table>"
                    "<tr><th>arm</th><th>selected</th></tr>" + selection_rows + "</table></div>")

    stamp = time.strftime("%Y-%m-%d %H:%M")
    page = f"""<title>Sparse-photon flux results</title>
<style>{STYLE.replace('%LIGHT%', palette_css(False)).replace('%DARK%', palette_css(True))}</style>
<main>
<h1>Sparse-photon flux reconstruction</h1>
<p class="stamp">Built {stamp}; newest source run {time.strftime('%Y-%m-%d %H:%M', time.localtime(newest))};
{len(runs)} experiments on the evaluation images.</p>
<p>Every reconstruction is compared with the true image (linear luminance, 512 × 512) by the relative squared
error, at full resolution and after 2 × 2 box averaging down to 16². Values are means over the 22 evaluation images
of each image's mean over its replicate streams, with standard errors across images. Paired differences use the
streams both arms share. Photon efficiency is the count at which the fixed kernel density estimate reaches the
arm's error at 500 photons, interpolated on its own 100 to 500 curve, divided by 500 (0 means below 100,
inf above 500).</p>
{''.join(sections)}
</main>
<div id="tip"></div>
<script>{SCRIPT}</script>
"""
    (output / "index.html").write_text(page)
    print(f"wrote {output / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
