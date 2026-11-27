"""Self-contained HTML report (inline CSS and SVG) plus a JSON file."""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import timedelta
from html import escape
from pathlib import Path

from capacity.data import Series
from capacity.facts import LEVELS, fmt
from capacity.forecast import Forecast
from capacity.summary import Summary

HISTORY_DAYS_SHOWN = 60
W, H = 760, 300
ML, MR, MT, MB = 48, 96, 16, 36

CSS = """
:root { --bg:#ffffff; --fg:#1d232a; --muted:#5d6772; --line:#d9dee3; --hist:#2f6db3;
        --band:#2f6db3; --warn:#c58a00; --crit:#c23a2b; --card:#f5f7f9; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#14181c; --fg:#e4e8ec; --muted:#9aa4ae; --line:#323a42; --hist:#6ea8ec;
          --band:#6ea8ec; --warn:#e0b040; --crit:#ef6a5a; --card:#1c2228; }
}
body { margin:0; background:var(--bg); color:var(--fg);
       font:15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width:820px; margin:0 auto; padding:24px 16px 48px; }
h1 { font-size:22px; margin:0 0 4px; }
.sub { color:var(--muted); margin:0 0 20px; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:12px; }
.tile { background:var(--card); border-radius:8px; padding:12px 14px; }
.tile b { display:block; font-size:22px; }
.tile span { color:var(--muted); font-size:13px; }
.summary { background:var(--card); border-radius:8px; padding:14px 16px; margin:20px 0; }
.source { color:var(--muted); font-size:13px; margin-top:6px; }
table { border-collapse:collapse; width:100%; margin:12px 0 20px; }
th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); }
svg { width:100%; height:auto; display:block; }
svg text { fill:var(--muted); font-size:11px; }
"""


def _scale(lo: float, hi: float, a: float, b: float):
    return lambda v: a + (v - lo) * (b - a) / (hi - lo)


def chart_svg(series: Series, fc: Forecast, facts: dict) -> str:
    hist = series.pct[-HISTORY_DAYS_SHOWN:]
    n = len(hist)
    band = fc.band
    horizon = len(band.get("p50", []))
    values = list(hist) + band.get("p10", [])
    lo = max(0.0, math.floor((min(values) - 5) / 10) * 10)
    hi = 100.0
    x = _scale(-(n - 1), max(horizon, 1), ML, W - MR)
    y = _scale(lo, hi, H - MB, MT)

    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Used capacity, last {n} days and forecast">']
    for g in range(int(lo), 101, 10):
        out.append(f'<line x1="{ML}" x2="{W - MR}" y1="{y(g):.1f}" y2="{y(g):.1f}" stroke="var(--line)"/>')
        out.append(f'<text x="{ML - 6}" y="{y(g) + 4:.1f}" text-anchor="end">{g}%</text>')

    if horizon:
        upper = [(0, hist[-1])] + [(d + 1, v) for d, v in enumerate(band["p90"])]
        lower = [(d + 1, v) for d, v in enumerate(band["p10"])][::-1] + [(0, hist[-1])]
        pts = " ".join(f"{x(d):.1f},{y(min(v, hi)):.1f}" for d, v in upper + lower)
        out.append(f'<polygon points="{pts}" fill="var(--band)" fill-opacity="0.18" stroke="none"/>')
        med = [(0, hist[-1])] + [(d + 1, v) for d, v in enumerate(band["p50"])]
        pts = " ".join(f"{x(d):.1f},{y(min(v, hi)):.1f}" for d, v in med)
        out.append(f'<polyline points="{pts}" fill="none" stroke="var(--band)" stroke-width="1.5" stroke-dasharray="5 4"/>')

    pts = " ".join(f"{x(i - (n - 1)):.1f},{y(v):.1f}" for i, v in enumerate(hist))
    out.append(f'<polyline points="{pts}" fill="none" stroke="var(--hist)" stroke-width="2"/>')

    for key, label in LEVELS:
        thr = facts[f"{key}_threshold_pct"]
        color = f"var(--{key})"
        if lo <= thr <= hi:
            out.append(f'<line x1="{ML}" x2="{W - MR}" y1="{y(thr):.1f}" y2="{y(thr):.1f}" stroke="{color}" stroke-dasharray="3 3"/>')
            out.append(f'<text x="{W - MR + 6}" y="{y(thr) + 4:.1f}" style="fill:{color}">{label} {thr}%</text>')

    out.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{MT}" y2="{H - MB}" stroke="var(--muted)" stroke-width="0.8"/>')
    first = series.dates[-n]
    last = series.dates[-1]
    labels = [(-(n - 1), first.isoformat(), "start"), (0, last.isoformat(), "middle")]
    if horizon:
        labels.append((horizon, (last + timedelta(days=horizon)).isoformat(), "end"))
    for d, text, anchor in labels:
        out.append(f'<text x="{x(d):.1f}" y="{H - MB + 18}" text-anchor="{anchor}">{text}</text>')
    out.append("</svg>")
    return "\n".join(out)


def _tiles(facts: dict) -> str:
    items = [
        (f"{fmt(facts, 'used_pct')}%", "used"),
        (f"{fmt(facts, 'used_tb')} TB", f"of {fmt(facts, 'total_tb')} TB"),
        (f"{fmt(facts, 'free_tb')} TB", "free"),
    ]
    if facts["growth_tb_per_day"] is not None:
        items.append((f"{fmt(facts, 'growth_tb_per_day')} TB", "growth per day"))
    return "".join(f'<div class="tile"><b>{escape(v)}</b><span>{escape(k)}</span></div>' for v, k in items)


def _table(facts: dict) -> str:
    if facts["status"] != "ok":
        return f"<p>Not enough history to forecast ({facts['history_days']} days).</p>"
    s, l = facts["short_horizon_days"], facts["long_horizon_days"]
    rows = [f"<tr><th>Threshold</th><th>Within {s} days</th><th>Within {l} days</th><th>Likely crossing</th></tr>"]
    for key, name in LEVELS:
        rows.append(
            f"<tr><td>{name} {facts[f'{key}_threshold_pct']}%</td>"
            f"<td>{facts[f'p_{key}_{s}d_pct']}%</td><td>{facts[f'p_{key}_{l}d_pct']}%</td>"
            f"<td>{escape(facts[f'{key}_median_date'] or '-')}</td></tr>"
        )
    return "<table>" + "".join(rows) + "</table>"


def render_html(series: Series, fc: Forecast, facts: dict, summary: Summary) -> str:
    title = f"Capacity report {facts['cluster']} {facts['report_date']}"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>Storage capacity: {escape(facts['cluster'])}</h1>
<p class="sub">Report date {escape(facts['report_date'])}, {facts['history_days']} days of history</p>
<div class="tiles">{_tiles(facts)}</div>
<div class="summary">
<div>{escape(summary.text)}</div>
<div class="source">Summary source: {escape(summary.source)} ({escape(summary.reason)})</div>
</div>
{_table(facts)}
{chart_svg(series, fc, facts)}
<p class="source">Solid line: used percent, last {HISTORY_DAYS_SHOWN} days. Shaded band: 10th to 90th percentile of simulated paths, dashed line: median path.</p>
</main>
</body>
</html>
"""


def write_report(
    series: Series, fc: Forecast, facts: dict, summary: Summary, out_dir: str | Path
) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    html_path = out / "report.html"
    json_path = out / "report.json"
    html_path.write_text(render_html(series, fc, facts, summary), encoding="utf-8")
    payload = {
        "facts": facts,
        "summary": asdict(summary),
        "crossings": [asdict(c) for c in fc.crossings],
        "band": fc.band,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return html_path, json_path
