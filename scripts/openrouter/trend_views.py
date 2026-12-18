# SPDX-License-Identifier: MIT
"""Shared views of observed token shares for the two trends pages."""

import calendar
from datetime import date, timedelta
from html import escape
import math

from .analysis import _window

HYBRIDS = (("hybrid_linear", "Linear hybrids"), ("hybrid_mamba", "Mamba hybrids"))
ATTENTION = (("sparse_attention", "Sparse attention"), ("local_global_attention", "Windowed attention"))


def _label(day):
    return f"{calendar.month_abbr[day.month]} {day.day}, {day.year}"


def snapshot(analysis, series, colors):
    """Compare shares with changes in volume, using the same 30-day windows."""
    pair = analysis["windows"]["text"]["30"]
    current = pair["current"]
    start, end = (date.fromisoformat(current[key]) for key in ("start", "end"))
    cards = []
    for key, label in series:
        value = current["shares"].get(key)
        visible = key in current["observed_categories"] and value is not None
        share = f"{value:.2f}%" if visible else "—"
        delta = pair.get("share_change_pp", {}).get(key)
        growth = pair.get("growth_percent", {}).get(key)
        if visible and delta is not None and growth is not None:
            detail = f"{delta:+.2f} pp &nbsp; · &nbsp; {growth:+.1f}% tokens"
        else:
            detail = "No comparison available" if visible else "Not individually observed"
        cards.append(f'''<div class="trend-stat" style="--series:{colors[key]}">
            <h3>{label}</h3><strong>{share}</strong><span>{detail}</span></div>''')
    period = f"{_label(start)} – {_label(end)}"
    if not current.get("complete"):
        period += f' · {current["days"]} days observed'
    named_unknown = current["shares"].get("unknown")
    tail = current["shares"].get("other")
    coverage = ("The denominator includes all reported text tokens." if named_unknown is None or tail is None else
                f"All text tokens count, including {named_unknown:.1f}% with unresolved architecture and "
                f"{tail:.1f}% below the daily top 50.")
    return f'''<section class="panel trend-snapshot">
        <div class="trend-heading"><h2>30-day token share</h2><span>{period}</span></div>
        <div class="trend-stats">{''.join(cards)}</div>
        <p class="note">{coverage} Changes compare share in percentage points (pp) and token volume in percent against the previous 30 days.</p>
    </section>'''


def _rolling_shares(daily, end, series):
    """Weekly samples of 30-day shares. Break lines on missing windows."""
    keys = [key for key, _ in series]
    points = []
    for weeks in range(26, -1, -1):
        day = end - timedelta(weeks=weeks)
        window = _window(daily, day - timedelta(days=29), day, labels=keys)
        points.append((day, {
            key: window["shares"][key] if window["complete"] and key in window["observed_categories"] else None
            for key in keys
        }))
    return points


def thumbnail(analysis, title, series, colors):
    """An accessible, dated chart for the home page, regenerated with the data."""
    end = date.fromisoformat(analysis["end_date"])
    samples = _rolling_shares(analysis["daily"]["text"], end, series)
    peak = max((v for _, row in samples for v in row.values() if v is not None), default=0)
    scale = max(2, 2 * math.ceil(peak / 2))
    layers, legend, defs, desc = [], [], [], []
    for j, (key, label) in enumerate(series):
        color = colors[key]
        value = samples[-1][1][key]
        shown = f"{value:.2f}%" if value is not None else "—"
        desc.append(f"{label} {shown}")
        defs.append(f'<linearGradient id="area{j}" x2="0" y2="1"><stop stop-color="{color}" stop-opacity=".26"/><stop offset="1" stop-color="{color}" stop-opacity=".02"/></linearGradient>')
        legend.append(f'''<g transform="translate({38 + 270*j} 475)">
    <rect width="28" height="7" y="-12" rx="3.5" fill="{color}"/>
    <text x="40" font-size="21" fill="#deebff">{label}</text>
    <text y="65" font-size="53" font-weight="700" fill="{color}">{shown}</text>
  </g>''')
        run = []
        for i, (_, row) in enumerate(samples):
            if row[key] is not None:
                x, y = 85 + i * 465 / (len(samples)-1), 373 - 207 * row[key] / scale
                run.append((x, y))
            if run and (row[key] is None or i == len(samples)-1):
                points = " ".join(f"{x:.1f},{y:.1f}" for x, y in run)
                x, y = run[-1]
                layers.append(f'''<path d="M{run[0][0]:.1f},373 L{points} L{x:.1f},373 Z" fill="url(#area{j})"/>
  <polyline points="{points}" stroke="{color}" stroke-width="7" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
  <circle cx="{x:.1f}" cy="{y:.1f}" r="9" stroke="#0b1026" stroke-width="3" fill="{color}"/>''')
                run = []
    ticks = ''.join(f'<text x="67" y="{381-i*103.5}" text-anchor="end">{i*scale//2}%</text>' for i in range(3))
    dates = ''.join(f'<text x="{85+i*465/26:.1f}" y="414" text-anchor="middle">{calendar.month_abbr[samples[i][0].month]}</text>' for i in (0, 9, 17, 26))
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="600" height="600" viewBox="0 0 600 600" role="img" aria-labelledby="title desc" font-family="system-ui, sans-serif">
  <title id="title">{escape(title)}</title>
  <desc id="desc">Weekly samples of 30-day OpenRouter text token shares through {_label(end)}. {', '.join(desc)}. Gaps indicate incomplete windows or unobserved categories.</desc>
  <defs>
    <radialGradient id="sky" cx="85%" cy="0%" r="104%"><stop stop-color="#1a3272"/><stop offset="1" stop-color="#080e26"/></radialGradient>
    {''.join(defs)}
  </defs>
  <rect width="600" height="600" fill="url(#sky)"/>
  <text x="38" y="71" fill="#f5f9ff" font-weight="750" letter-spacing="-1.5" font-size="49">{escape(title)}</text>
  <text x="40" y="116" fill="#bbcef0" font-size="24">30-day token share · {_label(end)}</text>
  <path d="M85 166H550M85 269.5H550M85 373H550" stroke="#829cca" stroke-opacity=".35" stroke-width="2" stroke-dasharray="5 7"/>
  <g font-size="21" fill="#b0c6ec">{ticks}{dates}</g>
  {''.join(layers)}
  {''.join(legend)}
</svg>
'''
