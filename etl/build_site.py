"""Build the static site into docs/ (GitHub Pages).

Pages: index, per-league hubs, fixture previews, team dashboards,
players, track record. All numbers come from the fitted models and the
feature tables; page copy is template-written from real values. No LLM
prose anywhere on the site.

Usage: python -m etl.build_site
"""
from __future__ import annotations

import html
import inspect
import json
import re
from datetime import date

import numpy as np
import pandas as pd

from .config import settings
from .features import CausalXGCalibrator, TeamHistory
from .logging_setup import get_logger
from .scorer_probs import BUNDESLIGA_CLUB_MAP, normalize_laliga_team
from .team_names import CANONICAL, TOP5_TEAMS, canonicalize, team_league_map

log = get_logger(__name__)

LEAGUE_NAMES = {"pl": "Premier League", "laliga": "LaLiga",
                "bundesliga": "Bundesliga", "seriea": "Serie A",
                "ligue1": "Ligue 1"}
LEAGUE_ACCENT = {"pl": "#e90052", "laliga": "#ff4b44", "bundesliga": "#d20515",
                 "seriea": "#008fd7", "ligue1": "#00a651"}

# Base path the site is served from. GitHub Pages project sites live under
# /<repo>/, so every internal link and the stylesheet must carry this prefix.
# (Root-absolute "/" links 404 on project pages.)
SITE_BASE = "/goal-difference"


def slug(text: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def esc(text: object) -> str:
    return html.escape(str(text))


def pct(p: float) -> str:
    return f"{100 * p:.0f}%"


def dash(v: object) -> str:
    """Render a stat value, with a dash for missing data."""
    if v is None:
        return "-"
    try:
        if isinstance(v, float) and v != v:  # NaN
            return "-"
    except Exception:
        pass
    return esc(v)


def _fmt(v: object, spec: str) -> str:
    """Format a float stat cleanly, returning '-' when None or NaN."""
    if v is None or pd.isna(v):
        return "-"
    return format(float(v), spec)


def _first_finite(d: dict, *keys: str, default: float | None = None) -> float | None:
    """Return the first non-null finite float found for ``keys`` in ``d``."""
    for k in keys:
        v = d.get(k)
        if v is None or pd.isna(v):
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(fv):
            return fv
    return default


def _pick_team_stat(feats: dict, tf: dict, prefix: str,
                    *keys: str, default: float | None = None) -> tuple[float | None, str | None]:
    """Look up the first finite stat across fixture ``feats`` (prefixed) then
    ``latest_team_features`` dict ``tf`` (unprefixed). Returns (value, key)."""
    for k in keys:
        for container, full_key in ((feats, f"{prefix}{k}"), (tf, k)):
            if not container:
                continue
            v = container.get(full_key)
            if v is None or pd.isna(v):
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fv):
                return fv, k
    return default, None


def _ml_display_name(chosen_ml: str | None) -> str:
    if not chosen_ml:
        return "ML model"
    if chosen_ml == "multinomial_ridge":
        return "Multinomial Ridge"
    if chosen_ml == "ordinal_logit":
        return "Ordinal Logit"
    if chosen_ml == "xgb_poisson":
        return "XGBoost Poisson"
    if chosen_ml.startswith("xgb"):
        return f"XGBoost ({chosen_ml})"
    if chosen_ml.startswith("lgbm"):
        return f"LightGBM ({chosen_ml})"
    return chosen_ml


def prob_bar(ph: float, pd_: float, pa: float, labels: bool = True) -> str:
    total = ph + pd_ + pa
    ph, pd_, pa = ph / total, pd_ / total, pa / total
    inner = ""
    if labels:
        inner = (f'<span class="seg home" style="width:{ph*100:.1f}%">{pct(ph)}</span>'
                 f'<span class="seg draw" style="width:{pd_*100:.1f}%">{pct(pd_)}</span>'
                 f'<span class="seg away" style="width:{pa*100:.1f}%">{pct(pa)}</span>')
    else:
        inner = (f'<span class="seg home" style="width:{ph*100:.1f}%"></span>'
                 f'<span class="seg draw" style="width:{pd_*100:.1f}%"></span>'
                 f'<span class="seg away" style="width:{pa*100:.1f}%"></span>')
    return f'<div class="probbar">{inner}</div>'


def prob_legend(home: str = "Home", away: str = "Away") -> str:
    return ('<div class="legend"><span class="sw home"></span>' + esc(home) +
            ' <span class="sw draw"></span>Draw <span class="sw away"></span>' +
            esc(away) + '</div>')


CSS = """
:root {
  /* Canvas & Base Surface */
  --bg: #090d16;
  --bg-gradient: radial-gradient(circle at 50% 0%, #151d30 0%, #090d16 65%);
  --panel: #0f1626;
  --panel-elevated: #151f34;
  --panel-card: #0f1626;
  --panel-card-hover: #162035;
  --panel-surface: rgba(15, 22, 38, 0.85);
  --line: rgba(255, 255, 255, 0.08);
  --line-subtle: rgba(255, 255, 255, 0.035);
  --line-strong: rgba(255, 255, 255, 0.15);

  /* Typography Hierarchy */
  --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  --font-display: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  --font-mono: 'JetBrains Mono', ui-monospace, 'SF Mono', Menlo, Consolas, monospace;

  /* Restrained Neutral Palette */
  --text: #f8fafc;
  --text-muted: #94a3b8;
  --muted: #64748b;
  --faint: #475569;
  --brand: #f59e0b;
  --brand-glow: rgba(245, 158, 11, 0.2);

  /* Outcome Spectrum */
  --home: #10b981;
  --home-soft: rgba(16, 185, 129, 0.15);
  --draw: #94a3b8;
  --draw-soft: rgba(148, 163, 184, 0.15);
  --away: #f43f5e;
  --away-soft: rgba(244, 63, 94, 0.15);

  --up: #10b981;
  --down: #f43f5e;
  --link: #38bdf8;
  --link-hover: #7dd3fc;

  /* Shapes, Borders & Elevation */
  --radius-sm: 6px;
  --radius-md: 10px;
  --radius-lg: 14px;
  --shadow-sm: 0 1px 3px rgba(0, 0, 0, 0.3);
  --shadow-card: 0 4px 20px -2px rgba(0, 0, 0, 0.45);
  --shadow-card-hover: 0 8px 30px -4px rgba(0, 0, 0, 0.65);
  --transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
}

*, *::before, *::after { box-sizing: border-box; }

body {
  background: var(--bg);
  background-image: var(--bg-gradient);
  background-attachment: fixed;
  color: var(--text);
  margin: 0;
  font-family: var(--font-sans);
  font-size: 14.5px;
  line-height: 1.6;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}

/* Typography */
h1, h2, h3, .cond {
  font-family: var(--font-display);
  letter-spacing: -0.025em;
  margin: 0 0 0.5em;
  font-weight: 700;
  color: var(--text);
}
h1 {
  font-size: 2.25rem;
  letter-spacing: -0.035em;
  line-height: 1.2;
}
h2 {
  font-size: 1.35rem;
  margin-top: 2.2rem;
  padding-bottom: 0.5rem;
  border-bottom: 1px solid var(--line);
  display: flex;
  align-items: center;
  justify-content: space-between;
}
h3 {
  font-size: 1.05rem;
  font-weight: 600;
  color: var(--text-muted);
  letter-spacing: -0.015em;
}
.cond {
  font-size: 0.8rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-weight: 600;
  color: var(--muted);
}

a {
  color: var(--link);
  text-decoration: none;
  transition: var(--transition);
}
a:hover {
  color: var(--link-hover);
  text-decoration: none;
}

.wrap {
  max-width: 1120px;
  margin: 0 auto;
  padding: 0 24px 80px;
}

/* Glassmorphic Header & Navigation */
.topbar {
  border-bottom: 1px solid var(--line);
  background: rgba(9, 13, 22, 0.88);
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  position: sticky;
  top: 0;
  z-index: 50;
  transition: var(--transition);
}
.topbar .wrap {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
  padding-top: 14px;
  padding-bottom: 14px;
}
.brand {
  font-family: var(--font-display);
  font-size: 1.35rem;
  font-weight: 800;
  letter-spacing: -0.03em;
}
.brand-link {
  color: var(--text);
}
.brand-link:hover {
  color: var(--text);
}
.brand b {
  color: var(--brand);
}
.nav {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
  font-size: 0.9rem;
  align-items: center;
}
.nav a, .dropbtn {
  color: var(--text-muted);
  padding: 6px 12px;
  border-radius: var(--radius-sm);
  transition: var(--transition);
  font-weight: 500;
}
.nav a:hover, .dropdown:hover .dropbtn, .dropbtn:focus {
  color: var(--text);
  background: rgba(255, 255, 255, 0.05);
}
.dropdown {
  position: relative;
}
.dropbtn {
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 4px;
  user-select: none;
}
.dropbtn::after {
  content: "▾";
  font-size: 0.75rem;
  opacity: 0.7;
}
.dropdown-content {
  display: none;
  position: absolute;
  top: calc(100% + 8px);
  left: 0;
  background: var(--panel-elevated);
  border: 1px solid var(--line-strong);
  border-radius: var(--radius-md);
  min-width: 200px;
  padding: 6px;
  box-shadow: 0 12px 36px rgba(0, 0, 0, 0.6);
  z-index: 100;
}
.dropdown:hover .dropdown-content,
.dropdown:focus-within .dropdown-content {
  display: block;
}
.dropdown-content a {
  display: block;
  padding: 8px 12px;
  border-radius: var(--radius-sm);
  color: var(--text-muted);
}
.dropdown-content a:hover {
  background: rgba(255, 255, 255, 0.08);
  color: var(--text);
}

/* Meta Pill & Hero Banner */
.meta-strip {
  display: flex;
  align-items: center;
  gap: 12px;
  margin: 18px 0 6px;
}
.pill-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: var(--font-mono);
  font-size: 0.75rem;
  font-weight: 500;
  color: var(--text-muted);
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid var(--line);
  padding: 4px 12px;
  border-radius: 9999px;
}
.hero {
  padding: 28px 0 14px;
}
.hero h1 {
  margin-bottom: 0.4rem;
}
.hero p.lede {
  color: var(--text-muted);
  font-size: 1.08rem;
  max-width: 680px;
  margin: 0 0 14px;
  line-height: 1.6;
}

/* Responsive Grid & Cards */
.grid {
  display: grid;
  gap: 16px;
  margin: 14px 0;
}
.g2 { grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); }
.g3 { grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); }

.card {
  background: var(--panel-card);
  border: 1px solid var(--line);
  border-radius: var(--radius-lg);
  padding: 18px 20px;
  box-shadow: var(--shadow-card);
  transition: var(--transition);
  position: relative;
}
.card:hover {
  border-color: var(--line-strong);
  box-shadow: var(--shadow-card-hover);
}
.card h3 {
  margin-top: 0;
  margin-bottom: 12px;
}
.kpi {
  font-family: var(--font-mono);
  font-size: 1.85rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--text);
  line-height: 1.2;
}
.kpi small {
  font-family: var(--font-sans);
  font-size: 0.85rem;
  color: var(--text-muted);
  font-weight: 500;
  display: block;
  margin-top: 4px;
}

/* Clean Data Tables */
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.92rem;
  margin: 12px 0;
}
th {
  font-family: var(--font-display);
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-muted);
  font-weight: 600;
  font-size: 0.78rem;
  text-align: left;
  padding: 10px 12px;
  border-bottom: 1px solid var(--line-strong);
}
td {
  padding: 9px 12px;
  border-bottom: 1px solid var(--line-subtle);
  color: var(--text);
}
tr:hover td {
  background: rgba(255, 255, 255, 0.025);
}
.num {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  text-align: right;
  white-space: nowrap;
}

/* Tripartite Probability Meter */
.probbar {
  display: flex;
  height: 28px;
  border-radius: var(--radius-sm);
  overflow: hidden;
  background: var(--panel-elevated);
  border: 1px solid var(--line);
  min-width: 140px;
  box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.4);
}
.seg {
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 0.75rem;
  font-family: var(--font-mono);
  font-weight: 700;
  color: #070a10;
  white-space: nowrap;
  overflow: hidden;
  transition: width 0.3s ease;
}
.seg.home { background: var(--home); }
.seg.draw { background: var(--draw); }
.seg.away { background: var(--away); }

.legend {
  display: flex;
  align-items: center;
  gap: 14px;
  font-size: 0.8rem;
  color: var(--text-muted);
  margin-top: 6px;
}
.sw {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 2px;
  margin-right: 4px;
  vertical-align: middle;
}
.sw.home { background: var(--home); }
.sw.draw { background: var(--draw); }
.sw.away { background: var(--away); }

/* Bespoke Progress Track */
.progress-track {
  width: 110px;
  height: 6px;
  background: rgba(255, 255, 255, 0.08);
  border-radius: 9999px;
  overflow: hidden;
  display: inline-block;
  vertical-align: middle;
}
.progress-fill {
  height: 100%;
  border-radius: 9999px;
  background: linear-gradient(90deg, #38bdf8, #818cf8);
  transition: width 0.3s ease;
}

/* Form Badges */
.formline {
  display: flex;
  gap: 6px;
  margin: 6px 0;
}
.badge {
  width: 25px;
  height: 25px;
  border-radius: var(--radius-sm);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-weight: 700;
  font-size: 0.75rem;
  font-family: var(--font-mono);
}
.badge.W {
  background: var(--home-soft);
  color: #34d399;
  border: 1px solid rgba(16, 185, 129, 0.3);
}
.badge.D {
  background: var(--draw-soft);
  color: #cbd5e1;
  border: 1px solid rgba(148, 163, 184, 0.3);
}
.badge.L, .badge.out, .badge.suspended {
  background: var(--away-soft);
  color: #fb7185;
  border: 1px solid rgba(244, 63, 94, 0.3);
}
.badge.doubtful {
  background: rgba(245, 158, 11, 0.14);
  color: #fbbf24;
  border: 1px solid rgba(245, 158, 11, 0.3);
}
.badge.UCL, .badge.UEL {
  background: rgba(56, 189, 248, 0.14);
  color: #7dd3fc;
  border: 1px solid rgba(56, 189, 248, 0.3);
}
.badge.out, .badge.suspended, .badge.doubtful, .badge.UCL, .badge.UEL {
  width: auto;
  height: auto;
  padding: 1px 7px;
  font-size: 0.70rem;
  line-height: 1.45;
  margin: 0 3px;
  vertical-align: middle;
}

/* Head to Head Record */
.h2h-summary {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 12px;
  flex-wrap: wrap;
}
.h2h-pill {
  display: flex;
  align-items: baseline;
  gap: 8px;
  padding: 8px 16px;
  border-radius: var(--radius-sm);
  background: var(--panel-elevated);
  border: 1px solid var(--line);
}
.h2h-pill .count {
  font-family: var(--font-mono);
  font-size: 1.5rem;
  font-weight: 700;
  line-height: 1;
}
.h2h-pill .label {
  font-size: 0.75rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-muted);
}
.h2h-pill.win {
  border-color: rgba(16, 185, 129, 0.4);
  background: var(--home-soft);
}
.h2h-pill.win .count { color: #34d399; }
.h2h-pill.draw {
  border-color: rgba(148, 163, 184, 0.4);
  background: var(--draw-soft);
}
.h2h-pill.draw .count { color: #cbd5e1; }
.h2h-pill.loss {
  border-color: rgba(244, 63, 94, 0.4);
  background: var(--away-soft);
}
.h2h-pill.loss .count { color: #fb7185; }

.h2h-bar {
  display: flex;
  height: 6px;
  border-radius: 999px;
  overflow: hidden;
  background: rgba(255, 255, 255, 0.06);
  margin-bottom: 14px;
}
.h2h-bar-segment.win { background: #10b981; }
.h2h-bar-segment.draw { background: #94a3b8; }
.h2h-bar-segment.loss { background: #f43f5e; }

.h2h-matches {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.h2h-match-row {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 6px 10px;
  border-radius: var(--radius-sm);
  background: rgba(255, 255, 255, 0.02);
  border: 1px solid var(--line);
  font-size: 0.85rem;
}
.h2h-match-row:hover {
  background: rgba(255, 255, 255, 0.04);
}
.h2h-match-date {
  min-width: 82px;
  font-size: 0.78rem;
}
.h2h-match-teams {
  flex: 1;
}

.muted { color: var(--text-muted); }
.faint { color: var(--faint); }
.small { font-size: 0.84rem; }
.mono { font-family: var(--font-mono); }
.positive { color: var(--up); font-weight: 600; }
.negative { color: var(--down); font-weight: 600; }

/* Interactive Segmented Controls */
.tabs, .toggle-row {
  display: inline-flex;
  background: rgba(0, 0, 0, 0.3);
  border: 1px solid var(--line);
  border-radius: var(--radius-md);
  padding: 4px;
  gap: 4px;
  margin: 12px 0 16px;
  flex-wrap: wrap;
}
.tabbtn, .tgl {
  background: transparent;
  border: 1px solid transparent;
  color: var(--text-muted);
  border-radius: var(--radius-sm);
  padding: 6px 14px;
  cursor: pointer;
  font-size: 0.85rem;
  font-family: var(--font-sans);
  font-weight: 500;
  transition: var(--transition);
}
.tabbtn:hover, .tgl:hover {
  color: var(--text);
  background: rgba(255, 255, 255, 0.04);
}
.tabbtn.active, .tgl.active {
  background: var(--panel-elevated);
  border-color: rgba(255, 255, 255, 0.12);
  color: var(--text);
  font-weight: 600;
  box-shadow: var(--shadow-sm);
}

th.sortable {
  cursor: pointer;
  user-select: none;
  transition: color 0.15s ease;
}
th.sortable:hover {
  color: var(--text);
}
th.sortable .arrow {
  font-size: 0.72rem;
  margin-left: 4px;
  color: var(--brand);
}

.limit {
  border: 1px solid var(--line);
  border-left: 3px solid var(--brand);
  border-radius: var(--radius-md);
  padding: 16px 20px;
  color: var(--text-muted);
  font-size: 0.86rem;
  margin-top: 3rem;
  background: rgba(15, 22, 38, 0.6);
  line-height: 1.6;
}
.limit b {
  color: var(--text);
}

.footer {
  border-top: 1px solid var(--line);
  margin-top: 50px;
  padding: 24px 0;
  color: var(--muted);
  font-size: 0.84rem;
}
.fixlink {
  color: var(--text);
  font-weight: 600;
  transition: var(--transition);
}
.fixlink:hover {
  color: var(--link);
}
.scoreline {
  font-family: var(--font-mono);
  font-weight: 700;
  font-size: 0.95rem;
}

@media (max-width: 768px) {
  h1 { font-size: 1.85rem; }
  .wrap { padding: 0 16px 50px; }
  .topbar .wrap { flex-direction: column; align-items: flex-start; gap: 12px; }
  .nav { width: 100%; overflow-x: auto; padding-bottom: 4px; }
  .g2, .g3 { grid-template-columns: 1fr; }
  table { display: block; overflow-x: auto; -webkit-overflow-scrolling: touch; }
}
"""

APP_JS = """
(function () {
  'use strict';

  // ---- Sortable tables: click a <th> to sort by that column (toggle asc/desc).
  function cellValue(td) {
    var t = td.textContent.trim().replace('%', '').replace(/,/g, '');
    var n = parseFloat(t);
    return isNaN(n) ? t.toLowerCase() : n;
  }
  document.querySelectorAll('table.sortable').forEach(function (table) {
    var head = table.querySelector('tr');
    if (!head) return;
    var ths = Array.prototype.slice.call(head.querySelectorAll('th'));
    ths.forEach(function (th, idx) {
      th.classList.add('sortable');
      th.title = 'Sort by this column';
      th.setAttribute('tabindex', '0');
      th.setAttribute('role', 'columnheader');
      th.addEventListener('click', function () { sortBy(table, ths, idx); });
      th.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); sortBy(table, ths, idx); }
      });
    });
  });
  function sortBy(table, ths, idx) {
    var asc = ths[idx].getAttribute('data-dir') !== 'asc';
    var rows = Array.prototype.slice.call(table.querySelectorAll('tr')).slice(1);
    rows.sort(function (a, b) {
      var va = cellValue(a.children[idx] || a.cells[idx] || document.createElement('td'));
      var vb = cellValue(b.children[idx] || b.cells[idx] || document.createElement('td'));
      if (va === vb) return 0;
      if (asc) return va < vb ? -1 : 1;
      return va > vb ? -1 : 1;
    });
    rows.forEach(function (r) { table.appendChild(r); });
    ths.forEach(function (t) {
      t.removeAttribute('data-dir');
      var old = t.querySelector('.arrow');
      if (old) old.remove();
    });
    ths[idx].setAttribute('data-dir', asc ? 'asc' : 'desc');
    var arrow = document.createElement('span');
    arrow.className = 'arrow';
    arrow.textContent = asc ? ' ▲' : ' ▼';
    ths[idx].appendChild(arrow);
  }

  // ---- League tabs: containers holding .league-panel children get a tab bar.
  var LEAGUE_NAMES = {pl: 'Premier League', laliga: 'LaLiga',
    bundesliga: 'Bundesliga', seriea: 'Serie A', ligue1: 'Ligue 1',
    UCL: 'Champions League', UEL: 'Europa League'};
  ['leaderboards', 'backend-rankings', 'europe-tabs'].forEach(function (id) {
    var box = document.getElementById(id);
    if (!box) return;
    var panels = box.querySelectorAll('.league-panel');
    if (!panels.length) return;
    var bar = document.createElement('div');
    bar.className = 'tabs';
    bar.setAttribute('role', 'tablist');
    panels.forEach(function (p, i) {
      var key = p.getAttribute('data-league');
      var b = document.createElement('button');
      b.className = 'tabbtn' + (i === 0 ? ' active' : '');
      b.setAttribute('role', 'tab');
      b.setAttribute('aria-selected', i === 0 ? 'true' : 'false');
      b.textContent = LEAGUE_NAMES[key] || key;
      b.addEventListener('click', function () {
        panels.forEach(function (q) { q.hidden = q !== p; });
        bar.querySelectorAll('.tabbtn').forEach(function (x) {
          x.classList.remove('active');
          x.setAttribute('aria-selected', 'false');
        });
        b.classList.add('active');
        b.setAttribute('aria-selected', 'true');
      });
      bar.appendChild(b);
      p.hidden = i !== 0;
    });
    box.insertBefore(bar, box.firstChild);
  });

  // ---- Fixture probability views: Poisson / ML / Ensemble toggle.
  var pv = document.getElementById('probviews');
  if (pv) {
    var views = pv.querySelectorAll('.probview');
    if (views.length > 1) {
      var row = document.createElement('div');
      row.className = 'toggle-row';
      row.setAttribute('role', 'tablist');
      var labels = {poisson: 'Poisson', ml: 'ML model', ensemble: 'Ensemble'};
      views.forEach(function (v) {
        var key = v.getAttribute('data-view');
        var b = document.createElement('button');
        b.className = 'tgl' + (key === 'ensemble' ? ' active' : '');
        b.setAttribute('role', 'tab');
        b.setAttribute('aria-selected', key === 'ensemble' ? 'true' : 'false');
        b.textContent = labels[key] || key;
        b.addEventListener('click', function () {
          views.forEach(function (w) { w.hidden = w !== v; });
          row.querySelectorAll('.tgl').forEach(function (x) {
            x.classList.remove('active');
            x.setAttribute('aria-selected', 'false');
          });
          b.classList.add('active');
          b.setAttribute('aria-selected', 'true');
        });
        row.appendChild(b);
        v.hidden = key !== 'ensemble';
      });
      pv.insertBefore(row, pv.firstChild);
    }
  }

  // ---- Team pages: Season vs Last-5 toggle for the attack/defense card.
  document.querySelectorAll('.stat-toggle').forEach(function (card) {
    var cells = card.querySelectorAll('[data-stat]');
    if (!cells.length) return;
    var row = document.createElement('div');
    row.className = 'toggle-row';
    [['season', 'Season'], ['last5', 'Last 5']].forEach(function (pair, i) {
      var key = pair[0], label = pair[1];
      var b = document.createElement('button');
      b.className = 'tgl' + (i === 0 ? ' active' : '');
      b.textContent = label;
      b.addEventListener('click', function () {
        cells.forEach(function (c) { c.hidden = c.getAttribute('data-stat') !== key; });
        row.querySelectorAll('.tgl').forEach(function (x) { x.classList.remove('active'); });
        b.classList.add('active');
      });
      row.appendChild(b);
    });
    card.insertBefore(row, card.firstChild);
    cells.forEach(function (c) { c.hidden = c.getAttribute('data-stat') !== 'season'; });
  });

  // ---- Home page likely-scorers: league filter.
  var sc = document.getElementById('scorers');
  if (sc) {
    var tbodyRows = sc.querySelectorAll('tr[data-league]');
    var seen = {};
    tbodyRows.forEach(function (r) { seen[r.getAttribute('data-league')] = true; });
    var leagues = Object.keys(seen);
    if (leagues.length > 1) {
      var bar = document.createElement('div');
      bar.className = 'tabs';
      function addFilter(key, label) {
        var b = document.createElement('button');
        b.className = 'tabbtn' + (key === 'all' ? ' active' : '');
        b.textContent = label;
        b.addEventListener('click', function () {
          tbodyRows.forEach(function (r) {
            r.hidden = key !== 'all' && r.getAttribute('data-league') !== key;
          });
          bar.querySelectorAll('.tabbtn').forEach(function (x) { x.classList.remove('active'); });
          b.classList.add('active');
        });
        bar.appendChild(b);
      }
      addFilter('all', 'All leagues');
      leagues.forEach(function (l) { addFilter(l, LEAGUE_NAMES[l] || l); });
      var scHeading = sc.querySelector('h2');
      sc.insertBefore(bar, scHeading ? scHeading.nextSibling : sc.firstChild);
    }
  }
})();
"""


def page_shell(title: str, body: str, league: str | None = None,
               updated: str = "") -> str:
    league_links = "".join(
        f'<a href="{SITE_BASE}/leagues/{s}/">{LEAGUE_NAMES[s]}</a>'
        for s in settings.league_order)
    nav = ('<a href="{BASE}/">Home</a>'
           '<div class="dropdown"><span class="dropbtn" tabindex="0">Leagues</span>'
           f'<div class="dropdown-content">{league_links}</div></div>'
           '<a href="{BASE}/europe.html">Europe</a>'
           '<a href="{BASE}/track-record.html">Track record</a>'
           '<a href="{BASE}/methodology.html">Methodology</a>'
           '<a href="{BASE}/model-insights.html">Model insights</a>')
    accent = LEAGUE_ACCENT.get(league or "", "#f59e0b")
    nav = nav.replace("{BASE}", SITE_BASE)
    body = body.replace("{BASE}", SITE_BASE)
    league_style = f"<style>:root {{ --league-accent: {accent}; }}</style>" if league else ""
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)} | Goal Difference</title>
<link rel="stylesheet" href="{SITE_BASE}/style.css">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap" rel="stylesheet">
{league_style}
</head><body>
<div class="topbar"><div class="wrap">
<div class="brand"><a href="{SITE_BASE}/" class="brand-link">Goal <b>Difference</b></a></div>
<nav class="nav">{nav}</nav></div></div>
<div class="wrap"><div class="meta-strip"><span class="pill-badge">Model update {esc(updated)}</span></div>{body}
<div class="limit"><b>Honest limits.</b> Probabilities are model outputs, not
betting advice. Domestic results span 2015/16-2026/27 (CSVs, FPL API, ESPN);
Champions League and Europa League coverage is filtered strictly to Top-5
league clubs. Player squad stats combine FPL (PL), official backends, and
ESPN team rosters/boxscores. Injury and suspension news aggregates FPL (PL),
SportsGambler, and Transfermarkt across all 5 leagues (unofficial feeds with no
SLA).</div>
<div class="footer">Goal Difference &middot; weekly model-driven matchday
analysis for Europe's top 5 leagues &middot; Dixon-Coles + odds-free ML
models, refit weekly &middot; updated {esc(updated)} &middot;
<a href="{SITE_BASE}/methodology.html">How the models work</a></div>
</div><script src="{SITE_BASE}/app.js" defer></script></body></html>"""


LIMITS_NOTE = ("Sources: 2015/16-2026/27 CSVs, FPL API, ESPN scoreboards & "
               "rosters (incl. Top-5 UCL/UEL), official league backends, and "
               "SportsGambler/Transfermarkt availability feeds.")


# ---------------------------------------------------------------- data access
class LeagueData:
    """All loaded artifacts for one league."""

    def __init__(self, league: str):
        self.league = league
        d = settings.data_dir
        self.fixtures = pd.read_csv(d / f"fixtures_{league}.csv",
                                    dtype={"season": str})
        self.features = pd.read_csv(d / f"features_{league}.csv")
        self.h2h = json.loads((d / f"h2h_{league}.json").read_text())
        self.odds = pd.read_csv(d / f"odds_{league}.csv") \
            if (d / f"odds_{league}.csv").exists() else pd.DataFrame()
        self.leverage = pd.read_csv(d / f"match_leverage_{league}.csv") \
            if (d / f"match_leverage_{league}.csv").exists() else pd.DataFrame()
        self.params = json.loads((d / f"params_{league}.json").read_text()) \
            if (d / f"params_{league}.json").exists() else {}
        self.team_news = json.loads((d / f"team_news_{league}.json").read_text()) \
            if (d / f"team_news_{league}.json").exists() else {}
        self.finished = self.fixtures[self.fixtures.status == "finished"].copy()
        self.upcoming = self.fixtures[self.fixtures.status == "scheduled"].copy()
        self.upcoming = self.upcoming.sort_values("date").reset_index(drop=True)

        euro_path = d / "european_fixtures.jsonl"
        self.euro: dict[str, list[dict]] = {}
        if euro_path.exists():
            for line in euro_path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    fx = json.loads(line)
                    for side, gf_k, ga_k in (("home", "home_goals", "away_goals"),
                                             ("away", "away_goals", "home_goals")):
                        gf_val = fx.get(gf_k)
                        ga_val = fx.get(ga_k)
                        self.euro.setdefault(fx[side], []).append({
                            "date": str(fx.get("date", ""))[:10],
                            "competition": fx.get("competition", "Europe"),
                            "opp": fx["away" if side == "home" else "home"],
                            "venue": "vs" if side == "home" else "at",
                            "status": fx.get("status", "finished"),
                            "gf": int(gf_val) if gf_val is not None and pd.notna(gf_val) else None,
                            "ga": int(ga_val) if ga_val is not None and pd.notna(ga_val) else None,
                        })
                except Exception:
                    continue
            for v in self.euro.values():
                v.sort(key=lambda x: x["date"])

    def prev_match_info(self, team: str, before_date: str) -> tuple[int, int, str]:
        """Returns (rest_days, turnaround_days, description) for team before before_date."""
        candidates = []
        df = self.fixtures
        past = df[((df["home"] == team) | (df["away"] == team)) & (df["date"] < before_date)]
        if not past.empty:
            m = past.sort_values("date").iloc[-1]
            opp = m["away"] if m["home"] == team else m["home"]
            ven = "vs" if m["home"] == team else "at"
            if m["status"] == "finished" and pd.notna(m.get("home_goals")):
                hg, ag = int(m["home_goals"]), int(m["away_goals"])
                my_g, opp_g = (hg, ag) if m["home"] == team else (ag, hg)
                res = "W" if my_g > opp_g else ("D" if my_g == opp_g else "L")
                desc = f"{ven} {opp} ({res} {my_g}&ndash;{opp_g})"
            else:
                desc = f"{ven} {opp} (sched)"
            candidates.append((str(m["date"])[:10], desc))

        for em in self.euro.get(team, []):
            ed = str(em.get("date", ""))[:10]
            if ed and ed < before_date:
                gf, ga = em.get("gf"), em.get("ga")
                comp = em.get("competition", "Europe")
                opp = em.get("opp")
                ven = em.get("venue", "vs")
                if gf is not None and ga is not None:
                    res = "W" if gf > ga else ("D" if gf == ga else "L")
                    candidates.append((ed, f"{comp} {ven} {opp} ({res} {gf}&ndash;{ga})"))
                else:
                    candidates.append((ed, f"{comp} {ven} {opp} (sched)"))

        if not candidates:
            return 6, 7, "season opener"

        candidates.sort(key=lambda x: x[0])
        last_date_str, desc = candidates[-1]
        turnaround = (date.fromisoformat(before_date) - date.fromisoformat(last_date_str)).days
        if turnaround > 30:
            return 13, 14, f"summer break ({last_date_str})"
        rest_days = max(0, turnaround - 1)
        return rest_days, turnaround, f"{last_date_str} {desc}"

    def table(self) -> pd.DataFrame:
        """Live-season league table."""
        fin = self.finished[self.finished.season == settings.live_season]
        live_fx = self.fixtures[self.fixtures.season == settings.live_season]
        all_teams = sorted(set(live_fx.home) | set(live_fx.away)) if not live_fx.empty else sorted(set(fin.home) | set(fin.away))
        rows = []
        for team in all_teams:
            h = fin[fin.home == team]
            a = fin[fin.away == team]
            w = int((h.home_goals > h.away_goals).sum()
                    + (a.away_goals > a.home_goals).sum())
            dr = int((h.home_goals == h.away_goals).sum()
                     + (a.away_goals == a.home_goals).sum())
            l = len(h) + len(a) - w - dr
            gf = int(h.home_goals.sum() + a.away_goals.sum())
            ga = int(h.away_goals.sum() + a.home_goals.sum())
            rows.append({"team": team, "p": len(h) + len(a), "w": w, "d": dr,
                         "l": l, "gf": gf, "ga": ga, "gd": gf - ga,
                         "pts": 3 * w + dr})
        t = pd.DataFrame(rows).sort_values(["pts", "gd", "gf"],
                                           ascending=False).reset_index(drop=True)
        t.index = t.index + 1
        return t

    def last5(self, team: str) -> pd.DataFrame:
        m = self.finished[(self.finished.home == team) |
                          (self.finished.away == team)]
        return m.sort_values("date", ascending=False).head(5)

    def latest_team_features(self, team: str) -> dict:
        """Up-to-date TeamHistory features across all finished fixtures."""
        if not hasattr(self, "_team_states"):
            histories: dict[str, TeamHistory] = {}
            xg_cal = CausalXGCalibrator()
            num = lambda v: None if pd.isna(v) else float(v)
            accepts_season = "season" in inspect.signature(TeamHistory.add).parameters
            for _, r in self.finished.sort_values("date").iterrows():
                datestr = str(r["date"])[:10]
                hg, ag = int(r["home_goals"]), int(r["away_goals"])
                hs_v, as_v = num(r.get("hs")), num(r.get("as_"))
                hst_v, ast_v = num(r.get("hst")), num(r.get("ast"))
                hc_v, ac_v = num(r.get("hc")), num(r.get("ac"))
                h_xgp = xg_cal.predict(hs_v, hst_v, hc_v, is_home=True)
                a_xgp = xg_cal.predict(as_v, ast_v, ac_v, is_home=False)
                h_stats = {
                    "shots": hs_v, "shots_conc": as_v,
                    "sot": hst_v, "corners": hc_v,
                    "corners_conc": ac_v, "real_xg": num(r.get("hxg")),
                    "fouls": num(r.get("hf")),
                    "cards": (num(r.get("hy")) or 0.0) + (num(r.get("hr")) or 0.0) * 2.0
                    if pd.notna(r.get("hy")) or pd.notna(r.get("hr")) else None,
                    **({"xg_proxy": h_xgp} if h_xgp is not None else {}),
                    **({"xga_proxy": a_xgp} if a_xgp is not None else {}),
                }
                a_stats = {
                    "shots": as_v, "shots_conc": hs_v,
                    "sot": ast_v, "corners": ac_v,
                    "corners_conc": hc_v, "real_xg": num(r.get("axg")),
                    "fouls": num(r.get("af")),
                    "cards": (num(r.get("ay")) or 0.0) + (num(r.get("ar")) or 0.0) * 2.0
                    if pd.notna(r.get("ay")) or pd.notna(r.get("ar")) else None,
                    **({"xg_proxy": a_xgp} if a_xgp is not None else {}),
                    **({"xga_proxy": h_xgp} if h_xgp is not None else {}),
                }
                extra = (
                    {"season": str(r["season"])}
                    if accepts_season and pd.notna(r.get("season")) and str(r.get("season")).strip()
                    else {}
                )
                histories.setdefault(r["home"], TeamHistory()).add(
                    datestr, "H", hg, ag, h_stats, r["away"], **extra)
                histories.setdefault(r["away"], TeamHistory()).add(
                    datestr, "A", ag, hg, a_stats, r["home"], **extra)
                xg_cal.update(hs_v, hst_v, hc_v, is_home=True, goals=hg)
                xg_cal.update(as_v, ast_v, ac_v, is_home=False, goals=ag)
            self._team_states = {t: h.features() for t, h in histories.items()}
        return dict(self._team_states.get(team, {}))


def load_predictions(league: str, pred_df: pd.DataFrame | None = None) -> pd.DataFrame:
    from .fit import predict_upcoming
    try:
        return predict_upcoming(league, pred_df=pred_df)
    except Exception as exc:
        log.warning("predictions_failed", league=league, error=str(exc)[:160])
        return pd.DataFrame()


def form_badges(last5: pd.DataFrame, team: str) -> str:
    out = []
    for _, r in last5.sort_values("date").iterrows():
        if r.home_goals == r.away_goals:
            out.append('<span class="badge D">D</span>')
        elif (r.home == team and r.home_goals > r.away_goals) or \
             (r.away == team and r.away_goals > r.home_goals):
            out.append('<span class="badge W">W</span>')
        else:
            out.append('<span class="badge L">L</span>')
    return '<div class="formline">' + "".join(out) + "</div>"


def last5_scores(last5: pd.DataFrame, team: str) -> str:
    rows = []
    for _, r in last5.sort_values("date", ascending=False).iterrows():
        if r.home == team:
            txt = f"{r.away} (H) {int(r.home_goals)}-{int(r.away_goals)}"
        else:
            txt = f"{r.home} (A) {int(r.away_goals)}-{int(r.home_goals)}"
        rows.append(f'<div class="small muted"><span class="mono faint">{r.date}</span> '
                    f'{esc(txt)}</div>')
    return "".join(rows) or '<div class="muted small">No games yet.</div>'


def momentum_word(m: float) -> tuple[str, str]:
    if m > 0.3:
        return "improving", "positive"
    if m < -0.3:
        return "fading", "negative"
    return "steady", "muted"


def _official_player_rows(league: str, data: dict) -> list[dict]:
    """Normalize official backend player payloads for tables across all 4 leagues."""
    if league == "laliga":
        ps = list(data.get("players", []))
        ps.sort(key=lambda p: (-(p.get("goals") or 0), -(p.get("appearances") or 0)))
        return [{
            "name": p.get("nickname") or p.get("name"),
            "team": normalize_laliga_team(p.get("team")) or p.get("team"),
            "goals": p.get("goals"),
            "assists": p.get("assists"),
            "apps_or_min": p.get("appearances", p.get("minutes")),
            "minutes": p.get("minutes") or 0,
        } for p in ps]
    if league == "bundesliga":
        agg: dict[str, dict] = {}
        for e in data.get("goals", []):
            a = agg.setdefault(e["player"], {"goals": 0, "assists": 0, "club_id": e.get("club_id")})
            a["goals"] = e.get("value") or 0
        for e in data.get("assists", []):
            a = agg.setdefault(e["player"], {"goals": 0, "assists": 0, "club_id": e.get("club_id")})
            a["assists"] = e.get("value") or 0
        ps = sorted(agg.items(), key=lambda kv: (-(kv[1]["goals"] + kv[1]["assists"]), -kv[1]["goals"]))
        return [{
            "name": name,
            "team": BUNDESLIGA_CLUB_MAP.get(a["club_id"]),
            "goals": a["goals"],
            "assists": a["assists"],
            "apps_or_min": None,
            "minutes": 0,
        } for name, a in ps]
    if league == "seriea":
        ps = list(data.get("players", []))
        ps.sort(key=lambda p: (-((p.get("goals") or 0) + (p.get("assists") or 0)), -(p.get("minutes") or 0)))
        rows = []
        for p in ps:
            team = canonicalize(p.get("team") or "", "seriea", source="any")
            if team not in CANONICAL["seriea"]:
                team = p.get("team_short") or p.get("team")
            rows.append({
                "name": p.get("name"),
                "team": team,
                "goals": p.get("goals"),
                "assists": p.get("assists"),
                "apps_or_min": p.get("appearances", p.get("minutes")),
                "minutes": p.get("minutes") or 0,
            })
        return rows
    if league == "ligue1":
        agg = {}
        for e in data.get("scorers", []) + data.get("assists", []):
            a = agg.setdefault(e["player"], {"goals": 0, "assists": 0, "minutes": 0, "club": e.get("club")})
            a["goals"] = max(a["goals"], e.get("goals") or 0)
            a["assists"] = max(a["assists"], e.get("assists") or 0)
            a["minutes"] = max(a["minutes"], e.get("minutes") or 0)
        ps = sorted(agg.items(), key=lambda kv: (-(kv[1]["goals"] + kv[1]["assists"]), -kv[1]["goals"], kv[1]["minutes"]))
        return [{
            "name": name,
            "team": a["club"],
            "goals": a["goals"],
            "assists": a["assists"],
            "apps_or_min": a["minutes"],
            "minutes": a["minutes"],
        } for name, a in ps]
    return []


# ------------------------------------------------- 8.1 player leaderboards
def _leaderboard_rows(league: str) -> tuple[list[dict], str, str]:
    """Top-10 rows for a league: (rows, stat label, note).

    Each row: name, team (canonical name or None), stat, goals, assists.
    PL ranks by FPL form; other leagues by goal involvements, tiebreak fewer
    minutes. Only 90+ minute players qualify (except Bundesliga, whose feed
    publishes no minutes).
    """
    d = settings.data_dir
    if league == "pl":
        p = d / "players_pl.json"
        if not p.exists():
            return [], "", ""
        pl = json.loads(p.read_text())
        ps = [p for p in pl.get("players", []) if (p.get("minutes") or 0) >= 90]
        ps.sort(key=lambda p: float(p.get("form") or 0), reverse=True)
        rows = [{"name": p.get("name"), "team": p.get("team"),
                 "stat": float(p.get("form") or 0), "goals": p.get("goals"),
                 "assists": p.get("assists")} for p in ps[:10]]
        return rows, "Form", "Ranked by FPL form (last 30 days)."
    if league == "laliga":
        p = d / "player_rankings_official_laliga.json"
        if not p.exists():
            return [], "", ""
        data = json.loads(p.read_text())
        ps = [p for p in data.get("players", []) if (p.get("minutes") or 0) >= 90]
        for p in ps:
            p["_inv"] = (p.get("goals") or 0) + (p.get("assists") or 0)
        ps.sort(key=lambda p: (-p["_inv"], p.get("minutes") or 0))
        rows = [{"name": p.get("nickname") or p.get("name"),
                 "team": normalize_laliga_team(p.get("team")),
                 "stat": p["_inv"], "goals": p.get("goals"),
                 "assists": p.get("assists")} for p in ps[:10]]
        return (rows, "G+A",
                "Goal involvements. The feed publishes no assists data, so this is goals.")
    if league == "bundesliga":
        p = d / "player_rankings_official_bundesliga.json"
        if not p.exists():
            return [], "", ""
        data = json.loads(p.read_text())
        agg: dict[str, dict] = {}
        for e in data.get("goals", []):
            a = agg.setdefault(e["player"],
                               {"goals": 0, "assists": 0, "club_id": e.get("club_id")})
            a["goals"] = e.get("value") or 0
        for e in data.get("assists", []):
            a = agg.setdefault(e["player"],
                               {"goals": 0, "assists": 0, "club_id": e.get("club_id")})
            a["assists"] = e.get("value") or 0
        ps = sorted(agg.items(), key=lambda kv: (-(kv[1]["goals"] + kv[1]["assists"]),
                                                 -kv[1]["goals"]))
        rows = [{"name": name, "team": BUNDESLIGA_CLUB_MAP.get(a["club_id"]),
                 "stat": a["goals"] + a["assists"], "goals": a["goals"],
                 "assists": a["assists"]} for name, a in ps[:10]]
        return (rows, "G+A",
                "Goal involvements. The feed publishes no minutes, so no 90-minute filter applies.")
    if league == "seriea":
        p = d / "player_rankings_official_seriea.json"
        if not p.exists():
            return [], "", ""
        data = json.loads(p.read_text())
        ps = [p for p in data.get("players", []) if (p.get("minutes") or 0) >= 90]
        for p in ps:
            p["_inv"] = (p.get("goals") or 0) + (p.get("assists") or 0)
        ps.sort(key=lambda p: (-p["_inv"], p.get("minutes") or 0))
        rows = []
        for p in ps[:10]:
            team = canonicalize(p.get("team") or "", "seriea", source="any")
            if team not in CANONICAL["seriea"]:
                team = p.get("team_short")
            rows.append({"name": p.get("name"), "team": team, "stat": p["_inv"],
                         "goals": p.get("goals"), "assists": p.get("assists")})
        return rows, "G+A", "Goal involvements, tiebreak fewer minutes."
    if league == "ligue1":
        p = d / "player_rankings_official_ligue1.json"
        if not p.exists():
            return [], "", ""
        data = json.loads(p.read_text())
        agg = {}
        for e in data.get("scorers", []) + data.get("assists", []):
            a = agg.setdefault(e["player"], {"goals": 0, "assists": 0,
                                             "minutes": 0, "club": e.get("club")})
            a["goals"] = max(a["goals"], e.get("goals") or 0)
            a["assists"] = max(a["assists"], e.get("assists") or 0)
            a["minutes"] = max(a["minutes"], e.get("minutes") or 0)
        ps = [(n, a) for n, a in agg.items() if (a["minutes"] or 0) >= 90]
        ps.sort(key=lambda kv: (-(kv[1]["goals"] + kv[1]["assists"]),
                                kv[1]["minutes"]))
        rows = [{"name": n, "team": a["club"],
                 "stat": a["goals"] + a["assists"], "goals": a["goals"],
                 "assists": a["assists"]} for n, a in ps[:10]]
        return rows, "G+A", "Goal involvements, tiebreak fewer minutes."
    return [], "", ""


def _leaderboards_html() -> str:
    parts = ['<h2>Leaderboards</h2><p class="small muted">Top 10 per league, '
             'current season only. Premier League ranked by FPL form; other '
             'leagues by goal involvements. 90+ minutes to qualify. '
             'Click a column header to sort.</p><div id="leaderboards">']
    for league in settings.league_order:
        rows, label, note = _leaderboard_rows(league)
        if not rows:
            continue
        trs = []
        for i, r in enumerate(rows, 1):
            team = r["team"]
            if team:
                tcell = (f'<a href="{SITE_BASE}/leagues/{league}/teams/'
                         f'{slug(team)}.html">{esc(team)}</a>')
            else:
                tcell = '<span class="faint">-</span>'
            stat = r["stat"]
            stat_txt = f"{stat:.1f}" if isinstance(stat, float) else str(stat)
            trs.append(
                f"<tr><td class='num'>{i}</td><td>{esc(r['name'])}</td>"
                f"<td>{tcell}</td><td class='num'><b>{stat_txt}</b></td>"
                f"<td class='num'>{dash(r['goals'])}</td>"
                f"<td class='num'>{dash(r['assists'])}</td></tr>")
        parts.append(
            f'<div class="league-panel" data-league="{league}">'
            f"<h3>{LEAGUE_NAMES[league]} &mdash; top 10</h3>"
            f"<p class='small faint' style='margin-top:-.5em'>{esc(note)}</p>"
            f"<table class='sortable'><tr><th class='num'>#</th><th>Player</th><th>Team</th>"
            f"<th class='num'>{esc(label)}</th><th class='num'>G</th>"
            f"<th class='num'>A</th></tr>{''.join(trs)}</table></div>")
    parts.append("</div>")
    return "".join(parts)


# ------------------------------------------------- 8.2 likely scorers
_scorers_cache: pd.DataFrame | None = None


def _load_scorers() -> pd.DataFrame:
    """Cached scorer probabilities for per-fixture 'players to watch'."""
    global _scorers_cache
    if _scorers_cache is None:
        p = settings.data_dir / "scorer_probs.csv"
        _scorers_cache = pd.read_csv(p) if p.exists() else pd.DataFrame()
    return _scorers_cache


def watch_html(fixture_id: str, n: int = 3,
               scorers: pd.DataFrame | None = None) -> str:
    """'Players to watch' line for a fixture card, from scorer probabilities."""
    sc = _load_scorers() if scorers is None else scorers
    if sc.empty:
        return ""
    top = sc[sc.fixture_id == fixture_id].sort_values("prob", ascending=False).head(n)
    if top.empty:
        return ""
    items = ", ".join(f"{esc(r.player)} <span class='muted'>{r.prob:.0%}</span>"
                      for _, r in top.iterrows())
    return (f"<div class='small' style='margin-top:6px'>"
            f"<span class='muted'>Players to watch:</span> {items}</div>")


def scorers_section(scorers: pd.DataFrame) -> str:
    """Top-15 'Likely scorers this week' table with model inputs shown."""
    if scorers is None or scorers.empty:
        return ""
    top = scorers.sort_values("prob", ascending=False).head(15)
    trs = []
    for _, r in top.iterrows():
        league = str(r.fixture_id).split("-")[0]
        tcell = (f'<a href="{SITE_BASE}/leagues/{league}/teams/{slug(r.team)}.html">'
                 f'{esc(r.team)}</a>')
        fcell = (f'<a class="fixlink" href="{SITE_BASE}/leagues/{league}/fixtures/'
                 f'{r.fixture_id}.html">{esc(r.home)} v {esc(r.away)}</a>')
        trs.append(
            f"<tr data-league='{esc(league)}'><td>{esc(r.player)}</td><td>{tcell}</td><td>{fcell}</td>"
            f"<td class='num'><b>{r.prob:.0%}</b></td>"
            f"<td class='num'>{r.per90:.2f}</td>"
            f"<td class='num'>{r.x_minutes:.0f}</td>"
            f"<td class='num'>{r.team_xg:.2f}</td></tr>")
    return ("""<div id="scorers"><h2>Likely scorers this week</h2>
<p class="small muted">Anytime-scorer probability = 1 - exp(-X), where X comes from
the player's shrunk goals-per-90, expected minutes, and the team's model xG for the
fixture. Covers all 5 leagues (Bundesliga via ESPN squad rosters) and excludes
confirmed unavailable players from team news. Model estimates, not betting advice.</p>
<table class="sortable"><tr><th>Player</th><th>Team</th><th>Fixture</th><th class="num">Prob</th>
<th class="num">Per 90</th><th class="num">xMin</th><th class="num">Team xG</th></tr>"""
            + "".join(trs) + "</table></div>")


# ------------------------------------------------- 8.3 team depth
_depth_cache: dict[str, dict[str, dict]] = {}


def _trend_arrow(l5: float, season: float,
                 lower_is_better: bool = False) -> tuple[str, str]:
    if abs(l5 - season) < 0.005:
        return "\u2192", "muted"
    up = l5 > season
    good = (not up) if lower_is_better else up
    return ("\u2191" if up else "\u2193"), ("positive" if good else "negative")


def team_depth_data(ld: LeagueData) -> dict[str, dict]:
    """Per-team depth numbers for the live season (cached per league).

    Opposition-adjusted PPG reweights each finished game by the opponent's
    final-season PPG (proxy for opponent strength at the time, which is not
    stored). Expected points come from the fitted ensemble's pre-match 1X2 on
    finished fixtures (in-sample): the prediction ledgers hold no scored rows
    yet, so there is nothing to join against.
    """
    if ld.league in _depth_cache:
        return _depth_cache[ld.league]
    out: dict[str, dict] = {}
    live = ld.finished[ld.finished.season == settings.live_season]
    if not live.empty:
        table = ld.table()
        ppg = {t: (pts / max(p, 1)) for t, pts, p in
               zip(table.team, table.pts, table.p)}
        league_mean = sum(ppg.values()) / max(len(ppg), 1)
        for team in sorted(set(live.home) | set(live.away)):
            games = live[(live.home == team) | (live.away == team)]
            pts = 0.0
            wpts = 0.0
            wsum = 0.0
            for _, r in games.iterrows():
                is_home = r.home == team
                hg, ag = r.home_goals, r.away_goals
                if hg == ag:
                    p = 1
                elif (hg > ag and is_home) or (ag > hg and not is_home):
                    p = 3
                else:
                    p = 0
                opp = r.away if is_home else r.home
                w = ppg.get(opp, league_mean) / league_mean if league_mean else 1.0
                pts += p
                wpts += p * w
                wsum += w
            n = len(games)
            out[team] = {"played": n, "raw_ppg": pts / n,
                         "adj_ppg": wpts / wsum if wsum else 0.0,
                         "actual_pts": int(pts)}
        try:
            from .fit import blend_ensemble, load_models
            poisson_model, ml_model, feature_cols, params = load_models(ld.league)
            feats = ld.features[ld.features["season"].astype(str)
                                == str(settings.live_season)]
            feats = feats.drop_duplicates("fixture_id", keep="last")
            if not feats.empty:
                p_dc = np.asarray(
                    poisson_model.predict_proba_df(feats, feature_cols))
                p_ml = np.asarray(ml_model.predict_proba(feats[feature_cols]))
                calibrator = (params or {}).get("log_pool")
                if calibrator is None:
                    ew = (params or {}).get("ensemble_weights") or {}
                    if isinstance(ew, dict) and ew.get("method") == "log_pool":
                        calibrator = ew
                try:
                    p_ens = blend_ensemble(p_dc, p_ml, calibrator=calibrator)
                except TypeError:
                    p_ens = blend_ensemble(p_dc, p_ml)
                home_exp_acc: dict[str, float] = {}
                away_exp_acc: dict[str, float] = {}
                for (_, r), probs in zip(feats.iterrows(), p_ens):
                    pa, pd_, ph = float(probs[0]), float(probs[1]), float(probs[2])
                    home_exp_acc[r.home] = home_exp_acc.get(r.home, 0.0) + (3.0 * ph + pd_)
                    away_exp_acc[r.away] = away_exp_acc.get(r.away, 0.0) + (3.0 * pa + pd_)
                for team in set(home_exp_acc) | set(away_exp_acc):
                    tot_exp = home_exp_acc.get(team, 0.0) + away_exp_acc.get(team, 0.0)
                    out.setdefault(team, {})["exp_pts"] = round(tot_exp, 1)
        except Exception as exc:  # noqa: BLE001 - depth blocks degrade gracefully
            log.warning("depth_expected_points_failed", league=ld.league,
                        error=str(exc)[:160])
    _depth_cache[ld.league] = out
    return out


def _depth_html(team: str, f: dict, dd: dict) -> str:
    """The three 8.3 depth blocks for a team page. Empty when no data."""
    if not dd.get("played"):
        return ""
    raw, adj = dd["raw_ppg"], dd["adj_ppg"]
    if adj < raw - 0.05:
        sched = "softer schedule so far"
    elif adj > raw + 0.05:
        sched = "tougher schedule so far"
    else:
        sched = "schedule about average"
    actual, exp = dd["actual_pts"], dd.get("exp_pts")
    if exp is not None:
        diff = actual - exp
        cls = "positive" if diff > 0.5 else ("negative" if diff < -0.5 else "muted")
        exp_rows = (f"<tr><td class='muted'>Actual points</td>"
                    f"<td class='num'><b>{actual}</b></td></tr>"
                    f"<tr><td class='muted'>Expected points</td>"
                    f"<td class='num'>{exp:.1f}</td></tr>"
                    f"<tr><td class='muted'>Diff</td>"
                    f"<td class='num'><span class='{cls}'>{diff:+.1f}</span></td></tr>")
    else:
        exp_rows = (f"<tr><td class='muted'>Actual points</td>"
                    f"<td class='num'><b>{actual}</b></td></tr>")
    gf = _first_finite(f, "gf_eb", "gf_pg", default=0.0) or 0.0
    gf5 = _first_finite(f, "gf_pg_l5", default=0.0) or 0.0
    ga = _first_finite(f, "ga_eb", "ga_pg", default=0.0) or 0.0
    ga5 = _first_finite(f, "ga_pg_l5", default=0.0) or 0.0
    a_arrow, a_cls = _trend_arrow(gf5, gf)
    d_arrow, d_cls = _trend_arrow(ga5, ga, lower_is_better=True)
    return f"""<h2>Depth check</h2><div class="grid g3">
<div class="card"><h3>Opposition-adjusted form</h3><table class="small">
<tr><td class="muted">Raw PPG</td><td class="num">{raw:.2f}</td></tr>
<tr><td class="muted">Adjusted PPG</td><td class="num"><b>{adj:.2f}</b></td></tr>
</table><p class="small faint" style="margin-bottom:0">Each game reweighted by
opponent strength (final PPG as proxy): {sched}.</p></div>
<div class="card"><h3>Expected points</h3><table class="small">{exp_rows}</table>
<p class="small faint" style="margin-bottom:0">Expected points from the fitted
ensemble's pre-match 1X2 (in-sample).</p></div>
<div class="card"><h3>Attack / defense trend</h3><table class="small">
<tr><td class="muted">Scored / game</td><td class="num">{gf:.2f}</td>
<td class="muted">last-5</td><td class="num">{gf5:.2f}
<span class="{a_cls}">{a_arrow}</span></td></tr>
<tr><td class="muted">Conceded / game</td><td class="num">{ga:.2f}</td>
<td class="muted">last-5</td><td class="num">{ga5:.2f}
<span class="{d_cls}">{d_arrow}</span></td></tr>
</table><p class="small faint" style="margin-bottom:0">Arrow compares the last 5
games to the season rate.</p></div>
</div>"""


# ---------------------------------------------------------------- index page
def build_index(datas: dict[str, LeagueData],
                preds: dict[str, pd.DataFrame],
                scorers: pd.DataFrame, updated: str) -> str:
    cards = []
    for league in settings.league_order:
        ld = datas[league]
        t = ld.table()
        leader = t.iloc[0]
        p_title = ""
        if not ld.odds.empty:
            row = ld.odds[ld.odds.team == leader.team]
            if not row.empty:
                p_title = f"Title: {pct(row.iloc[0].p_title)}"
        n_up = len(ld.upcoming)
        cards.append(f"""<div class="card">
<h3 style="color:{LEAGUE_ACCENT[league]}">{LEAGUE_NAMES[league]}</h3>
<div class="kpi">{esc(leader.team)}<br><small>{leader.pts} pts after {leader.p}</small></div>
<div class="small muted">{p_title}</div>
<div style="margin-top:10px"><a href="{SITE_BASE}/leagues/{league}/">League hub &rarr;</a></div>
</div>""")
    league_cards = '<div class="grid g3">' + "".join(cards) + "</div>"

    # In-form teams: top ppg_l5 per league.
    form_rows = []
    for league in settings.league_order:
        ld = datas[league]
        seen = []
        for team in sorted(set(ld.finished.home) | set(ld.finished.away)):
            f = ld.latest_team_features(team)
            if f:
                seen.append((team, f.get("ppg_l5", 0), f.get("ppg", 0)))
        seen.sort(key=lambda x: -x[1])
        for team, l5, season in seen[:2]:
            trend = "up" if l5 > season else ("down" if l5 < season else "flat")
            form_rows.append(
                f"<tr><td>{esc(team)}</td><td class='muted'>{LEAGUE_NAMES[league]}</td>"
                f"<td class='num'>{l5:.2f}</td><td class='num muted'>{season:.2f}</td>"
                f"<td>{trend}</td></tr>")
    form_table = ("""<table><tr><th>Team</th><th>League</th><th class="num">Last-5 PPG</th>
<th class="num">Season PPG</th><th>Trend</th></tr>""" + "".join(form_rows) + "</table>")

    # Key matchups: upcoming fixtures where both sides are top 6.
    matchups = []
    for league in settings.league_order:
        ld = datas[league]
        t = ld.table()
        top6 = set(t.head(6).team)
        pr = preds.get(league, pd.DataFrame())
        if pr.empty:
            continue
        for _, r in pr.head(12).iterrows():
            if r.home in top6 and r.away in top6:
                matchups.append(
                    f"""<div class="card"><div class="cond">{LEAGUE_NAMES[league]}
<span class="faint mono small">{r.date}</span></div>
<div style="font-size:1.2em"><a class="fixlink" href="{SITE_BASE}/leagues/{league}/fixtures/{r.fixture_id}.html">
{esc(r.home)} v {esc(r.away)}</a></div>
{prob_bar(r.p_home_ens, r.p_draw_ens, r.p_away_ens)}
{prob_legend(r.home, r.away)}</div>""")
                if len(matchups) >= 6:
                    break
        if len(matchups) >= 6:
            break
    matchup_html = ('<div class="grid g2">' + "".join(matchups) + "</div>"
                    if matchups else '<p class="muted">No top-six clashes this week.</p>')

    body = f"""<div class="hero">
<h1>What the models see this week</h1>
<p class="lede">Weekly model-driven matchday analysis for Europe's top 5
leagues. Dixon-Coles Poisson and odds-free fundamentals ML models across
2015/16&ndash;2026/27, calibrated via out-of-fold log-pool and refit every
matchday. Numbers first.</p>
<p class="small muted">{esc(LIMITS_NOTE)}</p></div>
<h2>Leagues</h2>{league_cards}
<h2>In-form teams</h2>
<p class="muted small">Last-5 points per game against the season average.</p>
{form_table}
<h2>Key matchups</h2>{matchup_html}
{scorers_section(scorers)}"""
    return page_shell("This week's model view", body, updated=updated)


# ---------------------------------------------------------------- league page
def _format_leverage_swings(row: pd.Series, side: str) -> str:
    parts = []
    for key, label in (("title_swing", "Title"),
                       ("top4_swing", "Top 4"),
                       ("releg_swing", "Releg.")):
        val = float(row.get(f"{side}_{key}", 0.0) or 0.0)
        if val >= 0.005:
            parts.append(f"{label} {val * 100:.1f}pp")
    return ", ".join(parts) if parts else "-"


def build_league(league: str, ld: LeagueData, pred: pd.DataFrame,
                 updated: str, scorers: pd.DataFrame | None = None) -> str:
    t = ld.table()
    has_playoff = league in ("bundesliga", "ligue1")
    rows = []
    for pos, r in t.iterrows():
        odds = ""
        if not ld.odds.empty:
            o = ld.odds[ld.odds.team == r.team]
            if not o.empty:
                o = o.iloc[0]
                po_cell = (f"<td class='num'>{pct(float(getattr(o, 'p_relegation_playoff', 0.0) or 0.0))}</td>"
                           if has_playoff else "")
                odds = (f"<td class='num'>{pct(o.p_title)}</td>"
                        f"<td class='num'>{pct(o.p_top4)}</td>"
                        f"{po_cell}"
                        f"<td class='num'>{pct(o.p_relegation)}</td>")
        rows.append(
            f"<tr><td class='num'>{pos}</td>"
            f"<td><a href=\"{SITE_BASE}/leagues/{league}/teams/{slug(r.team)}.html\">"
            f"{esc(r.team)}</a></td><td class='num'>{r.p}</td>"
            f"<td class='num'>{r.w}</td><td class='num'>{r.d}</td>"
            f"<td class='num'>{r.l}</td><td class='num'>{r.gd:+d}</td>"
            f"<td class='num'><b>{r.pts}</b></td>{odds}</tr>")
    po_head = "<th class='num'>Playoff</th>" if has_playoff else ""
    odds_head = (f"<th class='num'>Title</th><th class='num'>Top 4</th>"
                 f"{po_head}<th class='num'>Releg.</th>") if not ld.odds.empty else ""
    table = (f"""<table><tr><th class="num">#</th><th>Team</th><th class="num">P</th>
<th class="num">W</th><th class="num">D</th><th class="num">L</th>
<th class="num">GD</th><th class="num">Pts</th>{odds_head}</tr>""" +
             "".join(rows) + "</table>")

    lev_html = ""
    if not ld.leverage.empty:
        top_lev = ld.leverage.sort_values("max_leverage", ascending=False).head(8)
        lev_rows = []
        for _, lr in top_lev.iterrows():
            mx = float(lr.get("max_leverage", 0.0) or 0.0)
            if mx < 0.005:
                continue
            lev_rows.append(
                f"<tr><td class='muted mono small'>{esc(str(lr.date)[:10])}</td>"
                f"<td><a href=\"{SITE_BASE}/leagues/{league}/fixtures/{esc(lr.fixture_id)}.html\">"
                f"{esc(lr.home)} v {esc(lr.away)}</a></td>"
                f"<td class='small'>{esc(_format_leverage_swings(lr, 'home'))}</td>"
                f"<td class='small'>{esc(_format_leverage_swings(lr, 'away'))}</td>"
                f"<td class='num'><b>{mx * 100:.1f}pp</b></td></tr>"
            )
        if lev_rows:
            lev_html = (
                "<h2>High-stakes matches</h2>"
                "<p class='small muted'>Counterfactual Win vs Loss probability swings "
                "(paired-seed season Monte Carlo).</p>"
                "<table><tr><th>Date</th><th>Fixture</th><th>Home swings</th>"
                "<th>Away swings</th><th class='num'>Max swing</th></tr>"
                + "".join(lev_rows) + "</table>"
            )

    # This matchday: first cluster of upcoming fixtures.
    fix_html = ""
    if not pred.empty:
        first = pred.iloc[0].date
        week = pred[pd.to_datetime(pred.date) <=
                    pd.to_datetime(first) + pd.Timedelta(days=4)]
        cards = []
        for _, r in week.iterrows():
            rd = r.to_dict()
            c_xg_h = _first_finite(rd, "xg_home_ens", "xg_home", default=0.0)
            c_xg_a = _first_finite(rd, "xg_away_ens", "xg_away", default=0.0)
            c_xs_h = _first_finite(rd, "xs_home")
            c_xs_a = _first_finite(rd, "xs_away")
            c_st_h = _first_finite(rd, "xsot_home")
            c_st_a = _first_finite(rd, "xsot_away")
            shots_txt = (
                f" &middot; Shots {c_xs_h:.1f} - {c_xs_a:.1f}"
                + (f" ({c_st_h:.1f} - {c_st_a:.1f} SoT)"
                   if c_st_h is not None and c_st_a is not None else "")
                if c_xs_h is not None and c_xs_a is not None else ""
            )
            cards.append(f"""<div class="card">
<div class="cond"><span class="faint mono small">{r.date}</span></div>
<div style="font-size:1.15em;margin-bottom:8px"><a class="fixlink"
href="{SITE_BASE}/leagues/{league}/fixtures/{r.fixture_id}.html">{esc(r.home)} v {esc(r.away)}</a></div>
{prob_bar(r.p_home_ens, r.p_draw_ens, r.p_away_ens)}
{prob_legend(r.home, r.away)}
<div class="small muted" style="margin-top:6px">xG {c_xg_h:.2f} - {c_xg_a:.2f}{shots_txt}</div>
{watch_html(r.fixture_id, scorers=scorers)}
</div>""")
        fix_html = f"<h2>This matchday</h2><div class='grid g2'>{''.join(cards)}</div>"
    else:
        fix_html = "<h2>This matchday</h2><p class='muted'>No fixtures scheduled.</p>"

    # Recent results.
    recent = ld.finished.sort_values("date", ascending=False).head(8)
    res_rows = "".join(
        f"<tr><td class='muted mono small'>{r.date}</td><td>{esc(r.home)}</td>"
        f"<td class='scoreline'>{int(r.home_goals)} - {int(r.away_goals)}</td>"
        f"<td>{esc(r.away)}</td></tr>" for _, r in recent.iterrows())
    results = f"<h2>Recent results</h2><table>{res_rows}</table>"

    body = f"""<div class="hero"><h1 style="color:{LEAGUE_ACCENT[league]}">
{LEAGUE_NAMES[league]}</h1>
<p class="lede">Live table, title odds from 10,000 Monte Carlo simulations,
and this matchday's fixtures with ensemble probabilities.</p>
<p><a href="{SITE_BASE}/players.html#{league}">Players &rarr;</a></p></div>
<h2>Table and odds</h2>{table}
<p class="small faint">Odds: share of 10,000 season simulations (seed 42).</p>
{lev_html}{fix_html}{results}"""
    return page_shell(LEAGUE_NAMES[league], body, league=league, updated=updated)


# ---------------------------------------------------------------- fixture page
def _format_absence_line(p: object, default_status: str) -> str:
    """Render one injured / suspended / doubtful entry with reason, return & metadata."""
    if not isinstance(p, dict):
        return f"<div class='small'><b>{esc(p)}</b> {esc(default_status)}</div>"
    name = p.get("name", p.get("player", "?"))
    kind = p.get("kind") or default_status
    tag = "suspended" if kind == "suspended" else ("doubtful" if default_status == "doubtful" or kind == "doubtful" else "out")
    reason = (p.get("reason") or p.get("news") or "").strip()
    ret = p.get("expected_return")
    mv = p.get("market_value_m")
    meta_bits = []
    if p.get("regular_starter"):
        meta_bits.append("starter")
    if p.get("position") and p.get("position") != "?":
        meta_bits.append(p["position"])
    if mv:
        meta_bits.append(f"&euro;{mv:.1f}M" if mv >= 1 else f"&euro;{int(mv*1000)}K")
    if ret:
        meta_bits.append(f"ret {ret}")
    meta_s = f" <span class='faint'>({', '.join(meta_bits)})</span>" if meta_bits else ""
    reason_s = f" <span class='muted'>- {esc(reason[:120])}</span>" if reason else ""
    return f"<div class='small'><b>{esc(name)}</b> <span class='badge {tag}'>{esc(tag)}</span>{meta_s}{reason_s}</div>"


def team_news_box(league: str, ld: LeagueData, home: str, away: str,
                  feats: dict | None = None) -> str:
    tn = ld.team_news or {}
    feats = feats or {}
    source = esc(tn.get("source", ""))
    teams = tn.get("teams", {})
    parts = []
    for team, side, legacy_pfx in ((home, "home", "h_"), (away, "away", "a_")):
        info = teams.get(team, {})
        out = info.get("out", []) if info else []
        doubtful = info.get("doubtful", []) if info else []
        absent = info.get("absent", []) if info else []
        lines = (
            [_format_absence_line(p, "out") for p in out[:8]]
            + [_format_absence_line(p, "doubtful") for p in doubtful[:6]]
            + [_format_absence_line(p, "absent") for p in absent[:4]]
        )
        ctx_att = _first_finite(feats, f"ctx_inj_att_{side}", f"{legacy_pfx}injury_drag_att")
        ctx_def = _first_finite(feats, f"ctx_inj_def_{side}", f"{legacy_pfx}injury_drag_def")
        ctx_abs = _first_finite(feats, f"ctx_key_abs_{side}", f"{legacy_pfx}key_absences")
        raw_att = (_first_finite(info, "drag_att", default=0.0) or 0.0) if info else 0.0
        raw_def = (_first_finite(info, "drag_def", default=0.0) or 0.0) if info else 0.0

        drag_s = ""
        if ctx_att is not None or ctx_def is not None:
            eff_att = ctx_att or 0.0
            eff_def = ctx_def or 0.0
            if eff_att > 0.0 or eff_def > 0.0:
                abs_bit = f", {int(round(ctx_abs))} key out" if ctx_abs and ctx_abs > 0 else ""
                drag_s = f" <span class='small muted'>(att -{eff_att*100:.0f}%, def +{eff_def*100:.0f}%{abs_bit})</span>"
            elif raw_att > 0.0 or raw_def > 0.0:
                drag_s = (
                    f" <span class='small muted'>(0% match scaling &mdash; &gt;21d / prior return; "
                    f"current squad att -{raw_att*100:.0f}%, def +{raw_def*100:.0f}%)</span>"
                )
        elif raw_att > 0.0 or raw_def > 0.0:
            raw_abs = _first_finite(info, "key_absences") if info else None
            abs_bit = f", {int(round(raw_abs))} key out" if raw_abs and raw_abs > 0 else ""
            drag_s = f" <span class='small muted'>(att -{raw_att*100:.0f}%, def +{raw_def*100:.0f}%{abs_bit})</span>"

        if not lines and ((ctx_att or 0.0) > 0.0 or (ctx_def or 0.0) > 0.0 or (ctx_abs or 0.0) > 0.0):
            n_abs = int(round(ctx_abs or 0.0))
            lines = [f"<div class='small muted'>{n_abs} key absence(s) in pre-match availability context.</div>"]

        if lines:
            parts.append(f"<div><h3>{esc(team)}{drag_s}</h3>{''.join(lines)}</div>")
    availability = tn.get("availability")
    inner = "".join(parts)
    if not inner and availability:
        inner = f"<p class='muted small'>{esc(availability)}</p>"
    if not inner:
        return ""
    src_foot = f"<p class='small faint' style='margin-bottom:0'>Sources: {source}</p>" if source else ""
    return f"<h2>Team news</h2><div class='card'><div class='grid g2'>{inner}</div>{src_foot}</div>"


def euro_note(league: str, ld: LeagueData, home: str, away: str,
              feats: dict) -> str:
    notes = []
    for team, prefix in ((home, "h_"), (away, "a_")):
        gap = _first_finite(feats, prefix + "euro_days_since")
        if gap is not None and gap < 90:
            if gap <= 4:
                notes.append(f"{team} played in Europe {int(gap)} days ago - rotation risk.")
            elif gap <= 7:
                notes.append(f"{team} played in Europe {int(gap)} days ago.")
    if not notes:
        return ""
    return ("<div class='card'><h3>European congestion</h3><p class='small'>"
            + "<br>".join(esc(n) for n in notes) + "</p></div>")


def build_fixture(league: str, ld: LeagueData, row: pd.Series,
                  feats: dict, updated: str,
                  scorers: pd.DataFrame | None = None) -> str:
    home, away = row.home, row.away
    hf = ld.latest_team_features(home)
    af = ld.latest_team_features(away)

    def form_section(team: str, f: dict) -> str:
        l5 = ld.last5(team)
        mw, cls = momentum_word(f.get("momentum", 0))
        att_s = _first_finite(f, "gf_eb", "gf_pg", default=0.0)
        def_s = _first_finite(f, "ga_eb", "ga_pg", default=0.0)
        sd_val = _first_finite(f, "shot_diff_ewma", "shot_diff_eb", "shot_diff_pg")
        sot_val = _first_finite(f, "sot_ewma", "sot_eb", "sot_pg")
        cs_val = _first_finite(f, "cs_rate_eb", "cs_rate", default=0.0)
        fts_val = _first_finite(f, "fts_rate_eb", "fts_rate", default=0.0)
        fouls_val = _first_finite(f, "fouls_eb", "fouls_pg")
        cards_val = _first_finite(f, "cards_eb", "cards_pg")
        return f"""<div class="card"><h3>{esc(team)}</h3>
{form_badges(l5, team)}{last5_scores(l5, team)}
<table class="small">
<tr><td class="muted">Attack (goals/game)</td><td class="num">{_fmt(att_s, '.2f')}</td>
<td class="muted">last-5</td><td class="num">{_fmt(f.get('gf_pg_l5', 0), '.2f')}</td></tr>
<tr><td class="muted">Defense (conceded/game)</td><td class="num">{_fmt(def_s, '.2f')}</td>
<td class="muted">last-5</td><td class="num">{_fmt(f.get('ga_pg_l5', 0), '.2f')}</td></tr>
<tr><td class="muted">Shot dominance / game</td><td class="num">{_fmt(sd_val, '+.1f')}</td>
<td class="muted">on target / game</td><td class="num">{_fmt(sot_val, '.1f')}</td></tr>
<tr><td class="muted">Clean sheets</td><td class="num">{pct(cs_val or 0.0)}</td>
<td class="muted">Failed to score</td><td class="num">{pct(fts_val or 0.0)}</td></tr>
<tr><td class="muted">Momentum</td><td colspan="3" class="num"><span class="{cls}">{mw}</span>
<span class="faint">({_fmt(f.get('momentum', 0), '+.2f')} PPG vs avg)</span></td></tr>
<tr><td class="muted">Discipline</td><td class="num">{_fmt(fouls_val, '.1f')} fouls</td>
<td class="muted">cards / game</td><td class="num">{_fmt(cards_val, '.1f')}</td></tr>
</table></div>"""

    # H2H.
    key = f"{home} vs {away}"
    h2h_html = "<p class='muted'>No previous meetings in the data.</p>"
    if key in ld.h2h:
        rec = ld.h2h[key]
        at = rec["alltime"]
        w, d, l = at.get("w", 0), at.get("d", 0), at.get("l", 0)
        tot = w + d + l
        w_pct = (w / tot * 100) if tot else 0
        d_pct = (d / tot * 100) if tot else 0
        l_pct = (l / tot * 100) if tot else 0

        bar_html = ""
        if tot > 0:
            bar_html = f"""<div class="h2h-bar" title="{w}W {d}D {l}L">
  <div class="h2h-bar-segment win" style="width: {w_pct:.1f}%;"></div>
  <div class="h2h-bar-segment draw" style="width: {d_pct:.1f}%;"></div>
  <div class="h2h-bar-segment loss" style="width: {l_pct:.1f}%;"></div>
</div>"""

        m_rows = []
        for m in rec.get("last5", []):
            hg = int(m.get("home_goals", 0))
            ag = int(m.get("away_goals", 0))
            m_home = m.get("home", "")
            m_away = m.get("away", "")
            if m_home == home:
                outcome = "W" if hg > ag else ("D" if hg == ag else "L")
            else:
                outcome = "W" if ag > hg else ("D" if ag == hg else "L")
            h_style = "font-weight: 600;" if hg > ag else ("color: var(--text-muted);" if hg < ag else "")
            a_style = "font-weight: 600;" if ag > hg else ("color: var(--text-muted);" if ag < hg else "")
            comp = m.get("competition", "League")
            comp_badge = f" <span class='muted small'>[{esc(comp)}]</span>" if comp != "League" else ""
            m_rows.append(
                f"""<div class="h2h-match-row">
  <span class="badge {outcome}" style="min-width: 24px; text-align: center; font-weight: 700;">{outcome}</span>
  <span class="mono faint h2h-match-date">{esc(str(m.get('date', ''))[:10])}</span>
  <span class="h2h-match-teams">
    <span style="{h_style}">{esc(m_home)}</span>
    <span class="scoreline mono" style="margin: 0 8px;">{hg}&ndash;{ag}</span>
    <span style="{a_style}">{esc(m_away)}</span>{comp_badge}
  </span>
</div>"""
            )

        matches_list = "".join(m_rows)
        vh = rec.get("at_home", {})
        venue_txt = f" &middot; At {esc(home)}: {vh.get('w', 0)}W {vh.get('d', 0)}D {vh.get('l', 0)}L" if vh else ""
        h2h_html = f"""<div class="h2h-summary">
  <div class="h2h-pill win">
    <span class="count">{w}</span>
    <span class="label">Wins</span>
  </div>
  <div class="h2h-pill draw">
    <span class="count">{d}</span>
    <span class="label">Draws</span>
  </div>
  <div class="h2h-pill loss">
    <span class="count">{l}</span>
    <span class="label">Losses</span>
  </div>
  <div class="small muted" style="margin-left: auto;">
    2015+ ({tot} ties) &middot; <b>{esc(home)}</b> perspective{venue_txt}
  </div>
</div>
{bar_html}
<div style="font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); margin-bottom: 8px;">
  Last {len(m_rows)} meetings
</div>
<div class="h2h-matches">{matches_list}</div>"""

    row_d = row.to_dict() if hasattr(row, "to_dict") else dict(row)
    xg_ens_h = _first_finite(row_d, "xg_home_ens", "xg_home", default=0.0)
    xg_ens_a = _first_finite(row_d, "xg_away_ens", "xg_away", default=0.0)
    xs_h = _first_finite(row_d, "xs_home")
    xs_a = _first_finite(row_d, "xs_away")
    xsot_h = _first_finite(row_d, "xsot_home")
    xsot_a = _first_finite(row_d, "xsot_away")
    shots_pred_bit = (
        f" &middot; Expected shots: <span class=\"mono\">{xs_h:.1f} - {xs_a:.1f}</span>"
        + (f" (<span class=\"mono\">{xsot_h:.1f} - {xsot_a:.1f}</span> on target)"
           if xsot_h is not None and xsot_a is not None else "")
        if xs_h is not None and xs_a is not None else ""
    )

    ml_label = _ml_display_name((ld.params or {}).get("chosen_ml"))
    probs = f"""<div class="card" id="probviews"><h3>Model probabilities</h3>
<table><tr><th></th><th class="num">Home</th><th class="num">Draw</th><th class="num">Away</th></tr>
<tr><td>Poisson</td><td class="num">{pct(row.p_home_poisson)}</td>
<td class="num">{pct(row.p_draw_poisson)}</td><td class="num">{pct(row.p_away_poisson)}</td></tr>
<tr><td>{esc(ml_label)}</td><td class="num">{pct(row.p_home_ml)}</td>
<td class="num">{pct(row.p_draw_ml)}</td><td class="num">{pct(row.p_away_ml)}</td></tr>
<tr><td><b>Ensemble</b></td><td class="num"><b>{pct(row.p_home_ens)}</b></td>
<td class="num"><b>{pct(row.p_draw_ens)}</b></td><td class="num"><b>{pct(row.p_away_ens)}</b></td></tr>
</table>
<div class="probview" data-view="poisson" hidden>
{prob_bar(row.p_home_poisson, row.p_draw_poisson, row.p_away_poisson)}
<p class="small muted" style="margin-top:4px">Poisson (Dixon-Coles) only &middot; Expected goals: <span class="mono">{row.xg_home:.2f} - {row.xg_away:.2f}</span>.</p></div>
<div class="probview" data-view="ml" hidden>
{prob_bar(row.p_home_ml, row.p_draw_ml, row.p_away_ml)}
<p class="small muted" style="margin-top:4px">{esc(ml_label)} (odds-free fundamentals) only.</p></div>
<div class="probview" data-view="ensemble">
{prob_bar(row.p_home_ens, row.p_draw_ens, row.p_away_ens)}
{prob_legend(home, away)}
<p class="small muted">Expected goals: <span class="mono">{xg_ens_h:.2f} - {xg_ens_a:.2f}</span>{shots_pred_bit}.
Each row sums to 100%.</p></div></div>"""

    # What to expect: key numbers card.
    edge = feats.get("h2h_edge", 0.5)
    h_rest, h_turn, h_desc = ld.prev_match_info(home, str(row.date)[:10])
    a_rest, a_turn, a_desc = ld.prev_match_info(away, str(row.date)[:10])
    h_rest_lbl = f"{h_rest} day{'s' if h_rest != 1 else ''} rest"
    a_rest_lbl = f"{a_rest} day{'s' if a_rest != 1 else ''} rest"
    h_g14 = feats.get("ctx_games14_home")
    a_g14 = feats.get("ctx_games14_away")
    h_gk = feats.get("ctx_gk_save_home")
    a_gk = feats.get("ctx_gk_save_away")
    g14_h_s = str(int(h_g14)) if h_g14 is not None and not pd.isna(h_g14) else "-"
    g14_a_s = str(int(a_g14)) if a_g14 is not None and not pd.isna(a_g14) else "-"
    gk_h_s = f"{float(h_gk) * 100:.0f}%" if h_gk is not None and not pd.isna(h_gk) else "-"
    gk_a_s = f"{float(a_gk) * 100:.0f}%" if a_gk is not None and not pd.isna(a_gk) else "-"

    h_att, h_att_k = _pick_team_stat(feats, hf, "h_", "gf_eb", "gf_ewma", "gf_pg", "gf_pg_l5", default=0.0)
    a_def, a_def_k = _pick_team_stat(feats, af, "a_", "ga_eb", "ga_ewma", "ga_pg", "ga_pg_l5", default=0.0)
    h_ewma, _ = _pick_team_stat(feats, hf, "h_", "gf_ewma")
    a_ewma, _ = _pick_team_stat(feats, af, "a_", "ga_ewma")
    h_opp_att, _ = _pick_team_stat(feats, hf, "h_", "opp_att_goals")
    a_opp_def, _ = _pick_team_stat(feats, af, "a_", "opp_def_goals")

    def _rate_lbl(k: str | None) -> str:
        if k in ("gf_eb", "ga_eb"):
            return "season-shrunk"
        if k in ("gf_ewma", "ga_ewma"):
            return "EWMA"
        if k in ("gf_pg", "ga_pg"):
            return "season avg"
        return "last-5"

    att_bits = []
    if h_ewma is not None and a_ewma is not None and (h_att_k != "gf_ewma" or a_def_k != "ga_ewma"):
        att_bits.append(f"EWMA {h_ewma:.2f} vs {a_ewma:.2f}")
    if h_opp_att is not None and a_opp_def is not None:
        att_bits.append(f"opp-adj {h_opp_att:+.2f} / {a_opp_def:+.2f}")
    att_extra = f" <span class='faint'>({'; '.join(att_bits)})</span>" if att_bits else ""

    h_sd, _ = _pick_team_stat(feats, hf, "h_", "shot_diff_ewma", "shot_diff_eb", "shot_diff_pg")
    a_sd, _ = _pick_team_stat(feats, af, "a_", "shot_diff_ewma", "shot_diff_eb", "shot_diff_pg")
    h_xgp, _ = _pick_team_stat(feats, hf, "h_", "xg_proxy_ewma", "xg_proxy_eb")
    a_xgp, _ = _pick_team_stat(feats, af, "a_", "xg_proxy_ewma", "xg_proxy_eb")
    sd_extra = (
        f" &middot; xG proxy <span class='mono'>{h_xgp:.2f}</span> vs <span class='mono'>{a_xgp:.2f}</span>"
        if h_xgp is not None and a_xgp is not None else ""
    )

    exp_shots_row = (
        f"<tr><td class=\"muted\">Expected shots</td><td>{esc(home)} "
        f"<span class=\"mono\">{xs_h:.1f}</span>"
        + (f" (<span class=\"mono\">{xsot_h:.1f}</span> on target)" if xsot_h is not None else "")
        + f" vs {esc(away)} <span class=\"mono\">{xs_a:.1f}</span>"
        + (f" (<span class=\"mono\">{xsot_a:.1f}</span> on target)" if xsot_a is not None else "")
        + " <span class=\"faint\">(matchup Ridge)</span></td></tr>\n"
        if xs_h is not None and xs_a is not None else ""
    )

    expect = f"""<div class="card"><h3>What to expect</h3><table class="small">
<tr><td class="muted">Headline</td><td><b>{esc(home if row.p_home_ens >= row.p_away_ens else away)}</b>
<span class="muted">favored at</span> <b>{pct(max(row.p_home_ens, row.p_away_ens))}</b>
<span class="muted">(ensemble)</span></td></tr>
<tr><td class="muted">Attack vs defense</td><td>{esc(home)} score
<span class="mono">{h_att:.2f}</span>/game ({_rate_lbl(h_att_k)}); {esc(away)} concede
<span class="mono">{a_def:.2f}</span>/game ({_rate_lbl(a_def_k)}){att_extra}</td></tr>
{exp_shots_row}<tr><td class="muted">Shot dominance</td><td>{esc(home)} <span class="mono">{_fmt(h_sd, '+.1f')}</span>
vs {esc(away)} <span class="mono">{_fmt(a_sd, '+.1f')}</span> per game
<span class="faint">(shot-based{sd_extra})</span></td></tr>
<tr><td class="muted">Head-to-head edge</td><td>{esc(home)}
<span class="mono">{pct(edge)}</span> points expectation (W + 0.5&times;D)</td></tr>
<tr><td class="muted">Rest &amp; turnaround</td><td><b>{esc(home)}:</b> {h_rest_lbl} <span class="faint">({h_turn}d gap &middot; {h_desc})</span><br><b>{esc(away)}:</b> {a_rest_lbl} <span class="faint">({a_turn}d gap &middot; {a_desc})</span></td></tr>
<tr><td class="muted">14-day load</td><td>{esc(home)} <span class="mono">{g14_h_s}</span> vs {esc(away)} <span class="mono">{g14_a_s}</span> matches <span class="faint">(incl. UCL/UEL)</span></td></tr>
<tr><td class="muted">Squad top-3 G+A (L5)</td><td>{esc(home)} <span class="mono">{_fmt(feats.get('h_squad_top3_ga_l5'), '.0f')}</span> vs {esc(away)} <span class="mono">{_fmt(feats.get('a_squad_top3_ga_l5'), '.0f')}</span> &middot; GK save <span class="mono">{gk_h_s}</span> vs <span class="mono">{gk_a_s}</span></td></tr>
</table></div>"""

    body = f"""<div class="hero"><p class="cond muted">{LEAGUE_NAMES[league]}
&middot; <span class="mono">{esc(row.date)}</span></p>
<h1>{esc(home)} <span class="faint">v</span> {esc(away)}</h1></div>
<h2>How they're playing</h2>
<div class="grid g2">{form_section(home, hf)}{form_section(away, af)}</div>
{euro_note(league, ld, home, away, feats)}
<h2>Head to head</h2><div class="card">{h2h_html}</div>
{team_news_box(league, ld, home, away, feats=feats)}
<h2>Prediction</h2><div class="grid g2">{probs}{expect}</div>
<h2>Players to watch</h2><div class="card">{watch_html(row.fixture_id, n=5, scorers=scorers) or "<p class='muted'>No scorer data for this fixture.</p>"}</div>"""
    return page_shell(f"{home} v {away}", body, league=league, updated=updated)


# ---------------------------------------------------------------- team page
def build_team(league: str, ld: LeagueData, team: str,
               players_pl: dict, depth: dict[str, dict], updated: str) -> str:
    f = ld.latest_team_features(team)
    t = ld.table()
    pos = int(t[t.team == team].index[0]) if team in t.team.values else 0
    l5 = ld.last5(team)
    mw, cls = momentum_word(f.get("momentum", 0))

    # Next opponent + next-5 difficulty.
    up = ld.upcoming[(ld.upcoming.home == team) | (ld.upcoming.away == team)]
    next_opp = ""
    difficulty = ""
    if not up.empty:
        r0 = up.iloc[0]
        opp = r0.away if r0.home == team else r0.home
        venue = "home" if r0.home == team else "away"
        key = f"{team} vs {opp}"
        h2h_txt = ""
        if key in ld.h2h:
            at = ld.h2h[key]["alltime"]
            h2h_txt = f" (all-time {at['w']}W {at['d']}D {at['l']}L)"
        next_opp = (f"<div class='card'><h3>Next: {esc(opp)} ({venue})</h3>"
                    f"<p class='small'>{esc(r0.date)}{h2h_txt} &mdash; "
                    f"<a href='{SITE_BASE}/leagues/{league}/fixtures/{r0.fixture_id}.html'>preview &rarr;</a></p></div>")
        opps = [(r.away if r.home == team else r.home) for _, r in up.head(5).iterrows()]
        avg_pts = sum(float(t[t.team == o].pts.iloc[0]) if o in t.team.values else 0
                      for o in opps) / max(len(opps), 1)
        difficulty = (f"<div class='card'><h3>Next 5: {', '.join(esc(o) for o in opps)}</h3>"
                      f"<p class='small muted'>Opponents average "
                      f"<span class='mono'>{avg_pts:.1f}</span> points.</p></div>")

    # European record this season (UCL & UEL).
    euro_html = ""
    try:
        ej = settings.data_dir / "european_fixtures.jsonl"
        season_start = f"{settings.live_season}-07-01"
        rec = [json.loads(l) for l in ej.read_text().splitlines() if l.strip()] if ej.exists() else []
        mine = [m for m in rec if (m["home"] == team or m["away"] == team) and str(m.get("date", "")) >= season_start]
        mine.sort(key=lambda x: str(x.get("date", "")))
        fin_mine = [m for m in mine if m.get("status") == "finished"
                    and m.get("home_goals") is not None and m.get("away_goals") is not None]
        up_mine = [m for m in mine if m.get("status") != "finished"]
        w = sum(1 for m in fin_mine if (m["home"] == team and m["home_goals"] > m["away_goals"]) or
                (m["away"] == team and m["away_goals"] > m["home_goals"]))
        d_ = sum(1 for m in fin_mine if m["home_goals"] == m["away_goals"])
        l_ = len(fin_mine) - w - d_
        if mine:
            items = []
            for m in (up_mine + list(reversed(fin_mine[-4:]))):
                opp_e = m["away"] if m["home"] == team else m["home"]
                ven_e = "vs" if m["home"] == team else "at"
                comp_e = m.get("competition", "UCL")
                if m.get("status") == "finished" and m.get("home_goals") is not None:
                    sc_txt = f"<b>{int(m['home_goals'])}&ndash;{int(m['away_goals'])}</b>"
                else:
                    sc_txt = "<span class='muted'>sched</span>"
                items.append(
                    f"<div class='small'><span class='mono faint'>{esc(str(m.get('date', ''))[:10])}</span> "
                    f"<b>{esc(comp_e)}</b> {ven_e} {esc(opp_e)} {sc_txt}</div>"
                )
            hdr = (f"{w}W {d_}D {l_}L in {len(fin_mine)} finished" if fin_mine else f"{len(up_mine)} upcoming")
            euro_html = (f"<div class='card'><h3>Europe this season (UCL/UEL)</h3>"
                         f"<p class='small muted'>{hdr}; {len(up_mine)} upcoming.</p>{''.join(items)}</div>")
    except Exception:
        pass

    # Squad panel (ALL 5 leagues): FPL for PL, ESPN squad rosters for all others.
    squad = ""
    if league == "pl" and players_pl:
        team_players = sorted(
            [p for p in players_pl.get("players", [])
             if p.get("team") == team and (p.get("minutes") or 0) >= 90],
            key=lambda p: (float(p.get("form") or 0), p.get("goals") or 0), reverse=True)[:8]
        if team_players:
            rows = "".join(
                f"<tr><td>{esc(p.get('name', ''))}</td><td class='muted'>{esc(p.get('position', ''))}</td>"
                f"<td class='num'>{p.get('minutes', 0)}</td><td class='num'>{p.get('goals', 0)}</td>"
                f"<td class='num'>{p.get('assists', 0)}</td><td class='num'><b>{p.get('form', '')}</b></td></tr>"
                for p in team_players)
            squad = (f"<h2>Squad watch</h2><div class='card'><h3>{esc(team)} current form</h3>"
                     f"<table class='small'><tr><th>Player</th><th>Pos</th><th class='num'>Min</th>"
                     f"<th class='num'>G</th><th class='num'>A</th><th class='num'>Form</th></tr>{rows}</table>"
                     f"<p class='small faint' style='margin-bottom:0'>From FPL (unofficial).</p></div>")
    else:
        sq_path = settings.data_dir / f"squad_players_{league}.json"
        if sq_path.exists():
            sq = json.loads(sq_path.read_text())
            team_players = sorted(
                [p for p in sq.get("players", [])
                 if p.get("team") == team and (p.get("appearances") or 0) >= 1],
                key=lambda p: (-((p.get("goals") or 0) + (p.get("assists") or 0)),
                               -(p.get("starts") or 0), -(p.get("shots_on_target") or 0)))[:10]
            if team_players:
                rows = "".join(
                    f"<tr><td>{esc(p.get('name', ''))}</td><td class='muted'>{esc(p.get('position', ''))}</td>"
                    f"<td class='num'>{p.get('starts', 0)}/{p.get('appearances', 0)}</td>"
                    f"<td class='num'>{p.get('goals', 0)}</td><td class='num'>{p.get('assists', 0)}</td>"
                    f"<td class='num'>{p.get('shots_on_target', 0)}</td></tr>"
                    for p in team_players)
                squad = (f"<h2>Squad watch</h2><div class='card'><h3>{esc(team)} active squad</h3>"
                         f"<table class='small'><tr><th>Player</th><th>Pos</th><th class='num'>Starts/Apps</th>"
                         f"<th class='num'>G</th><th class='num'>A</th><th class='num'>SoT</th></tr>{rows}</table>"
                         f"<p class='small faint' style='margin-bottom:0'>Source: {esc(sq.get('source', 'ESPN rosters'))}.</p></div>")

    tn = ld.team_news.get("teams", {}).get(team, {}) if ld.team_news else {}
    avail = ""
    if tn:
        items = (
            [_format_absence_line(p, "out") for p in tn.get("out", [])[:10]]
            + [_format_absence_line(p, "doubtful") for p in tn.get("doubtful", [])[:8]]
        )
        if items:
            src_lbl = esc(ld.team_news.get("source", ""))
            avail = (f"<div class='card'><h3>Availability</h3>{''.join(items)}"
                     f"<p class='small faint' style='margin-bottom:0'>Sources: {src_lbl}</p></div>")

    body = f"""<div class="hero"><p class="cond muted">{LEAGUE_NAMES[league]}</p>
<h1>{esc(team)}</h1>
<p class="lede">{pos}{ordinal(pos)} &middot; {t[t.team == team].pts.iloc[0] if team in t.team.values else 0} points
&middot; momentum: <span class="{cls}">{mw}</span></p></div>
<h2>Rolling form</h2><div class="card">{form_badges(l5, team)}{last5_scores(l5, team)}</div>
<h2>Season dashboard</h2><div class="grid g2">
<div class="card"><h3>Home / away splits</h3><table class="small">
<tr><td class="muted">Home PPG</td><td class="num">{(_first_finite(f, 'home_ppg_eb', 'home_ppg', default=0.0) or 0.0):.2f}</td>
<td class="muted">Away PPG</td><td class="num">{(_first_finite(f, 'away_ppg_eb', 'away_ppg', default=0.0) or 0.0):.2f}</td></tr>
<tr><td class="muted">Home goals for/against</td><td class="num">{(_first_finite(f, 'home_gf_eb', 'home_gf_pg', default=0.0) or 0.0):.2f} / {(_first_finite(f, 'home_ga_eb', 'home_ga_pg', default=0.0) or 0.0):.2f}</td>
<td class="muted">Away</td><td class="num">{(_first_finite(f, 'away_gf_eb', 'away_gf_pg', default=0.0) or 0.0):.2f} / {(_first_finite(f, 'away_ga_eb', 'away_ga_pg', default=0.0) or 0.0):.2f}</td></tr>
</table></div>
<div class="card stat-toggle"><h3>Attack / defense</h3><table class="small">
<tr><td class="muted">Scored / game</td><td class="num" data-stat="season">{_fmt(_first_finite(f, 'gf_eb', 'gf_pg', default=0.0), '.2f')}</td>
<td class="num" data-stat="last5">{_fmt(f.get('gf_pg_l5', 0), '.2f')}</td></tr>
<tr><td class="muted">Conceded / game</td><td class="num" data-stat="season">{_fmt(_first_finite(f, 'ga_eb', 'ga_pg', default=0.0), '.2f')}</td>
<td class="num" data-stat="last5">{_fmt(f.get('ga_pg_l5', 0), '.2f')}</td></tr>
<tr><td class="muted">Shot dominance</td><td class="num">{_fmt(_first_finite(f, 'shot_diff_ewma', 'shot_diff_eb', 'shot_diff_pg'), '+.1f')}</td></tr>
<tr><td class="muted">Shots on target</td><td class="num">{_fmt(_first_finite(f, 'sot_ewma', 'sot_eb', 'sot_pg'), '.1f')}/g</td></tr>
<tr><td class="muted">Clean sheets</td><td class="num">{pct(_first_finite(f, 'cs_rate_eb', 'cs_rate', default=0.0) or 0.0)}</td></tr>
<tr><td class="muted">Failed to score</td><td class="num">{pct(_first_finite(f, 'fts_rate_eb', 'fts_rate', default=0.0) or 0.0)}</td></tr>
<tr><td class="muted">Discipline</td><td class="num">{_fmt(_first_finite(f, 'fouls_eb', 'fouls_pg'), '.1f')} fouls/g &middot; {_fmt(_first_finite(f, 'cards_eb', 'cards_pg'), '.1f')} cards/g</td></tr>
</table></div></div>
<div class="grid g2">{next_opp}{difficulty}</div>
{_depth_html(team, f, depth.get(team, {}) if depth else {})}
<div class="grid g2">{euro_html}{avail}</div>
{squad}"""
    return page_shell(team, body, league=league, updated=updated)


def ordinal(n: int) -> str:
    return "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


# ---------------------------------------------------------------- players
def build_players(datas: dict[str, LeagueData], scorers: pd.DataFrame,
                  updated: str) -> str:
    d = settings.data_dir
    sections = [_leaderboards_html(), scorers_section(scorers)]

    # Premier League: FPL form watch.
    pl_path = d / "players_pl.json"
    if pl_path.exists():
        pl = json.loads(pl_path.read_text())
        players = sorted(pl.get("players", []),
                         key=lambda p: float(p.get("form") or 0), reverse=True)[:30]
        rows = "".join(
            f"<tr><td>{esc(p.get('name', ''))}</td>"
            f"<td class='muted'>{esc(p.get('team', ''))}</td>"
            f"<td class='muted'>{esc(p.get('position', ''))}</td>"
            f"<td class='num'><b>{p.get('form', '')}</b></td>"
            f"<td class='num'>{p.get('total_points', '')}</td>"
            f"<td class='num'>{p.get('goals', '')}</td>"
            f"<td class='num'>{p.get('assists', '')}</td>"
            f"<td class='num'>{p.get('minutes', '')}</td>"
            f"<td class='num'>{p.get('ict_index', '')}</td>"
            f"<td class='num'>{p.get('now_cost', '')}</td>"
            f"<td class='num'>{p.get('points_per_million', '')}</td></tr>"
            for p in players)
        xi = pl.get("in_form_xi", {})
        xi_html = "".join(
            f"<div class='small'><span class='muted'>{esc(k)}:</span> "
            + ", ".join(esc(x.get("name", x) if isinstance(x, dict) else x)
                         for x in v[:4]) + "</div>"
            for k, v in xi.items() if v)
        risers = "".join(
            f"<div class='small'>{esc(r.get('name', ''))} "
            f"<span class='positive'>{_fmt(r.get('edge'), '+.2f')}</span></div>"
            for r in pl.get("risers", [])[:8])
        sections.append(f"""<div class="league-panel" data-league="pl">
<h2 id="pl">Premier League &mdash; form watch</h2>
<p class="small muted">Source: FPL API (unofficial). Form = average points over the last 30 days.
Click a column header to sort.</p>
<div class="grid g2"><div class="card"><h3>In-form XI</h3>{xi_html or '<p class="muted">-</p>'}</div>
<div class="card"><h3>Risers this week</h3>{risers or '<p class="muted">-</p>'}</div></div>
<table class="sortable"><tr><th>Player</th><th>Team</th><th>Pos</th><th class="num">Form</th>
<th class="num">Pts</th><th class="num">G</th><th class="num">A</th>
<th class="num">Min</th><th class="num">ICT</th><th class="num">Cost</th>
<th class="num">Pts/m</th></tr>{rows}</table></div>""")

    # Other leagues: official backend rankings.
    backend_labels = {
        "laliga": ("LaLiga", "LaLiga official data backend (apim.laliga.com)"),
        "bundesliga": ("Bundesliga", "Bundesliga official Firebase backend"),
        "seriea": ("Serie A", "Serie A official data backend (api-sdp.legaseriea.it)"),
        "ligue1": ("Ligue 1", "Ligue 1 official backend (ma-api.ligue1.fr)"),
    }
    backend_sections = ['<div id="backend-rankings">']
    for league, (name, source) in backend_labels.items():
        p = d / f"player_rankings_official_{league}.json"
        if not p.exists():
            backend_sections.append(f"<h2>{name}</h2><p class='muted small'>"
                            f"Official backend unreachable this week; "
                            f"2024/25 topscorers below are the fallback.</p>")
            continue
        data = json.loads(p.read_text())
        players = _official_player_rows(league, data)
        rows = "".join(
            f"<tr><td>{esc(x.get('name', ''))}</td>"
            f"<td class='muted'>{dash(x.get('team'))}</td>"
            f"<td class='num'>{dash(x.get('goals'))}</td>"
            f"<td class='num'>{dash(x.get('assists'))}</td>"
            f"<td class='num'>{dash(x.get('apps_or_min'))}</td></tr>"
            for x in players[:25])
        backend_sections.append(f"""<div class="league-panel" data-league="{league}">
<h2 id="{league}">{name} &mdash; current season</h2>
<p class="small muted">Source: {esc(source)} (unofficial feed, no SLA).
Click a column header to sort.</p>
<table class="sortable"><tr><th>Player</th><th>Team</th><th class="num">Goals</th>
<th class="num">Assists</th><th class="num">Apps/Min</th></tr>{rows}</table></div>""")
    backend_sections.append("</div>")
    sections.append("".join(backend_sections))

    # Note: data/topscorers_2425.json (last season) is kept in the repo as a
    # labeled baseline for modeling, but per Anurag's rule the site only ever
    # shows current-season data, so it is not rendered here.

    body = ('<div class="hero"><h1>Players</h1><p class="lede">Who is in form, '
            'per league, each source labeled.</p></div>' + "".join(sections))
    return page_shell("Players", body, updated=updated)


# ---------------------------------------------------------------- europe page
def build_europe(datas: dict[str, LeagueData], updated: str) -> str:
    """Champions League & Europa League view filtered strictly to Top-5 clubs."""
    ej = settings.data_dir / "european_fixtures.jsonl"
    season_start = f"{settings.live_season}-07-01"
    all_fx = [json.loads(l) for l in ej.read_text().splitlines() if l.strip()] if ej.exists() else []
    fx_live = [
        f for f in all_fx
        if f.get("competition") in ("UCL", "UEL")
        and str(f.get("date", "")) >= season_start
        and (f.get("home") in TOP5_TEAMS or f.get("away") in TOP5_TEAMS)
    ]
    team_lg = team_league_map()

    def _team_link(team: str) -> str:
        lg = team_lg.get(team)
        if lg:
            return (f"<a href='{SITE_BASE}/leagues/{lg}/teams/{slug(team)}.html'>{esc(team)}</a>"
                    f" <span class='faint small'>({esc(LEAGUE_NAMES[lg])})</span>")
        return f"<span class='muted'>{esc(team)}</span>"

    def _next_domestic_gap(team: str, euro_date: str) -> str:
        lg = team_lg.get(team)
        if not lg or lg not in datas:
            return ""
        up = datas[lg].upcoming
        mine = up[((up["home"] == team) | (up["away"] == team)) & (up["date"] > euro_date)]
        if mine.empty:
            return ""
        nxt = mine.sort_values("date").iloc[0]
        gap = (date.fromisoformat(str(nxt["date"])[:10]) - date.fromisoformat(euro_date[:10])).days
        opp = nxt["away"] if nxt["home"] == team else nxt["home"]
        return f"{esc(team)}: {max(0, gap - 1)}d rest to {esc(opp)} ({esc(str(nxt['date'])[:10])})"

    ucl_up = sum(1 for f in fx_live if f.get("competition") == "UCL" and f.get("status") != "finished")
    uel_up = sum(1 for f in fx_live if f.get("competition") == "UEL" and f.get("status") != "finished")
    ucl_fin = sum(1 for f in fx_live if f.get("competition") == "UCL" and f.get("status") == "finished")
    uel_fin = sum(1 for f in fx_live if f.get("competition") == "UEL" and f.get("status") == "finished")

    kpis = f"""<div class="grid g3">
<div class="card"><h3>Champions League (UCL)</h3><div class="kpi">{ucl_fin} played<br><small>{ucl_up} upcoming Top-5 ties</small></div></div>
<div class="card"><h3>Europa League (UEL)</h3><div class="kpi">{uel_fin} played<br><small>{uel_up} upcoming Top-5 ties</small></div></div>
<div class="card"><h3>Archive depth</h3><div class="kpi">{len(all_fx):,} ties<br><small>2015/16-2026/27 Top-5 UCL/UEL history</small></div></div>
</div>"""

    panels = []
    for comp, label in (("UCL", "Champions League"), ("UEL", "Europa League")):
        comp_fx = sorted([f for f in fx_live if f.get("competition") == comp], key=lambda x: str(x.get("date", "")))
        upcoming = [f for f in comp_fx if f.get("status") != "finished"]
        finished = sorted([f for f in comp_fx if f.get("status") == "finished"
                           and f.get("home_goals") is not None], key=lambda x: str(x.get("date", "")), reverse=True)

        up_rows = []
        for f in upcoming[:20]:
            dt = str(f.get("date", ""))[:10]
            gaps = [g for g in (_next_domestic_gap(f["home"], dt), _next_domestic_gap(f["away"], dt)) if g]
            up_rows.append(
                f"<tr><td class='mono small muted' style='white-space:nowrap'>{esc(dt)}</td>"
                f"<td>{_team_link(f['home'])} <span class='faint'>v</span> {_team_link(f['away'])}</td>"
                f"<td class='small muted'>{' &middot; '.join(gaps) or '-'}</td></tr>"
            )
        up_html = (f"<table class='sortable'><tr><th>Date</th><th>Matchup</th><th>Next league turnaround</th></tr>"
                   f"{''.join(up_rows)}</table>" if up_rows else "<p class='muted'>No upcoming Top-5 fixtures scheduled yet.</p>")

        fin_rows = "".join(
            f"<tr><td class='mono small muted' style='white-space:nowrap'>{esc(str(f.get('date', ''))[:10])}</td>"
            f"<td>{_team_link(f['home'])}</td>"
            f"<td class='scoreline' style='white-space:nowrap'>{int(f['home_goals'])} - {int(f['away_goals'])}</td>"
            f"<td>{_team_link(f['away'])}</td></tr>"
            for f in finished[:20]
        )
        fin_html = (f"<table>{fin_rows}</table>" if fin_rows else "<p class='muted'>No finished fixtures yet.</p>")

        # Top-5 club records in this competition
        club_rec: dict[str, dict] = {}
        for f in comp_fx:
            for side, opp_k, gf_k, ga_k in (("home", "away", "home_goals", "away_goals"),
                                            ("away", "home", "away_goals", "home_goals")):
                t = f[side]
                if t not in TOP5_TEAMS:
                    continue
                rec = club_rec.setdefault(t, {"p": 0, "w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0, "next": ""})
                if f.get("status") == "finished" and f.get(gf_k) is not None and f.get(ga_k) is not None:
                    gf_v, ga_v = int(f[gf_k]), int(f[ga_k])
                    rec["p"] += 1
                    rec["gf"] += gf_v
                    rec["ga"] += ga_v
                    if gf_v > ga_v:
                        rec["w"] += 1
                    elif gf_v == ga_v:
                        rec["d"] += 1
                    else:
                        rec["l"] += 1
                elif not rec["next"]:
                    rec["next"] = f"{str(f.get('date', ''))[:10]} vs {f[opp_k]}"

        club_rows = []
        for t, r in sorted(club_rec.items(), key=lambda kv: (-(3 * kv[1]["w"] + kv[1]["d"]), -(kv[1]["gf"] - kv[1]["ga"]), kv[0])):
            pts = 3 * r["w"] + r["d"]
            gd = r["gf"] - r["ga"]
            lg = team_lg.get(t, "")
            club_rows.append(
                f"<tr><td><a href='{SITE_BASE}/leagues/{lg}/teams/{slug(t)}.html'>{esc(t)}</a></td>"
                f"<td class='muted small'>{esc(LEAGUE_NAMES.get(lg, lg))}</td>"
                f"<td class='num'>{r['p']}</td><td class='num'>{r['w']}</td><td class='num'>{r['d']}</td>"
                f"<td class='num'>{r['l']}</td><td class='num'>{gd:+d}</td><td class='num'><b>{pts}</b></td>"
                f"<td class='small muted'>{esc(r['next'] or '-')}</td></tr>"
            )
        club_table = (
            f"<table class='sortable'><tr><th>Club</th><th>League</th><th class='num'>P</th>"
            f"<th class='num'>W</th><th class='num'>D</th><th class='num'>L</th>"
            f"<th class='num'>GD</th><th class='num'>Pts</th><th>Next {comp} tie</th></tr>"
            f"{''.join(club_rows)}</table>" if club_rows else "<p class='muted'>No clubs tracked.</p>"
        )

        panels.append(
            f"<div class='league-panel' data-league='{comp}'>"
            f"<h2>{label} &mdash; upcoming Top-5 club ties</h2>{up_html}"
            f"<h2>Top-5 club {comp} tracker</h2>{club_table}"
            f"<h2>Recent {comp} results</h2>{fin_html}</div>"
        )

    body = (
        '<div class="hero"><h1>Champions League &amp; Europa League</h1>'
        '<p class="lede">Midweek UCL and UEL fixtures involving Top-5 domestic clubs only. '
        'Used directly for rest-day turnaround, 14-day congestion load, and European form features.</p></div>'
        + kpis
        + '<div id="europe-tabs">' + "".join(panels) + "</div>"
    )
    return page_shell("Europe (UCL / UEL)", body, updated=updated)


# ------------------------------------------------- 8.7 calibration buckets
def _calibration_html() -> str:
    """Per-league calibration-by-confidence-bucket tables."""
    d = settings.data_dir
    parts = ['<h2>Calibration</h2><p class="small muted">Walk-forward ensemble '
             'probabilities grouped by confidence bucket, across all three '
             'outcomes (home, draw, away). When the model is calibrated, the '
             'observed rate tracks the predicted mean.</p>']
    for league in settings.league_order:
        p = d / f"calibration_{league}.json"
        if not p.exists():
            continue
        cal = json.loads(p.read_text())
        trs = []
        for b in cal.get("buckets", []):
            mp = b.get("mean_pred")
            ob = b.get("observed_rate")
            n = b.get("n", 0)
            mp_txt = f"{mp:.3f}" if mp is not None else "-"
            ob_txt = f"{ob:.3f}" if ob is not None else "-"
            trs.append(f"<tr><td class='num'>{b['lo']:.1f}-{b['hi']:.1f}</td>"
                       f"<td class='num'>{mp_txt}</td>"
                       f"<td class='num'><b>{ob_txt}</b></td>"
                       f"<td class='num muted'>{n:,}</td></tr>")
        ver = esc(cal.get("model_version", ""))
        n = cal.get("n_predictions", 0)
        parts.append(
            f"<h3>{LEAGUE_NAMES[league]}</h3>"
            f"<p class='small faint' style='margin-top:-.5em'>{n:,} outcome "
            f"predictions, walk-forward, model {ver}.</p>"
            f"<table><tr><th class='num'>Bucket</th>"
            f"<th class='num'>Predicted mean</th>"
            f"<th class='num'>Observed rate</th>"
            f"<th class='num'>Count</th></tr>{''.join(trs)}</table>")
    return "".join(parts)


# ---------------------------------------------------------------- track record
def build_track_record(datas: dict[str, LeagueData], updated: str) -> str:
    sections = []
    for league in settings.league_order:
        ld = datas[league]
        wf = (ld.params or {}).get("walkforward", {})
        if not wf:
            sections.append(f"<h2>{LEAGUE_NAMES[league]}</h2>"
                            "<p class='muted'>Models not fitted yet.</p>")
            continue
        rows = ""
        display_names = {
            "poisson": "poisson (Dixon-Coles)",
            "odds": "odds (Shin closing benchmark)",
            "ensemble": "ensemble (log-pool)",
        }
        for model in ("poisson", "multinomial_ridge", "ordinal_logit",
                      "xgb_poisson", "xgb_tiny", "xgb_reg", "xgb_base",
                      "lgbm_a", "lgbm_b", "ensemble", "odds", "baseline"):
            m = wf.get(model, {})
            if not isinstance(m, dict) or m.get("logloss") is None:
                continue
            star = " *" if wf.get("chosen_ml") == model else ""
            label = display_names.get(model, model)
            rows += (f"<tr><td>{esc(label)}{star}</td>"
                     f"<td class='num'>{m.get('logloss', 0):.4f}</td>"
                     f"<td class='num'>{pct(m.get('accuracy', 0))}</td></tr>")
        ah = wf.get("always_home_accuracy")
        note = (f"<p class='small faint'>Always-pick-home accuracy: {pct(ah)}. "
                f"ML configs train strictly on odds-free fundamentals; "
                f"* = active ML config feeding the calibrated log-pool ensemble. "
                f"Baseline uses each league's historical outcome rates; odds "
                f"benchmark uses Shin de-vigged sharp closing odds.</p>"
                if ah else "")
        contenders = [m for m in ("poisson", "ensemble")
                      if isinstance(wf.get(m), dict) and wf[m].get("logloss") is not None]
        best = min(contenders, key=lambda m: wf[m]["logloss"])
        verdict = ("The ensemble beats the naive baseline here." if
                   wf[best]["logloss"] < wf["baseline"]["logloss"]
                   else "No model beats the naive baseline in this league yet. "
                        "The numbers stay up regardless.")
        sections.append(f"""<h2>{LEAGUE_NAMES[league]}</h2>
<p class="small muted">Walk-forward (time-series split) on all finished fixtures.
Lower log-loss is better. {esc(verdict)}</p>
<table><tr><th>Model</th><th class="num">Log-loss</th><th class="num">Accuracy</th></tr>
{rows}</table>{note}""")

    # Ledger status + cohort-isolated live accuracy.
    ledgers = []
    live_acc = []
    for league in settings.league_order:
        p = settings.data_dir / f"predictions_ledger_{league}.csv"
        if p.exists():
            df = pd.read_csv(p)
            scored = int(df["result"].notna().sum()) if "result" in df else 0
            ledgers.append(f"<tr><td>{LEAGUE_NAMES[league]}</td>"
                           f"<td class='num'>{len(df)}</td>"
                           f"<td class='num'>{scored}</td></tr>")
            # Live accuracy isolated per model_version cohort.
            if scored > 0:
                s = df[df["result"].notna()].copy()
                if "model_version" not in s.columns:
                    s["model_version"] = "legacy"
                s["model_version"] = s["model_version"].fillna("legacy").astype(str)
                cohorts = sorted(s["model_version"].unique(), reverse=True)
                for cohort in cohorts:
                    c = s[s["model_version"] == cohort]
                    cn = len(c)
                    probs = c[["p_away_ens", "p_draw_ens", "p_home_ens"]].astype(float).to_numpy()
                    actual = c["result"].astype(int).to_numpy()
                    correct = int((probs.argmax(axis=1) == actual).sum())
                    acc = correct / cn if cn else 0.0
                    p_act = np.clip(probs[np.arange(cn), actual], 1e-6, 1.0)
                    mod_ll = -np.log(p_act)
                    if "rps_ens" in c.columns and c["rps_ens"].notna().any():
                        rps_str = f"{float(c['rps_ens'].dropna().mean()):.4f}"
                    else:
                        y_oh = np.eye(3)[actual]
                        rps_str = f"{float(0.5 * ((probs.cumsum(axis=1)[:, :2] - y_oh.cumsum(axis=1)[:, :2]) ** 2).sum(axis=1).mean()):.4f}"
                    if "brier_ens" in c.columns and c["brier_ens"].notna().any():
                        br_str = f"{float(c['brier_ens'].dropna().mean()):.4f}"
                    else:
                        y_oh = np.eye(3)[actual]
                        br_str = f"{float(((probs - y_oh) ** 2).sum(axis=1).mean()):.4f}"
                    vs_mkt = "-"
                    if "market_logloss" in c.columns:
                        m_col = pd.to_numeric(c["market_logloss"], errors="coerce")
                        m_mask = m_col.notna().to_numpy()
                        if m_mask.any():
                            diff = float((mod_ll[m_mask] - m_col.to_numpy()[m_mask]).mean())
                            vs_mkt = f"{diff:+.4f}"
                    live_acc.append(
                        f"<tr><td>{LEAGUE_NAMES[league]}</td>"
                        f"<td class='mono small'>{esc(cohort)}</td>"
                        f"<td class='num'>{cn}</td>"
                        f"<td class='num'>{correct}</td>"
                        f"<td class='num'>{acc:.1%}</td>"
                        f"<td class='num'>{rps_str}</td>"
                        f"<td class='num'>{br_str}</td>"
                        f"<td class='num'>{vs_mkt}</td></tr>")
    ledger_html = ("<h2>Prediction ledgers</h2><table><tr><th>League</th>"
                   "<th class='num'>Predicted</th><th class='num'>Scored</th></tr>"
                   + "".join(ledgers) + "</table>"
                   "<p class='small faint'>Ledgers accumulate weekly; bad weeks stay visible.</p>"
                   if ledgers else "")
    live_html = ""
    if live_acc:
        live_html = ("<h2>Live accuracy</h2>"
                     "<p class='small muted'>Cohort-isolated live ledger accuracy, RPS, Brier, "
                     "and log-loss edge vs Shin closing odds (negative = beating market). Updates "
                     "as matches complete.</p>"
                     "<table><tr><th>League</th><th>Cohort</th><th class='num'>Scored</th>"
                     "<th class='num'>Correct</th><th class='num'>Accuracy</th>"
                     "<th class='num'>RPS</th><th class='num'>Brier</th>"
                     "<th class='num'>vs Mkt LL</th></tr>"
                     + "".join(live_acc) + "</table>")
    elif ledgers:
        live_html = ("<h2>Live accuracy</h2>"
                     "<p class='small muted'>No matches scored yet. Accuracy will "
                     "appear here as the season's predictions complete.</p>")

    body = ('<div class="hero"><h1>Track record</h1><p class="lede">'
            'Odds-free fundamentals and calibrated log-pool ensemble scored '
            'walk-forward against a naive baseline and Shin de-vigged closing '
            'odds. No cherry-picking.</p></div>' + "".join(sections)
            + _calibration_html() + ledger_html + live_html)
    return page_shell("Track record", body, updated=updated)


# ---------------------------------------------------------------- model insights
def _freq_bar(freq: float) -> str:
    w = max(0, min(100, int(round(freq * 100))))
    return (f'<div class="progress-track">'
            f'<div class="progress-fill" style="width:{w}%"></div></div>'
            f' <span class="mono small" style="margin-left:8px;font-weight:600">{w}%</span>')


def build_model_insights(datas: dict[str, "LeagueData"], updated: str) -> str:
    """Per-league PAM feature-selection tables and the PAM-vs-full verdict."""
    from .pam_select import GROUP_LABELS, GROUP_ORDER
    sections = []
    method = ('<p class="small muted">Only causal, odds-free fundamentals enter '
              'ML selection (closing market odds are held strictly as an '
              'external benchmark, and near-term injury scaling is applied at '
              'inference rather than tree-split on zero-in-train history). '
              'Feature groups are tested against '
              'row-permuted decoy copies of themselves: each group is fitted '
              'alongside 5 shuffled copies, and it "wins" a round when its '
              'real features carry more model importance than every copy. '
              'A group is kept when it wins at least 60% of 20 rounds. '
              'Stability is the Jaccard similarity of the kept sets on two '
              'halves of the data (sample weights normalized per half). The kept '
              'set trains the final ML model only if the best ML config on it '
              'beats the best ML config on the full feature set walk-forward; '
              'otherwise the full set stays.</p>')
    for league in settings.league_order:
        pam_path = settings.data_dir / f"pam_selection_{league}.json"
        fm = ((datas[league].params or {}).get("feature_mask") or {})
        if not pam_path.exists():
            sections.append(f"<h2>{LEAGUE_NAMES[league]}</h2>"
                            "<p class='muted'>Feature selection not run for "
                            "this league yet.</p>")
            continue
        pam = json.loads(pam_path.read_text())
        freqs = pam.get("selection_frequency", {})
        groups = pam.get("groups", {})
        selected = set(pam.get("selected_groups", []))
        rows = ""
        for g in GROUP_ORDER:
            if g not in groups:
                continue
            f = freqs.get(g, 0.0)
            mark = "yes" if g in selected else "no"
            rows += (f"<tr><td>{esc(GROUP_LABELS.get(g, g))}</td>"
                     f"<td class='num'>{len(groups[g])}</td>"
                     f"<td>{_freq_bar(f)}</td>"
                     f"<td>{mark}</td></tr>")
        jac = pam.get("jaccard_stability")
        stab = (f"<p class='small'>Selection stability (Jaccard, two data "
                f"halves): <b>{jac:.2f}</b>.</p>" if jac is not None else "")
        cmp_ = fm.get("pam_compare") or {}
        if cmp_:
            verdict = ("The selected features won walk-forward and train the "
                       "final model." if fm.get("source") == "pam"
                       else "The full feature set won walk-forward, so it "
                            "trains the final model.")
            pam_ml = cmp_.get("pam_best_ml")
            full_ml = cmp_.get("full_best_ml")
            if pam_ml and full_ml and pam_ml != full_ml:
                ml_txt = f"selected {esc(pam_ml)} vs full {esc(full_ml)}"
            else:
                ml_name = (
                    pam_ml
                    or cmp_.get("chosen_ml")
                    or (datas[league].params or {}).get("chosen_ml")
                    or "best ML"
                )
                ml_txt = esc(ml_name)
            comp = (f"<p class='small'>Walk-forward log-loss ({ml_txt}): "
                    f"selected features <b>{cmp_['pam_logloss']:.4f}</b> vs "
                    f"full set <b>{cmp_['full_logloss']:.4f}</b>. {verdict}</p>")
        else:
            comp = ("<p class='small faint'>PAM-vs-full comparison not run "
                    "yet (needs a refit with the selection file present).</p>")
        sections.append(f"<h2>{LEAGUE_NAMES[league]}</h2>"
                        f"<table><tr><th>Feature group</th>"
                        f"<th class='num'>Features</th>"
                        f"<th>Selection frequency</th><th>Kept</th></tr>"
                        f"{rows}</table>{stab}{comp}")
    body = ('<div class="hero"><h1>Model insights</h1>'
            '<p class="lede">Which feature groups the model actually keeps, '
            'and whether the smaller set earns its place.</p></div>'
            + method + "".join(sections)
            + f'<p class="small"><a href="{SITE_BASE}/track-record.html">'
              'Track record &rarr;</a></p>')
    return page_shell("Model insights", body, updated=updated)


# ------------------------------------------------- 8.7 methodology
def build_methodology(datas: dict[str, "LeagueData"], updated: str) -> str:
    """Model, inputs, per-league params, evaluation, honest limitations."""
    from .pam_select import GROUP_LABELS, GROUP_ORDER

    # Per-league Dixon-Coles params.
    dc_rows = []
    pool_bits = []
    ml_cfgs = {}
    for league in settings.league_order:
        p = (datas[league].params or {})
        dc = p.get("dc", {})
        dc_rows.append(
            f"<tr><td>{LEAGUE_NAMES[league]}</td>"
            f"<td class='num'>{dc.get('xi', 0):.4f}</td>"
            f"<td class='num'>{dc.get('home_adv', 0):.3f}</td>"
            f"<td class='num'>{dc.get('rho', 0):+.3f}</td>"
            f"<td class='num muted'>{dc.get('n_matches', 0):,}</td></tr>")
        lp = p.get("log_pool") or p.get("ensemble_weights") or {}
        if "w_dc" in lp and "w_ml" in lp:
            pool_bits.append(
                f"{LEAGUE_NAMES[league]}: w_dc={float(lp['w_dc']):.2f}, w_ml={float(lp['w_ml']):.2f}"
            )
        elif "dc" in lp and "ml" in lp:
            pool_bits.append(
                f"{LEAGUE_NAMES[league]}: w_dc={float(lp['dc']):.2f}, w_ml={float(lp['ml']):.2f}"
            )
        ml_cfgs[LEAGUE_NAMES[league]] = _ml_display_name(p.get("chosen_ml"))
    ml_note = ", ".join(f"{lg}: {esc(cfg)}" for lg, cfg in ml_cfgs.items())
    pool_note = (
        "; ".join(esc(b) for b in pool_bits)
        if pool_bits
        else "fitted causally per league on inner walk-forward OOF predictions"
    )
    dc_table = (f"<table><tr><th>League</th>"
                f"<th class='num'>Time decay (xi)</th>"
                f"<th class='num'>Home advantage</th>"
                f"<th class='num'>Rho</th>"
                f"<th class='num'>Matches fitted</th></tr>"
                f"{''.join(dc_rows)}</table>")

    # Feature families.
    feat_items = "".join(
        f"<li>{esc(GROUP_LABELS[g])}</li>" for g in GROUP_ORDER
        if g in GROUP_LABELS)

    # Evaluation: walk-forward log-loss, Brier, RPS for the ensemble,
    # plus the de-vigged market benchmark.
    eval_rows = []
    notes = []
    for league in settings.league_order:
        wf = (datas[league].params or {}).get("walkforward", {})
        ens = wf.get("ensemble", {})
        odds = wf.get("odds", {})
        mkt = ""
        if odds:
            ll_o, ll_e = odds.get("logloss"), ens.get("logloss")
            if ll_o is not None and ll_e is not None:
                mkt = (f"<td class='num'>{ll_o:.4f}</td>"
                       f"<td class='num'>{odds.get('rps', 0):.4f}</td>")
                if ll_o < ll_e:
                    notes.append(
                        f"In {LEAGUE_NAMES[league]} the de-vigged market "
                        f"odds beat the ensemble on walk-forward log-loss "
                        f"({ll_o:.4f} vs {ll_e:.4f}).")
            else:
                mkt = "<td class='num'>-</td><td class='num'>-</td>"
        eval_rows.append(
            f"<tr><td>{LEAGUE_NAMES[league]}</td>"
            f"<td class='num'>{ens.get('logloss', 0):.4f}</td>"
            f"<td class='num'>{ens.get('brier', 0):.4f}</td>"
            f"<td class='num'>{ens.get('rps', 0):.4f}</td>"
            f"<td class='num'>{pct(ens.get('accuracy', 0))}</td>{mkt}</tr>")
    eval_table = (f"<table><tr><th>League</th>"
                  f"<th class='num'>Ensemble log-loss</th>"
                  f"<th class='num'>Brier</th><th class='num'>RPS</th>"
                  f"<th class='num'>Accuracy</th>"
                  f"<th class='num'>Market log-loss</th>"
                  f"<th class='num'>Market RPS</th></tr>"
                  f"{''.join(eval_rows)}</table>")

    body = f"""<div class="hero"><h1>Methodology</h1>
<p class="lede">Odds-free fundamentals, Dixon-Coles goal modeling, and
out-of-fold log-pool calibration &mdash; scored against a Shin de-vigged
closing-odds benchmark.</p></div>

<h2>The model</h2>
<div class="card"><p style="margin-top:0">Each league is fitted separately.
Two odds-free models run side by side and are combined via a calibrated
logarithmic opinion pool:</p>
<ul>
<li><b>Dixon-Coles Poisson.</b> A per-league bivariate goal model with normalized
time-decay weights (xi selected inside each fold's history), L2 shrinkage on
team attack/defense parameters plus a promoted-team empirical prior, an
estimated home advantage, and the exact Dixon-Coles low-score correlation
correction (rho).</li>
<li><b>Odds-free fundamentals ML.</b> Trained strictly on causal lagged match
fundamentals &mdash; never on closing betting odds or zero-in-train injury
columns. Candidate models (regularized multinomial ridge regression, ordinal logistic
regression, XGBoost, XGBoost Poisson, and LightGBM) are compared across both full
and PAM-selected feature sets.
Active config per league: {ml_note}.</li>
<li><b>Calibrated log-pool ensemble.</b> Headline 1X2 probabilities come from
a regularized multinomial logarithmic opinion pool
(<code>softmax(w_dc * log(p_dc) + w_ml * log(p_ml) + b)</code>) fitted
strictly on causal inner out-of-fold predictions per league ({pool_note}).</li>
<li><b>Season simulations.</b> 10,000 Monte Carlo season run-outs sample exact
scorelines from each fixture's Dixon-Coles grid reshaped to match the
calibrated ensemble 1X2 marginals.</li>
</ul></div>

<h2>Inputs</h2>
<div class="card"><ul style="margin:0">{feat_items}</ul>
<p class="small muted" style="margin-bottom:0">Includes Empirical-Bayes
season-shrunk rates (prior weight K=6), cross-season EWMA (half-life 15
matches), causal opponent-adjusted goal/SoT ratings, Wheatcroft GAP corner
ratings, dynamic Pi-ratings, and inter-season mean-reverting Elo. Team news
aggregates FPL (PL), SportsGambler, and Transfermarkt across all 5 leagues and
scales expected goals only within a 21-day kickoff horizon; UCL/UEL/UECL and major domestic cup histories feed rest days, 14-day load, and bounded European recency (days capped at 90);
ESPN rosters/lineups track squad form and goalkeeper save rate. Forecasts freeze
before kickoff; ledgers keep every miss.</p></div>

<h2>Dixon-Coles parameters</h2>
{dc_table}
<p class="small muted">Xi is the per-day time decay; home advantage and rho
are on the goal scale. Fitted on all finished fixtures in the data window with
L2 regularization.</p>

<h2>Evaluation</h2>
{eval_table}
<p class="small muted">Walk-forward (time-series split) on all finished
fixtures. Lower is better for log-loss, Brier and RPS. The market benchmark
uses Shin (2014) de-vigged sharp closing odds (prioritizing Betfair Exchange
BFECH, Pinnacle PSCH, AvgCH, and B365CH to remove favorite-longshot bias),
scored strictly as an external benchmark on the same walk-forward splits and
excluded from ML training. See the
<a href="{{BASE}}/track-record.html">track record</a> page for per-model
tables and calibration by confidence bucket.</p>

<h2>Honest limitations</h2>
<div class="limit"><ul style="margin:0">
<li><b>The market is a hard benchmark.</b>
{" ".join(esc(n) for n in notes) if notes else "Shin de-vigged closing odds remain a strong benchmark on most leagues."}
Odds compilers see confirmed team sheets, weather and late market information;
our fundamentals models stay odds-free.</li>
<li><b>Feature selection stability varies.</b> PAM selection run on two
chronological halves of the data can pick different sparse subsets under
correlation, so treat individual "kept" group draws carefully. See
<a href="{{BASE}}/model-insights.html">model insights</a> for exact per-league
Jaccard stability and walk-forward comparisons.</li>
<li><b>Probabilities are estimates.</b> A 70% probability means the model
expects that outcome 7 times in 10, not that it knows which. These numbers
are not betting advice.</li>
</ul></div>"""
    return page_shell("Methodology", body, updated=updated)


# ---------------------------------------------------------------- main
def main() -> int:
    global _scorers_cache
    from .features import build_features

    _scorers_cache = None
    _depth_cache.clear()

    docs = settings.docs_dir
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "style.css").write_text(CSS)
    (docs / "app.js").write_text(APP_JS.strip() + "\n")
    updated = date.today().isoformat()

    datas = {lg: LeagueData(lg) for lg in settings.league_order}
    feat_pred = {lg: build_features(lg, mode="predict")[0]
                 for lg in settings.league_order}
    preds = {lg: load_predictions(lg, pred_df=feat_pred[lg])
             for lg in settings.league_order}
    players_pl = {}
    p = settings.data_dir / "players_pl.json"
    if p.exists():
        players_pl = json.loads(p.read_text())

    from .scorer_probs import compute_scorer_probs
    scorers = compute_scorer_probs(preds)
    (settings.data_dir / "scorer_probs.csv").write_text(
        scorers.to_csv(index=False))
    log.info("scorer_probs_written", rows=len(scorers))
    depth = {lg: team_depth_data(datas[lg]) for lg in settings.league_order}

    (docs / "index.html").write_text(build_index(datas, preds, scorers, updated))

    n_team_pages = 0
    for league in settings.league_order:
        ld = datas[league]
        ldir = docs / "leagues" / league
        for sub in ("fixtures", "teams"):
            subdir = ldir / sub
            subdir.mkdir(parents=True, exist_ok=True)
            # Drop pages from older fixture sets (e.g. superseded schedule
            # reconstructions); without this, stale impossible fixtures
            # accumulate on the live site.
            for stale in subdir.glob("*.html"):
                stale.unlink()
        (ldir / "index.html").write_text(build_league(league, ld,
                                                      preds[league], updated,
                                                      scorers=scorers))
        pr = preds[league]
        fp = feat_pred[league].set_index("fixture_id") \
            if not feat_pred[league].empty else None
        for _, r in pr.iterrows():
            feats = {}
            if fp is not None and r.fixture_id in fp.index:
                feats = fp.loc[r.fixture_id].to_dict()
            (ldir / "fixtures" / f"{r.fixture_id}.html").write_text(
                build_fixture(league, ld, r, feats, updated, scorers=scorers))
        live_teams = ld.fixtures[ld.fixtures.season == settings.live_season]
        teams = sorted(set(live_teams.home) | set(live_teams.away))
        n_team_pages += len(teams)
        for team in teams:
            (ldir / "teams" / f"{slug(team)}.html").write_text(
                build_team(league, ld, team, players_pl, depth[league], updated))

    (docs / "europe.html").write_text(build_europe(datas, updated))
    (docs / "players.html").write_text(build_players(datas, scorers, updated))
    (docs / "track-record.html").write_text(build_track_record(datas, updated))
    (docs / "methodology.html").write_text(build_methodology(datas, updated))
    (docs / "model-insights.html").write_text(
        build_model_insights(datas, updated))

    n_pages = (6 + len(settings.league_order)
               + sum(len(preds[lg]) for lg in settings.league_order)
               + n_team_pages)
    log.info("site_built", pages=n_pages, docs=str(docs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
