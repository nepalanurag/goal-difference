"""Permutation-assisted feature selection (thesis method, adapted).

Adapts Anurag's thesis permutation-assisted group lasso to the
Goal Difference ML features. The thesis method, per permutation, builds a
row-permuted knockoff copy of X, fits a group lasso on [X, X_knockoff] with
paired groups, and keeps original features that enter before their
knockoffs. A feature is finally selected when it is picked in >= cutoff
fraction of the permutations, with Jaccard similarity of the selected
sets across runs reported as the stability measure.

Adaptations for this project (multinomial 1X2 outcome, 117 features in
11 natural odds-free groups, XGBoost as the ML workhorse):

* Groups are the natural feature families (elo_pi, season_ewma, opp_adjusted,
  shots_corners_gap, venue, form, discipline, h2h, rest_travel, european,
  squad) instead of correlation-clustered groups.
* Each group gets K row-permuted decoy copies (rows permuted independently
  per decoy). One xgb_tiny fit per permutation on [real + decoys].
* A group "beats its decoys" in a permutation when its total gain
  importance exceeds the best decoy copy's total gain (strict >, ties go
  to the decoy, the conservative choice).
* A group is selected when it beats its decoys in >= pi fraction of the
  B permutations. Selection frequency per group is reported.
* Stability: run the whole selection on two chronological halves of the
  data and report the Jaccard similarity of the two selected group sets
  (mirrors the thesis' calculate_subsequent_jaccard; two empty sets give
  1.0 by the same convention).

Output: data/pam_selection_{league}.json with selected groups, selection
frequencies per group, and the Jaccard stability.

Usage: python -m etl.pam_select [--leagues pl ...] [--K 5] [--B 20]
       [--pi 0.6] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import settings
from .features import feature_columns
from .logging_setup import get_logger

log = get_logger(__name__)

# ----------------------------------------------------------------------------
# Feature groups. Side-prefixed features are matched after stripping h_/a_;
# match-level / exact features match on the full name.
# ----------------------------------------------------------------------------
EXACT_GROUP_KEYS = frozenset({
    "elo_diff", "pi_home", "pi_away", "pi_diff",
    "h2h_edge", "h2h_recent_edge", "h2h_venue_edge", "h2h_meetings",
    "rest_diff", "stakes_diff",
})

GROUP_RULES: list[tuple[str, set[str]]] = [
    ("elo_pi", {"elo", "elo_diff", "pi_home", "pi_away", "pi_diff"}),
    ("season_ewma", {
        "ppg_eb", "gf_eb", "ga_eb", "cs_rate_eb", "fts_rate_eb",
        "gf_ewma", "ga_ewma", "xg_proxy_eb", "xg_proxy_ewma",
        "xga_proxy_eb", "xga_proxy_ewma", "fin_resid_ewma", "def_resid_ewma",
    }),
    ("opp_adjusted", {
        "opp_att_goals", "opp_def_goals", "opp_att_sot", "opp_def_sot",
        "opp_att_xg", "opp_def_xg",
    }),
    ("shots_corners_gap", {
        "shots_eb", "shots_conc_eb", "sot_eb", "shot_diff_eb",
        "corners_eb", "corners_conc_eb", "corner_diff_eb",
        "shots_ewma", "sot_ewma", "corners_ewma",
        "shot_diff_ewma", "corner_diff_ewma",
        "gap_att_corners", "gap_def_corners",
    }),
    ("venue", {
        "home_ppg_eb", "away_ppg_eb",
        "home_gf_eb", "home_ga_eb", "away_gf_eb", "away_ga_eb",
    }),
    ("form", {
        "w5", "d5", "l5", "ppg_l5", "gf5", "ga5",
        "gf_pg_l5", "ga_pg_l5", "momentum",
    }),
    ("discipline", {"fouls_eb", "cards_eb"}),
    ("h2h", {"h2h_edge", "h2h_recent_edge", "h2h_venue_edge", "h2h_meetings"}),
    ("rest_travel", {"rest_days", "rest_diff", "travel_km"}),
    ("european", {
        "euro_days_since", "euro_midweek", "euro_recency",
        "next_euro_days", "next_euro_soon", "euro_ppg", "euro_gd",
    }),
    ("squad", {"squad_top3_ga_l5", "squad_avail"}),
    ("stakes", {"stakes", "stakes_diff"}),
]

GROUP_ORDER = [name for name, _ in GROUP_RULES]

GROUP_LABELS = {
    "elo_pi": "Elo & Pi ratings",
    "season_ewma": "Season-shrunk & EWMA strength",
    "opp_adjusted": "Opponent-adjusted attack / defense",
    "shots_corners_gap": "Shots, corners, xG proxy & GAP",
    "venue": "Venue splits",
    "form": "Recent 5-match form",
    "discipline": "Discipline",
    "h2h": "Head-to-head edge",
    "rest_travel": "Rest diff and travel",
    "european": "European congestion (UCL/UEL)",
    "squad": "Squad availability & top-3 attack",
    "stakes": "Late-season stakes",
}


def strip_side(col: str) -> str:
    """Remove the h_/a_ side prefix; match-level features are untouched."""
    if col.startswith(("h_", "a_")):
        return col[2:]
    return col


def assign_group(col: str) -> str:
    """Map one feature column to its group. Raises KeyError if unmapped."""
    key = col if col in EXACT_GROUP_KEYS else strip_side(col)
    for name, members in GROUP_RULES:
        if key in members:
            return name
    raise KeyError(f"no PAM group for feature column {col!r}")


def feature_groups(feature_cols: list[str]) -> dict[str, list[str]]:
    """Group name -> member columns, in GROUP_ORDER, members in input order."""
    groups: dict[str, list[str]] = {name: [] for name, _ in GROUP_RULES}
    for col in feature_cols:
        groups[assign_group(col)].append(col)
    return {name: cols for name, cols in groups.items() if cols}


# ----------------------------------------------------------------------------
# Decoy machinery
# ----------------------------------------------------------------------------
def decoy_copy(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One row-permuted copy of X: same values per column, y-link broken."""
    return X[rng.permutation(X.shape[0])]


def _mean_importance(gains: dict[str, float], cols: list[str]) -> float:
    return sum(gains.get(c, 0.0) for c in cols) / max(1, len(cols))


def group_beats_decoys(gains: dict[str, float], group_cols: list[str],
                       decoy_cols: list[list[str]]) -> bool:
    """True when the real group's mean per-feature gain beats every decoy copy's.

    Normalizing by group size eliminates large-group cardinality bias. Strict >:
    ties go to the decoy.
    """
    real = _mean_importance(gains, group_cols)
    best_decoy = max((_mean_importance(gains, dc) for dc in decoy_cols), default=0.0)
    return real > best_decoy


def _fit_importance(X: pd.DataFrame, y: np.ndarray,
                    sample_weight: np.ndarray | None,
                    importance_model: str = "xgb_tiny") -> dict[str, float]:
    from .fit import make_ml  # deferred: fit imports this module for wiring
    clf = make_ml(importance_model)
    clf.fit(X, y, sample_weight=sample_weight)
    if importance_model == "multinomial_ridge":
        lr = clf.named_steps.get("clf", clf) if hasattr(clf, "named_steps") else clf
        coef = np.asarray(lr.coef_, dtype=float)
        energy = (coef ** 2).sum(axis=0) if coef.ndim == 2 else coef ** 2
        return {str(c): float(energy[i]) for i, c in enumerate(X.columns)}
    return dict(clf.get_booster().get_score(importance_type="gain"))


def selection_frequencies(df: pd.DataFrame, feature_cols: list[str],
                          groups: dict[str, list[str]],
                          K: int, B: int, seed: int,
                          importance_model: str = "xgb_tiny") -> dict[str, float]:
    """Fraction of B permutations in which each group beats its K decoys."""
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["result"].to_numpy()
    w = df["sample_weight"].to_numpy() if "sample_weight" in df else None
    wins = {g: 0 for g in groups}
    for b in range(B):
        rng = np.random.default_rng(seed + b)
        parts = [X]
        decoy_slices: dict[str, list[list[str]]] = {g: [] for g in groups}
        names = list(feature_cols)
        for g, cols in groups.items():
            idx = [feature_cols.index(c) for c in cols]
            for k in range(K):
                dcols = [f"decoy::{g}::{k}::{c}" for c in cols]
                parts.append(decoy_copy(X[:, idx], rng))
                names.extend(dcols)
                decoy_slices[g].append(dcols)
        Xb = pd.DataFrame(np.hstack(parts), columns=names)
        gains = _fit_importance(Xb, y, w, importance_model=importance_model)
        for g, cols in groups.items():
            if group_beats_decoys(gains, cols, decoy_slices[g]):
                wins[g] += 1
    return {g: wins[g] / B for g in groups}


def select_groups(frequencies: dict[str, float], pi: float) -> list[str]:
    """Groups beating their decoys in >= pi fraction of permutations."""
    return [g for g in GROUP_ORDER if g in frequencies and frequencies[g] >= pi]


def jaccard(a: set[str] | list[str], b: set[str] | list[str]) -> float:
    """Jaccard similarity; two empty sets score 1.0 (thesis convention)."""
    sa, sb = set(a), set(b)
    union = sa | sb
    if not union:
        return 1.0
    return len(sa & sb) / len(union)


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
def run_pam(df: pd.DataFrame, feature_cols: list[str], K: int = 5,
            B: int = 20, pi: float = 0.6, seed: int = 42,
            stability: bool = True, importance_model: str = "xgb_tiny") -> dict:
    """Full PAM selection; returns the JSON-serializable result dict."""
    groups = feature_groups(feature_cols)
    log.info("pam_start", n_rows=len(df), n_groups=len(groups), K=K, B=B, pi=pi,
             model=importance_model)

    freqs = selection_frequencies(df, feature_cols, groups, K, B, seed,
                                  importance_model=importance_model)
    selected = select_groups(freqs, pi)

    stab, halves = None, None
    if stability:
        mid = len(df) // 2
        halves = {}
        for name, part in (("first", df.iloc[:mid]), ("second", df.iloc[mid:])):
            part = part.copy()
            if "sample_weight" in part and len(part):
                part_w = part["sample_weight"].to_numpy(dtype=float)
                pw_mean = float(part_w.mean())
                if pw_mean > 0:
                    part["sample_weight"] = part_w / pw_mean
            f = selection_frequencies(part, feature_cols, groups, K, B, seed + 1000,
                                      importance_model=importance_model)
            halves[name] = select_groups(f, pi)
        stab = jaccard(halves["first"], halves["second"])
        log.info("pam_stability", jaccard=round(stab, 3), **halves)

    selected_features = [c for g in selected for c in groups[g]]
    log.info("pam_done", selected_groups=selected,
             n_features=len(selected_features),
             freqs={g: round(f, 2) for g, f in freqs.items()})
    return {
        "method": ("permutation-assisted group selection; thesis method "
                   "adapted: K row-permuted decoy copies per group, "
                   f"{importance_model} mean-per-feature importance, pi threshold"),
        "K": K, "B": B, "pi": pi, "seed": seed,
        "n_rows": len(df),
        "computed_at": datetime.now(timezone.utc).isoformat(),
        "groups": groups,
        "selection_frequency": freqs,
        "selected_groups": selected,
        "selected_features": selected_features,
        "jaccard_stability": stab,
        "stability_halves": halves,
        "ml_model": importance_model,
    }


def load_pam_selection(league: str, feature_cols: list[str]) -> dict | None:
    """Load a PAM result if it exists and is usable; else None (warn)."""
    path = settings.data_dir / f"pam_selection_{league}.json"
    if not path.exists():
        log.info("pam_missing_fallback_full", league=league)
        return None
    try:
        pam = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        log.warning("pam_unreadable_fallback_full", league=league, error=str(e))
        return None
    sel = [c for c in pam.get("selected_features", []) if c in feature_cols]
    if not sel:
        log.warning("pam_empty_fallback_full", league=league)
        return None
    pam["selected_features"] = sel
    pam["selected_groups"] = [g for g in pam.get("selected_groups", [])
                              if g in pam.get("groups", {})]
    return pam


def fit_pam_league(league: str, K: int = 5, B: int = 20, pi: float = 0.6,
                   seed: int = 42) -> dict:
    feats_path = settings.data_dir / f"features_{league}.csv"
    df = pd.read_csv(feats_path, parse_dates=["date"])
    feature_cols = feature_columns(df)
    # Recency weights match fit.py so selection sees the same emphasis.
    from .fit import recency_weights
    df = df.copy()
    df["sample_weight"] = recency_weights(df["date"])
    result = run_pam(df, feature_cols, K=K, B=B, pi=pi, seed=seed)
    result["league"] = league
    out = settings.data_dir / f"pam_selection_{league}.json"
    out.write_text(json.dumps(result, indent=1))
    log.info("pam_written", league=league, path=str(out))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Permutation-assisted feature selection per league.")
    parser.add_argument("--leagues", nargs="*", default=settings.league_order,
                        choices=settings.league_order)
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--B", type=int, default=20)
    parser.add_argument("--pi", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    for league in args.leagues:
        fit_pam_league(league, K=args.K, B=args.B, pi=args.pi, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
