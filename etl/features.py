"""Features: lagged team-performance features for every fixture.

Every feature is strictly causal (shift(1)): only matches played BEFORE the
fixture date count, so there is no lookahead leakage. Output:
data/features_{league}.csv plus data/features_{league}.meta.json carrying
FEATURE_LOGIC_VERSION (sha1 of this file). fit.py refuses to train on features
built by a different version.

Feature families (11 groups for PAM selection):
  form               Short 5-match counts/rates (w5, d5, l5, ppg_l5, gf5, ga5,
                     gf_pg_l5, ga_pg_l5, momentum) isolated for PAM pruning.
  season_ewma        Empirical-Bayes season-to-date shrunk rates (prior K=6
                     toward prior-season/league mean) + cross-season EWMA
                     (half-life=15 matches) for gf, ga, xg_proxy, plus EB
                     ppg, cs_rate, fts_rate.
  opp_adjusted       Causal shift(1) online opponent-adjusted attack & defense
                     ratings for goals and shots on target.
  shots_corners_gap  EB-shrunk & cross-season EWMA for shots, sot, corners,
                     shot_diff, corner_diff + Wheatcroft GAP corner ratings.
  elo_pi             ClubElo (inter-season 0.75 mean reversion, promoted 1400)
                     and Constantinou & Fenton (2013) dynamic Pi-ratings.
  venue              EB-shrunk venue-split PPG, GF, GA rates.
  discipline         EB-shrunk fouls and cards per game.
  h2h                Multi-horizon domestic + European rival H2H edges.
  rest_travel        Rest days (domestic + UCL/UEL), rest diff, travel km.
  european           Capped euro_days_since (<=90), bounded euro_recency =
                     exp(-gap/7), euro_midweek, euro_ppg, euro_gd.
  squad              Pre-match top-3 G+A (L5) with neutral fill + squad_avail.

Non-model context/benchmark columns (excluded from feature_columns()):
  ctx_games14_*, ctx_gk_save_*, ctx_inj_att_*, ctx_inj_def_*, ctx_key_abs_*
  (horizon-gated <=21d and filtered by expected_return in predict mode),
  and bench_odds_p_home/draw/away + bench_odds_available (Shin-devigged sharp
  closing odds BFECH -> PSCH -> AvgCH -> B365CH -> B365H for benchmark only).

Usage: python -m etl.features [--leagues pl laliga ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .config import settings
from .logging_setup import get_logger
from .storage import (
    features_lake_path,
    features_lake_versioned_path,
    read_parquet,
    write_parquet,
)
from .team_names import canonicalize

log = get_logger(__name__)

FORM_WINDOW = 5
EB_PRIOR_WEIGHT = 6.0
EWMA_HALFLIFE = 15.0
EWMA_ALPHA = 1.0 - 0.5 ** (1.0 / EWMA_HALFLIFE)
EURO_DAYS_CAP = 90
NEXT_EURO_DAYS_CAP = 14
INJURY_HORIZON_FULL_DAYS = 7
INJURY_HORIZON_MAX_DAYS = 21
SQUAD_TOP3_GA_DEFAULT = 6.5
RED_CARD_WEIGHT = 0.5


def feature_logic_version() -> str:
    return hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:12]


# ----------------------------------------------------------------------------
# City coordinates (stadium cities) for travel-fatigue distances.
# ----------------------------------------------------------------------------
CITY_COORDS: dict[str, tuple[float, float]] = {
    # Premier League
    "Arsenal": (51.557, -0.106), "Aston Villa": (52.509, -1.885),
    "Bournemouth": (50.735, -1.838), "Brentford": (51.491, -0.293),
    "Brighton": (50.861, -0.083), "Burnley": (53.789, -2.23),
    "Cardiff": (51.473, -3.203), "Chelsea": (51.482, -0.191),
    "Coventry City": (52.448, -1.498), "Crystal Palace": (51.398, -0.086),
    "Everton": (53.439, -2.966), "Fulham": (51.475, -0.221),
    "Huddersfield": (53.654, -1.768), "Hull City": (53.746, -0.367),
    "Ipswich Town": (52.055, 1.161), "Leeds": (53.778, -1.572),
    "Leicester": (52.62, -1.142), "Liverpool": (53.431, -2.966),
    "Luton": (51.885, -0.436), "Man City": (53.483, -2.2),
    "Man United": (53.463, -2.291), "Middlesbrough": (54.578, -1.217),
    "Newcastle": (54.975, -1.614), "Norwich": (52.622, 1.309),
    "Nott'm Forest": (52.94, -1.137), "Sheffield United": (53.37, -1.471),
    "Southampton": (50.861, -1.391), "Stoke": (52.988, -2.176),
    "Sunderland": (54.914, -1.388), "Swansea": (51.642, -3.935),
    "Tottenham": (51.604, -0.066), "Watford": (51.65, -0.402),
    "West Brom": (52.509, -1.964), "West Ham": (51.539, 0.016),
    "Wolves": (52.59, -2.13),
    # LaLiga
    "Alaves": (42.847, -2.675), "Almeria": (36.839, -2.461),
    "Ath Bilbao": (43.264, -2.949), "Ath Madrid": (40.437, -3.599),
    "Barcelona": (41.387, 2.123), "Betis": (37.384, -5.971),
    "Cadiz": (36.529, -6.277), "Celta": (42.212, -8.74),
    "Eibar": (43.182, -2.476), "Elche": (38.269, -0.698),
    "Espanyol": (41.347, 2.075), "Getafe": (40.308, -3.714),
    "Girona": (41.979, 2.823), "Granada": (37.161, -3.598),
    "Huesca": (42.132, -0.424), "La Coruna": (43.371, -8.422),
    "Las Palmas": (28.101, -15.455), "Leganes": (40.328, -3.766),
    "Levante": (39.475, -0.375), "Malaga": (36.72, -4.419),
    "Mallorca": (39.59, 2.63), "Osasuna": (42.797, -1.637),
    "Oviedo": (43.361, -5.859), "Rayo Vallecano": (40.391, -3.658),
    "Real Madrid": (40.453, -3.688), "Real Sociedad": (43.301, -1.974),
    "Santander": (43.462, -3.804), "Sevilla": (37.384, -5.971),
    "Sp Gijon": (43.536, -5.637), "Valencia": (39.475, -0.375),
    "Valladolid": (41.643, -4.729), "Villarreal": (39.944, -0.103),
    # Bundesliga
    "Augsburg": (48.324, 10.886), "Bayern Munich": (48.219, 11.625),
    "Bielefeld": (52.032, 8.517), "Bochum": (51.484, 7.068),
    "Darmstadt": (49.872, 8.654), "Dortmund": (51.493, 7.452),
    "Ein Frankfurt": (50.068, 8.645), "Elversberg": (49.316, 7.142),
    "FC Koln": (50.933, 6.875), "Fortuna Dusseldorf": (51.261, 6.733),
    "Freiburg": (47.999, 7.893), "Greuther Furth": (49.487, 10.999),
    "Hamburg": (53.587, 9.899), "Hannover": (52.36, 9.731),
    "Heidenheim": (48.678, 10.154), "Hertha": (52.515, 13.24),
    "Hoffenheim": (49.239, 8.885), "Holstein Kiel": (54.343, 10.123),
    "Ingolstadt": (48.746, 11.484), "Leverkusen": (51.038, 6.979),
    "M'gladbach": (51.174, 6.383), "Mainz": (49.984, 8.224),
    "Nurnberg": (49.426, 11.125), "Paderborn": (51.719, 8.747),
    "RB Leipzig": (51.346, 12.348), "Schalke 04": (51.554, 7.068),
    "St Pauli": (53.554, 9.917), "Stuttgart": (48.792, 9.232),
    "Union Berlin": (52.457, 13.568), "Werder Bremen": (53.066, 8.837),
    "Wolfsburg": (52.428, 10.804),
    # Serie A
    "Atalanta": (45.709, 9.681), "Benevento": (41.117, 14.782),
    "Bologna": (44.492, 11.309), "Brescia": (45.571, 10.237),
    "Cagliari": (39.2, 9.136), "Carpi": (44.784, 10.885),
    "Chievo": (45.435, 10.969), "Como": (45.814, 9.077),
    "Cremonese": (45.142, 10.049), "Crotone": (39.08, 17.127),
    "Empoli": (43.719, 10.947), "Fiorentina": (43.781, 11.283),
    "Frosinone": (41.634, 13.324), "Genoa": (44.416, 8.952),
    "Inter": (45.478, 9.124), "Juventus": (45.109, 7.641),
    "Lazio": (41.934, 12.454), "Lecce": (40.365, 18.201),
    "Milan": (45.478, 9.124), "Monza": (45.615, 9.209),
    "Napoli": (40.827, 14.193), "Palermo": (38.153, 13.342),
    "Parma": (44.791, 10.335), "Pescara": (42.455, 14.23),
    "Pisa": (43.727, 10.415), "Roma": (41.934, 12.454),
    "Salernitana": (40.679, 14.834), "Sampdoria": (44.416, 8.952),
    "Sassuolo": (44.698, 10.832), "Spal": (44.84, 11.608),
    "Spezia": (44.101, 9.81), "Torino": (45.041, 7.65),
    "Udinese": (46.075, 13.212), "Venezia": (45.475, 12.372),
    "Verona": (45.435, 10.969),
    # Ligue 1
    "Ajaccio": (41.931, 8.777), "Ajaccio GFCO": (41.946, 8.755),
    "Amiens": (49.894, 2.263), "Angers": (47.461, -0.53),
    "Auxerre": (47.796, 3.583), "Bastia": (42.651, 9.442),
    "Bordeaux": (44.897, -0.562), "Brest": (48.39, -4.486),
    "Caen": (49.179, -0.397), "Clermont": (45.781, 3.118),
    "Dijon": (47.324, 5.068), "Guingamp": (48.566, -3.164),
    "Le Havre": (49.494, 0.107), "Le Mans": (48.007, 0.199),
    "Lens": (50.433, 2.814), "Lille": (50.612, 3.13),
    "Lorient": (47.748, -3.366), "Lyon": (45.766, 4.981),
    "Marseille": (43.269, 5.396), "Metz": (49.108, 6.169),
    "Monaco": (43.728, 7.415), "Montpellier": (43.613, 3.807),
    "Nancy": (48.695, 6.211), "Nantes": (47.256, -1.525),
    "Nice": (43.703, 7.266), "Nimes": (43.816, 4.359),
    "Paris FC": (48.841, 2.379), "Paris SG": (48.841, 2.253),
    "Reims": (49.26, 4.026), "Rennes": (48.107, -1.643),
    "St Etienne": (45.461, 4.39), "Strasbourg": (48.56, 7.755),
    "Toulouse": (43.583, 1.434), "Troyes": (48.298, 4.079),
}


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


# ----------------------------------------------------------------------------
# ClubElo-style ratings with inter-season mean reversion and promoted prior.
# ----------------------------------------------------------------------------
ELO_START = 1500.0
ELO_PROMOTED_START = 1400.0
ELO_SEASON_PERSIST = 0.75
ELO_K = 20.0
ELO_HOME_BONUS = 100.0


def elo_update(rh: float, ra: float, hg: int, ag: int) -> tuple[float, float]:
    exp_h = 1.0 / (1.0 + 10.0 ** (-(rh + ELO_HOME_BONUS - ra) / 400.0))
    res = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
    g = 1.0 if hg == ag else math.sqrt(abs(hg - ag))
    delta = ELO_K * g * (res - exp_h)
    return rh + delta, ra - delta


# ----------------------------------------------------------------------------
# Constantinou & Fenton (2013) dynamic Pi-ratings.
# ----------------------------------------------------------------------------
PI_C = 3.0
PI_LAMBDA = 0.035
PI_GAMMA = 0.70


class PiRatings:
    """Separate home/away ability ratings updated sequentially per match."""

    def __init__(self, c: float = PI_C, lam: float = PI_LAMBDA,
                 gamma: float = PI_GAMMA) -> None:
        self.c = c
        self.lam = lam
        self.gamma = gamma
        self.ratings: dict[str, tuple[float, float]] = {}

    def get(self, home: str, away: str) -> tuple[float, float, float]:
        """Pre-match (pi_home, pi_away, pi_diff) strictly before result."""
        pi_h = self.ratings.get(home, (0.0, 0.0))[0]
        pi_a = self.ratings.get(away, (0.0, 0.0))[1]
        return float(pi_h), float(pi_a), float(pi_h - pi_a)

    def _expected_gd(self, rating: float) -> float:
        sign = 1.0 if rating >= 0.0 else -1.0
        return sign * (10.0 ** (abs(rating) / self.c) - 1.0)

    def update(self, home: str, away: str, hg: int, ag: int, weight: float = 1.0) -> None:
        rh_h, rh_a = self.ratings.get(home, (0.0, 0.0))
        ra_h, ra_a = self.ratings.get(away, (0.0, 0.0))
        exp_diff = self._expected_gd(rh_h) - self._expected_gd(ra_a)
        obs_diff = float(hg - ag)
        psi = self.c * math.log10(1.0 + abs(obs_diff - exp_diff))
        psi_h = psi if exp_diff < obs_diff else (-psi if exp_diff > obs_diff else 0.0)
        psi_a = -psi_h
        eff_lam = self.lam * float(weight)
        self.ratings[home] = (rh_h + eff_lam * psi_h, rh_a + self.gamma * eff_lam * psi_h)
        self.ratings[away] = (ra_h + self.gamma * eff_lam * psi_a, ra_a + eff_lam * psi_a)


# ----------------------------------------------------------------------------
# Causal online opponent-adjusted attack & defense ratings (goals, SoT,
# Wheatcroft 2020/2021 GAP corners, and calibrated xG proxy).
# ----------------------------------------------------------------------------
OPP_ADJ_LR = {"goals": 0.06, "sot": 0.08, "corners": 0.08, "xg_proxy": 0.08}
OPP_BASELINES = {
    "goals": (1.50, 1.20),
    "sot": (4.80, 3.80),
    "corners": (5.50, 4.50),
    "xg_proxy": (1.50, 1.20),
}
OPP_PRIOR_WEIGHT = 10.0
OPP_SEASON_PERSIST = 0.75


class OnlineOpponentAdjustedRatings:
    """Chronological residual attack/defense ratings (higher def = stronger)."""

    def __init__(self) -> None:
        self.att: dict[str, dict[str, float]] = {m: {} for m in OPP_ADJ_LR}
        self.dfn: dict[str, dict[str, float]] = {m: {} for m in OPP_ADJ_LR}
        self._sum_h: dict[str, float] = {m: 0.0 for m in OPP_ADJ_LR}
        self._sum_a: dict[str, float] = {m: 0.0 for m in OPP_ADJ_LR}
        self._cnt: dict[str, int] = {m: 0 for m in OPP_ADJ_LR}

    def on_season_change(self, active_teams: set[str]) -> None:
        for m in OPP_ADJ_LR:
            for t in list(self.att[m]):
                if t in active_teams:
                    self.att[m][t] *= OPP_SEASON_PERSIST
                    self.dfn[m][t] *= OPP_SEASON_PERSIST
                else:
                    self.att[m][t] = 0.0
                    self.dfn[m][t] = 0.0

    def _baselines(self, metric: str) -> tuple[float, float]:
        p_h, p_a = OPP_BASELINES[metric]
        n = self._cnt[metric]
        mu_h = (OPP_PRIOR_WEIGHT * p_h + self._sum_h[metric]) / (OPP_PRIOR_WEIGHT + n)
        mu_a = (OPP_PRIOR_WEIGHT * p_a + self._sum_a[metric]) / (OPP_PRIOR_WEIGHT + n)
        return mu_h, mu_a

    def get(self, home: str, away: str) -> dict[str, float]:
        return {
            "h_opp_att_goals": float(self.att["goals"].get(home, 0.0)),
            "h_opp_def_goals": float(self.dfn["goals"].get(home, 0.0)),
            "a_opp_att_goals": float(self.att["goals"].get(away, 0.0)),
            "a_opp_def_goals": float(self.dfn["goals"].get(away, 0.0)),
            "h_opp_att_sot": float(self.att["sot"].get(home, 0.0)),
            "h_opp_def_sot": float(self.dfn["sot"].get(home, 0.0)),
            "a_opp_att_sot": float(self.att["sot"].get(away, 0.0)),
            "a_opp_def_sot": float(self.dfn["sot"].get(away, 0.0)),
            "h_gap_att_corners": float(self.att["corners"].get(home, 0.0)),
            "h_gap_def_corners": float(self.dfn["corners"].get(home, 0.0)),
            "a_gap_att_corners": float(self.att["corners"].get(away, 0.0)),
            "a_gap_def_corners": float(self.dfn["corners"].get(away, 0.0)),
            "h_opp_att_xg": float(self.att["xg_proxy"].get(home, 0.0)),
            "h_opp_def_xg": float(self.dfn["xg_proxy"].get(home, 0.0)),
            "a_opp_att_xg": float(self.att["xg_proxy"].get(away, 0.0)),
            "a_opp_def_xg": float(self.dfn["xg_proxy"].get(away, 0.0)),
        }

    def update(self, home: str, away: str,
               vals_h: dict[str, float | None],
               vals_a: dict[str, float | None],
               weight: float = 1.0) -> None:
        for m, lr in OPP_ADJ_LR.items():
            yh, ya = vals_h.get(m), vals_a.get(m)
            if yh is None or ya is None:
                continue
            mu_h, mu_a = self._baselines(m)
            ah = self.att[m].get(home, 0.0)
            dh = self.dfn[m].get(home, 0.0)
            aa = self.att[m].get(away, 0.0)
            da = self.dfn[m].get(away, 0.0)
            exp_h = max(0.1, mu_h + ah - da)
            exp_a = max(0.1, mu_a + aa - dh)
            err_h = float(yh) - exp_h
            err_a = float(ya) - exp_a
            eff_lr = lr * float(weight)
            self.att[m][home] = ah + eff_lr * err_h
            self.dfn[m][away] = da - eff_lr * err_h
            self.att[m][away] = aa + eff_lr * err_a
            self.dfn[m][home] = dh - eff_lr * err_a
            self._sum_h[m] += float(yh)
            self._sum_a[m] += float(ya)
            self._cnt[m] += 1


class CausalXGCalibrator:
    """Strictly causal online Ridge shot-to-goal model per league.

    Features: [intercept, sot, off_target_shots, corners, is_home] -> goals.
    Shrunk toward domain weights so xg_proxy stays consistent across 2015-2026
    without jumping in scale when real HxG arrives in 2026.
    """

    PRIOR_W = np.array([0.05, 0.22, 0.03, 0.02, 0.12], dtype=float)

    def __init__(self, ridge: float = 200.0) -> None:
        self.ridge = float(ridge)
        self.xtx = self.ridge * np.eye(5, dtype=float)
        self.xty = self.ridge * self.PRIOR_W.copy()
        self._w = self.PRIOR_W.copy()

    @staticmethod
    def _vec(shots: float, sot: float, corners: float | None, is_home: bool) -> np.ndarray:
        sot_f = max(0.0, float(sot))
        off_target = max(0.0, float(shots) - sot_f)
        c_f = max(0.0, float(corners)) if corners is not None and not pd.isna(corners) else 5.0
        return np.array([1.0, sot_f, off_target, c_f, 1.0 if is_home else 0.0], dtype=float)

    def predict(
        self,
        shots: float | None,
        sot: float | None,
        corners: float | None,
        is_home: bool,
    ) -> float | None:
        if shots is None or sot is None or pd.isna(shots) or pd.isna(sot):
            return None
        val = float(self._vec(float(shots), float(sot), corners, is_home) @ self._w)
        return float(np.clip(val, 0.05, 5.5))

    def update(
        self,
        shots: float | None,
        sot: float | None,
        corners: float | None,
        is_home: bool,
        goals: int | float,
    ) -> None:
        if shots is None or sot is None or pd.isna(shots) or pd.isna(sot):
            return
        x = self._vec(float(shots), float(sot), corners, is_home)
        self.xtx += np.outer(x, x)
        self.xty += x * float(goals)
        self._w = np.linalg.solve(self.xtx, self.xty)


# ----------------------------------------------------------------------------
# De-vigged market odds from raw football-data.co.uk CSVs using Shin's method
# (Strumbelj 2014). Priority: BFECH -> PSCH -> AvgCH -> B365CH -> B365H.
# Emitted solely as external benchmark columns (bench_odds_*), excluded from ML.
# ----------------------------------------------------------------------------
ODDS_TRIOS = (
    ("BFECH", "BFECD", "BFECA"),
    ("PSCH", "PSCD", "PSCA"),
    ("AvgCH", "AvgCD", "AvgCA"),
    ("B365CH", "B365CD", "B365CA"),
    ("B365H", "B365D", "B365A"),
)
ODDS_COLS = tuple(c for trio in ODDS_TRIOS for c in trio)


def shin_devig(odds: tuple[float, float, float] | list[float]) -> tuple[float, float, float]:
    """Convert decimal 1X2 odds to Shin de-vigged probabilities (Strumbelj 2014)."""
    inv = np.array([1.0 / float(o) for o in odds], dtype=float)
    s = float(inv.sum())
    if s <= 1.0 + 1e-12:
        p = inv / s
        return float(p[0]), float(p[1]), float(p[2])

    inv2_over_s = (inv * inv) / s

    def _sum_minus_one(z: float) -> float:
        denom = 2.0 * (1.0 - z)
        p = (np.sqrt(z * z + 4.0 * (1.0 - z) * inv2_over_s) - z) / denom
        return float(p.sum() - 1.0)

    hi = 1.0 - 1e-12
    if _sum_minus_one(0.0) > 0.0 and _sum_minus_one(hi) < 0.0:
        z_star = float(brentq(_sum_minus_one, 0.0, hi))
        denom = 2.0 * (1.0 - z_star)
        p = (np.sqrt(z_star * z_star + 4.0 * (1.0 - z_star) * inv2_over_s) - z_star) / denom
        p = p / p.sum()
    else:
        p = inv / s
    return float(p[0]), float(p[1]), float(p[2])


def load_devigged_odds(league: str) -> dict[tuple[str, str, str], tuple[float, float, float]]:
    """(home, away, date) -> Shin de-vigged (p_home, p_draw, p_away)."""
    out: dict[tuple[str, str, str], tuple[float, float, float]] = {}
    wanted = {"Date", "HomeTeam", "AwayTeam", *ODDS_COLS}
    for path in sorted(settings.raw_dir.glob(f"csv_{league}_20*.csv")):
        try:
            raw = pd.read_csv(path, usecols=lambda c: c in wanted)
        except (ValueError, FileNotFoundError):
            continue
        if not {"Date", "HomeTeam", "AwayTeam"}.issubset(raw.columns):
            continue
        raw = raw.dropna(subset=["Date", "HomeTeam", "AwayTeam"]).copy()
        for c in ODDS_COLS:
            if c not in raw.columns:
                raw[c] = np.nan
        raw["datestr"] = pd.to_datetime(
            raw["Date"], dayfirst=True, format="mixed", errors="coerce"
        ).dt.date.astype(str)
        raw["home"] = raw["HomeTeam"].map(lambda t: canonicalize(str(t), league, "csv"))
        raw["away"] = raw["AwayTeam"].map(lambda t: canonicalize(str(t), league, "csv"))
        for r in raw.itertuples(index=False):
            if r.datestr == "NaT":
                continue
            chosen = None
            for c_h, c_d, c_a in ODDS_TRIOS:
                trio = (getattr(r, c_h), getattr(r, c_d), getattr(r, c_a))
                if all(pd.notna(v) for v in trio) and all(float(v) > 1.0 for v in trio):
                    chosen = trio
                    break
            if chosen is None:
                continue
            out[(r.home, r.away, r.datestr)] = shin_devig(chosen)
    log.info("odds_loaded", league=league, n=len(out))
    return out


RAW_EXTRA_STAT_COLS = ("HC", "AC", "HxG", "AxG")


def load_raw_match_stats(league: str) -> dict[tuple[str, str, str], dict[str, float | None]]:
    """Fallback loader for HC/AC/HxG/AxG from data/raw/csv_{league}_20*.csv."""
    out: dict[tuple[str, str, str], dict[str, float | None]] = {}
    wanted = {"Date", "HomeTeam", "AwayTeam", *RAW_EXTRA_STAT_COLS}
    for path in sorted(settings.raw_dir.glob(f"csv_{league}_20*.csv")):
        try:
            raw = pd.read_csv(path, usecols=lambda c: c in wanted)
        except (ValueError, FileNotFoundError):
            continue
        if not {"Date", "HomeTeam", "AwayTeam"}.issubset(raw.columns):
            continue
        raw = raw.dropna(subset=["Date", "HomeTeam", "AwayTeam"]).copy()
        for c in RAW_EXTRA_STAT_COLS:
            if c not in raw.columns:
                raw[c] = np.nan
        raw["datestr"] = pd.to_datetime(
            raw["Date"], dayfirst=True, format="mixed", errors="coerce"
        ).dt.date.astype(str)
        raw["home"] = raw["HomeTeam"].map(lambda t: canonicalize(str(t), league, "csv"))
        raw["away"] = raw["AwayTeam"].map(lambda t: canonicalize(str(t), league, "csv"))
        for r in raw.itertuples(index=False):
            if r.datestr == "NaT":
                continue
            out[(r.home, r.away, r.datestr)] = {
                "hc": None if pd.isna(r.HC) else float(r.HC),
                "ac": None if pd.isna(r.AC) else float(r.AC),
                "hxg": None if pd.isna(r.HxG) else float(r.HxG),
                "axg": None if pd.isna(r.AxG) else float(r.AxG),
            }
    return out


def compute_xg_proxy(
    shots: float | None,
    sot: float | None,
    corners: float | None,
    real_xg: float | None = None,
    calibrator: CausalXGCalibrator | None = None,
    is_home: bool = True,
) -> float | None:
    """Causal shot-to-goal xG proxy (uses CausalXGCalibrator when provided)."""
    if calibrator is not None:
        return calibrator.predict(shots, sot, corners, is_home=is_home)
    if real_xg is not None and not pd.isna(real_xg):
        return float(real_xg)
    if shots is not None and sot is not None:
        c = float(corners) if corners is not None else 0.0
        return 0.05 * float(shots) + 0.15 * float(sot) + 0.02 * c
    return None


# Model feature columns: everything the GBM / GLM trains on.
# Bench odds and ctx_* context columns are strictly excluded.
EXTRA_MODEL_COLS = [
    "h2h_edge", "h2h_recent_edge", "h2h_venue_edge", "h2h_meetings",
    "elo_diff", "pi_home", "pi_away", "pi_diff", "rest_diff", "stakes_diff",
]

NON_MODEL_PREFIXES = ("odds_", "bench_odds_", "ctx_", "h_injury_drag_", "a_injury_drag_")
NON_MODEL_EXACT = {
    "h_key_absences", "a_key_absences", "injury_drag_diff", "effective_elo_diff",
}

DOMAIN_PRIORS: dict[str, float] = {
    "ppg": 1.35, "gf": 1.35, "ga": 1.35,
    "cs_rate": 0.28, "fts_rate": 0.28,
    "home_ppg": 1.60, "away_ppg": 1.10,
    "home_gf": 1.55, "home_ga": 1.15,
    "away_gf": 1.15, "away_ga": 1.55,
    "shots": 12.5, "shots_conc": 12.5, "sot": 4.3, "shot_diff": 0.0,
    "corners": 5.0, "corners_conc": 5.0, "corner_diff": 0.0,
    "xg_proxy": 1.35, "xga_proxy": 1.35, "fouls": 11.5, "cards": 2.0,
}

NEUTRAL_DEFAULTS: dict[str, float] = {
    "h_squad_top3_ga_l5": SQUAD_TOP3_GA_DEFAULT,
    "a_squad_top3_ga_l5": SQUAD_TOP3_GA_DEFAULT,
    "h_squad_avail": 0.0,
    "a_squad_avail": 0.0,
}


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.columns
        if c not in NON_MODEL_EXACT
        and not c.startswith(NON_MODEL_PREFIXES)
        and ((c.startswith(("h_", "a_")) and c != "h2h_edge") or c in EXTRA_MODEL_COLS)
    ]


class OnlineLeagueStats:
    """Strictly causal expanding league averages for EB shrinkage & cold start."""

    def __init__(self) -> None:
        self.sums: dict[str, float] = {k: 0.0 for k in DOMAIN_PRIORS}
        self.cnts: dict[str, int] = {k: 0 for k in DOMAIN_PRIORS}

    def priors(self) -> dict[str, float]:
        return {
            k: (self.sums[k] / self.cnts[k]) if self.cnts[k] > 0 else DOMAIN_PRIORS[k]
            for k in DOMAIN_PRIORS
        }

    def _obs(self, key: str, val: float | None) -> None:
        if val is None or pd.isna(val):
            return
        self.sums[key] += float(val)
        self.cnts[key] += 1

    def update(self, hg: int, ag: int, h_stats: dict, a_stats: dict) -> None:
        h_pts = 3.0 if hg > ag else (1.0 if hg == ag else 0.0)
        a_pts = 3.0 if ag > hg else (1.0 if hg == ag else 0.0)
        self._obs("ppg", h_pts)
        self._obs("ppg", a_pts)
        self._obs("gf", float(hg))
        self._obs("gf", float(ag))
        self._obs("ga", float(ag))
        self._obs("ga", float(hg))
        self._obs("cs_rate", 1.0 if ag == 0 else 0.0)
        self._obs("cs_rate", 1.0 if hg == 0 else 0.0)
        self._obs("fts_rate", 1.0 if hg == 0 else 0.0)
        self._obs("fts_rate", 1.0 if ag == 0 else 0.0)
        self._obs("home_ppg", h_pts)
        self._obs("away_ppg", a_pts)
        self._obs("home_gf", float(hg))
        self._obs("home_ga", float(ag))
        self._obs("away_gf", float(ag))
        self._obs("away_ga", float(hg))
        for st in (h_stats, a_stats):
            for k in ("shots", "shots_conc", "sot", "shot_diff",
                      "corners", "corners_conc", "corner_diff",
                      "xg_proxy", "xga_proxy", "fouls", "cards"):
                self._obs(k, st.get(k))


# ----------------------------------------------------------------------------
# TeamHistory: 5-match short form + season-bounded EB shrinkage (K=6)
# + cross-season EWMA (half-life=15 matches).
# ----------------------------------------------------------------------------
EWMA_METRICS = (
    "gf", "ga", "shots", "sot", "corners", "shot_diff", "corner_diff",
    "xg_proxy", "xga_proxy",
)


def _infer_season(datestr: str) -> str:
    y = int(datestr[:4])
    m = int(datestr[5:7])
    return str(y if m >= 8 else y - 1)


class TeamHistory:
    """Chronological match history for one team; features read shift(1)."""

    def __init__(self) -> None:
        self.matches: list[dict] = []
        self.current_season: str | None = None
        self.season_matches: list[dict] = []
        self.prev_season_matches: list[dict] = []
        self.ewma: dict[str, float] = {}

    def add(
        self,
        date: str,
        venue: str,
        gf: int,
        ga: int,
        stats: dict,
        opp: str,
        season: str | None = None,
        league_priors: dict[str, float] | None = None,
    ) -> None:
        priors = league_priors or DOMAIN_PRIORS
        seas = str(season) if season is not None else _infer_season(date)
        if self.current_season is not None and seas != self.current_season:
            self.prev_season_matches = self.season_matches
            self.season_matches = []
        self.current_season = seas

        if gf > ga:
            w, d, l = 1, 0, 0
        elif gf == ga:
            w, d, l = 0, 1, 0
        else:
            w, d, l = 0, 0, 1
        pts = float(w * 3 + d)

        enriched = dict(stats)
        if "shot_diff" not in enriched:
            s_for = enriched.get("shots")
            s_ag = enriched.get("shots_conc")
            enriched["shot_diff"] = (
                (float(s_for) - float(s_ag))
                if s_for is not None and s_ag is not None else None
            )
        if "corner_diff" not in enriched:
            c_for = enriched.get("corners")
            c_ag = enriched.get("corners_conc")
            enriched["corner_diff"] = (
                (float(c_for) - float(c_ag))
                if c_for is not None and c_ag is not None else None
            )
        if "xg_proxy" not in enriched:
            real_xg = enriched.get("real_xg")
            if real_xg is None or pd.isna(real_xg):
                real_xg = enriched.get("xg")
            enriched["xg_proxy"] = compute_xg_proxy(
                enriched.get("shots"), enriched.get("sot"),
                enriched.get("corners"), real_xg,
            )

        rec = {
            "date": date, "season": seas, "venue": venue,
            "gf": gf, "ga": ga, "w": w, "d": d, "l": l, "pts": pts,
            "cs": 1.0 if ga == 0 else 0.0,
            "fts": 1.0 if gf == 0 else 0.0,
            "opp": opp, **enriched,
        }
        self.matches.append(rec)
        self.season_matches.append(rec)

        for key in EWMA_METRICS:
            val = rec.get(key)
            if val is None or pd.isna(val):
                continue
            prev = self.ewma.get(key, priors[key])
            self.ewma[key] = (1.0 - EWMA_ALPHA) * prev + EWMA_ALPHA * float(val)

    def _last(self, n: int) -> list[dict]:
        return self.matches[-n:] if n else []

    @staticmethod
    def _eb_rate(vals: list[float], prev_vals: list[float],
                 lg_mean: float, k: float = EB_PRIOR_WEIGHT) -> float:
        if prev_vals:
            prior = (len(prev_vals) * (sum(prev_vals) / len(prev_vals)) + k * lg_mean) / (len(prev_vals) + k)
        else:
            prior = lg_mean
        if not vals:
            return float(prior)
        return float((k * prior + sum(vals)) / (k + len(vals)))

    def features(
        self,
        league_priors: dict[str, float] | None = None,
        cur_season: str | None = None,
    ) -> dict[str, float]:
        m = self.matches
        if not m and league_priors is None:
            return {}

        priors = league_priors or DOMAIN_PRIORS
        feats: dict[str, float] = {}

        if m:
            last5 = self._last(FORM_WINDOW)
            feats["w5"] = sum(x["w"] for x in last5)
            feats["d5"] = sum(x["d"] for x in last5)
            feats["l5"] = sum(x["l"] for x in last5)
            feats["gf5"] = sum(x["gf"] for x in last5)
            feats["ga5"] = sum(x["ga"] for x in last5)
            feats["ppg_l5"] = (feats["w5"] * 3 + feats["d5"]) / max(len(last5), 1)
            feats["gf_pg_l5"] = feats["gf5"] / max(len(last5), 1)
            feats["ga_pg_l5"] = feats["ga5"] / max(len(last5), 1)
        else:
            feats["w5"] = 0.0
            feats["d5"] = 0.0
            feats["l5"] = 0.0
            feats["gf5"] = 0.0
            feats["ga5"] = 0.0
            feats["ppg_l5"] = priors["ppg"]
            feats["gf_pg_l5"] = priors["gf"]
            feats["ga_pg_l5"] = priors["ga"]

        # Resolve active season vs prior season strictly without cross-season leak.
        if cur_season is not None and self.current_season is not None and str(cur_season) != self.current_season:
            seas_m: list[dict] = []
            prev_m: list[dict] = self.season_matches
        else:
            seas_m = self.season_matches
            prev_m = self.prev_season_matches

        def _vals(records: list[dict], key: str, venue: str | None = None) -> list[float]:
            out: list[float] = []
            for r in records:
                if venue is not None and r["venue"] != venue:
                    continue
                v = r.get(key)
                if v is not None and not pd.isna(v):
                    out.append(float(v))
            return out

        # Raw season-to-date metrics (kept for TeamHistory / build_site display).
        ns = len(seas_m)
        if ns > 0:
            feats["ppg"] = sum(x["pts"] for x in seas_m) / ns
            feats["gf_pg"] = sum(x["gf"] for x in seas_m) / ns
            feats["ga_pg"] = sum(x["ga"] for x in seas_m) / ns
            home_s = [x for x in seas_m if x["venue"] == "H"]
            away_s = [x for x in seas_m if x["venue"] == "A"]
            feats["home_ppg"] = (sum(x["pts"] for x in home_s) / len(home_s)) if home_s else feats["ppg"]
            feats["away_ppg"] = (sum(x["pts"] for x in away_s) / len(away_s)) if away_s else feats["ppg"]
            feats["home_gf_pg"] = (sum(x["gf"] for x in home_s) / len(home_s)) if home_s else feats["gf_pg"]
            feats["home_ga_pg"] = (sum(x["ga"] for x in home_s) / len(home_s)) if home_s else feats["ga_pg"]
            feats["away_gf_pg"] = (sum(x["gf"] for x in away_s) / len(away_s)) if away_s else feats["gf_pg"]
            feats["away_ga_pg"] = (sum(x["ga"] for x in away_s) / len(away_s)) if away_s else feats["ga_pg"]
            feats["cs_rate"] = sum(x["cs"] for x in seas_m) / ns
            feats["fts_rate"] = sum(x["fts"] for x in seas_m) / ns
            for key in ("shots", "shots_conc", "sot", "fouls", "cards",
                        "corners", "corners_conc", "xg_proxy"):
                vs = _vals(seas_m, key)
                feats[f"{key}_pg"] = (sum(vs) / len(vs)) if vs else np.nan
            feats["shot_diff_pg"] = (
                (feats["shots_pg"] - feats["shots_conc_pg"])
                if not (np.isnan(feats["shots_pg"]) or np.isnan(feats["shots_conc_pg"])) else np.nan
            )
            feats["corner_diff_pg"] = (
                (feats["corners_pg"] - feats["corners_conc_pg"])
                if not (np.isnan(feats["corners_pg"]) or np.isnan(feats["corners_conc_pg"])) else np.nan
            )
        else:
            feats["ppg"] = priors["ppg"]
            feats["gf_pg"] = priors["gf"]
            feats["ga_pg"] = priors["ga"]
            feats["home_ppg"] = priors["home_ppg"]
            feats["away_ppg"] = priors["away_ppg"]
            feats["home_gf_pg"] = priors["home_gf"]
            feats["home_ga_pg"] = priors["home_ga"]
            feats["away_gf_pg"] = priors["away_gf"]
            feats["away_ga_pg"] = priors["away_ga"]
            feats["cs_rate"] = priors["cs_rate"]
            feats["fts_rate"] = priors["fts_rate"]
            for key in ("shots", "shots_conc", "sot", "fouls", "cards",
                        "corners", "corners_conc", "xg_proxy"):
                feats[f"{key}_pg"] = np.nan
            feats["shot_diff_pg"] = np.nan
            feats["corner_diff_pg"] = np.nan

        # Empirical-Bayes season-to-date shrunk rates (prior weight K=6).
        for rec_key, feat_key in (
            ("pts", "ppg"), ("gf", "gf"), ("ga", "ga"),
            ("cs", "cs_rate"), ("fts", "fts_rate"),
            ("shots", "shots"), ("shots_conc", "shots_conc"), ("sot", "sot"),
            ("shot_diff", "shot_diff"), ("corners", "corners"),
            ("corners_conc", "corners_conc"), ("corner_diff", "corner_diff"),
            ("xg_proxy", "xg_proxy"), ("xga_proxy", "xga_proxy"),
            ("fouls", "fouls"), ("cards", "cards"),
        ):
            feats[f"{feat_key}_eb"] = self._eb_rate(
                _vals(seas_m, rec_key), _vals(prev_m, rec_key), priors[feat_key],
            )

        for venue_code, prefix_v in (("H", "home"), ("A", "away")):
            for rec_key, stat_key in (("pts", "ppg"), ("gf", "gf"), ("ga", "ga")):
                k_name = f"{prefix_v}_{stat_key}"
                feats[f"{k_name}_eb"] = self._eb_rate(
                    _vals(seas_m, rec_key, venue=venue_code),
                    _vals(prev_m, rec_key, venue=venue_code),
                    priors[k_name],
                )

        # Cross-season EWMA (half-life = 15 matches) + finishing/defensive residuals.
        for key in EWMA_METRICS:
            feats[f"{key}_ewma"] = float(self.ewma.get(key, priors[key]))
        feats["fin_resid_ewma"] = float(feats["gf_ewma"] - feats["xg_proxy_ewma"])
        feats["def_resid_ewma"] = float(feats["ga_ewma"] - feats["xga_proxy_ewma"])

        if not m:
            feats["momentum"] = 0.0
        elif league_priors is not None:
            feats["momentum"] = float(feats["ppg_l5"] - feats["ppg_eb"])
        else:
            feats["momentum"] = float(feats["ppg_l5"] - feats["ppg"])

        return feats


def _load_competition_jsonl(filename: str, finished_only: bool = False) -> dict[str, list[dict]]:
    """Load competition JSONL (UCL/UEL or cups) grouped per team and sorted by date."""
    path = settings.data_dir / filename
    per_team: dict[str, list[dict]] = {}
    if not path.exists():
        return per_team
    for line in path.read_text().splitlines():
        try:
            fx = json.loads(line)
        except json.JSONDecodeError:
            continue
        is_fin = fx.get("status") == "finished" and fx.get("home_goals") is not None and fx.get("away_goals") is not None
        if finished_only and not is_fin:
            continue
        dt = str(fx.get("date") or "")[:10]
        if not dt:
            continue
        for side, gf_key, ga_key in (("home", "home_goals", "away_goals"),
                                     ("away", "away_goals", "home_goals")):
            team = fx[side]
            rec: dict = {"date": dt, "is_away": side == "away"}
            if is_fin:
                gf, ga = int(fx[gf_key]), int(fx[ga_key])
                rec["gf"] = gf
                rec["ga"] = ga
                rec["pts"] = 3 if gf > ga else (1 if gf == ga else 0)
            per_team.setdefault(team, []).append(rec)
    for v in per_team.values():
        v.sort(key=lambda x: x["date"])
    return per_team


def load_european() -> dict[str, list[dict]]:
    """Per-team finished European fixture history from the accumulated jsonl."""
    return _load_competition_jsonl("european_fixtures.jsonl", finished_only=True)


def load_european_calendar() -> dict[str, list[dict]]:
    """All (finished + scheduled) UCL/UEL dates per team."""
    return _load_competition_jsonl("european_fixtures.jsonl", finished_only=False)


def load_rest_calendar(finished_only: bool = False) -> dict[str, list[dict]]:
    """Combined UCL/UEL + UECL + major domestic cups for physical rest_days."""
    euro = _load_competition_jsonl("european_fixtures.jsonl", finished_only=finished_only)
    cups = _load_competition_jsonl("cup_fixtures.jsonl", finished_only=finished_only)
    if not cups:
        return euro
    merged: dict[str, list[dict]] = {t: list(v) for t, v in euro.items()}
    for team, entries in cups.items():
        merged.setdefault(team, []).extend(entries)
    for v in merged.values():
        v.sort(key=lambda x: x["date"])
    return merged


def load_squad_match_history(league: str) -> dict[str, list[dict]]:
    """Chronological per-match top-player G+A and GK save stats from lineups parquet."""
    path = settings.data_dir / f"lineups_{league}.parquet"
    if not path.exists():
        return {}
    df = read_parquet(path)
    if df.empty:
        return {}
    out: dict[str, list[dict]] = {}
    for (team, datestr, eid), grp in df.groupby(["team", "date", "espn_id"]):
        player_ga = {
            str(r.player_name): int(getattr(r, "goals", 0) or 0) + int(getattr(r, "assists", 0) or 0)
            for r in grp.itertuples()
        }
        saves = int(grp["saves"].sum())
        faced = int(grp["shots_faced"].sum())
        if "ga_gk" in grp.columns:
            gk_mask = (grp["pos"] == "GK") | (grp["saves"] > 0) if "pos" in grp.columns else (grp["saves"] > 0)
            ga_gk = max(int(grp.loc[gk_mask, "ga_gk"].sum()), int(grp["ga_gk"].max()))
        else:
            ga_gk = 0
        faced_eff = faced if faced > 0 else (saves + ga_gk)
        out.setdefault(str(team), []).append({
            "date": str(datestr)[:10],
            "espn_id": str(eid),
            "player_ga": player_ga,
            "saves": saves,
            "shots_faced": faced_eff,
        })
    for v in out.values():
        v.sort(key=lambda x: (x["date"], x["espn_id"]))
    return out


def _squad_features_before(hist: list[dict], datestr: str) -> dict[str, float]:
    """Lagged top-3 attacker G+A and GK save % over the last 5 matches before datestr."""
    prior = [m for m in hist if m["date"] < datestr]
    if not prior:
        return {}
    last5 = prior[-FORM_WINDOW:]
    ga_totals: dict[str, int] = {}
    saves = faced = 0
    for m in last5:
        for p, v in m["player_ga"].items():
            ga_totals[p] = ga_totals.get(p, 0) + v
        saves += m["saves"]
        faced += m["shots_faced"]
    top3_ga = float(sum(sorted(ga_totals.values(), reverse=True)[:3]))
    return {
        "squad_top3_ga_l5": top3_ga,
        "gk_save_pct_l5": (saves / faced) if faced > 0 else np.nan,
    }


def load_injury_drags(league: str) -> dict[str, dict[str, float]]:
    """Per-team attacking and defensive injury drag factors from team_news_{league}.json.

    Returns dict mapping team -> {"drag_att": float, "drag_def": float, "key_absences": int}.
    Defaults to 0.0 drag and 0 absences if missing or for leagues without an injury feed.
    """
    path = settings.data_dir / f"team_news_{league}.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}
    out: dict[str, dict[str, float]] = {}
    for team, info in data.get("teams", {}).items():
        out[team] = {
            "drag_att": float(info.get("drag_att", 0.0)),
            "drag_def": float(info.get("drag_def", 0.0)),
            "key_absences": int(info.get("key_absences", 0)),
        }
    return out


def _load_team_news_payload(league: str) -> tuple[str | None, dict[str, dict]]:
    """Load full team_news_{league}.json payload for horizon/return-date gating."""
    path = settings.data_dir / f"team_news_{league}.json"
    if not path.exists():
        return None, {}
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None, {}
    fetched_raw = str(data.get("fetched_at") or "")[:10]
    fetched_date = None
    if len(fetched_raw) == 10:
        try:
            date.fromisoformat(fetched_raw)
            fetched_date = fetched_raw
        except ValueError:
            fetched_date = None
    return fetched_date, data.get("teams", {})


def _injury_horizon_weight(kickoff_str: str, ref_date: date) -> float:
    """Horizon gate: 1.0 within 7d, linear taper 8-21d, 0.0 beyond 21d."""
    horizon = (date.fromisoformat(kickoff_str) - ref_date).days
    if horizon <= INJURY_HORIZON_FULL_DAYS:
        return 1.0
    if horizon <= INJURY_HORIZON_MAX_DAYS:
        return (22.0 - float(horizon)) / 15.0
    return 0.0


def _gated_team_injury(
    team: str,
    info: dict,
    kickoff_str: str,
    horizon_w: float,
    squad_ctx: dict[str, list[dict]] | None,
) -> tuple[float, float, int]:
    """Apply horizon gating and expected_return < kickoff filtering."""
    if horizon_w <= 0.0 or not info:
        return 0.0, 0.0, 0

    all_entries = list(info.get("out", [])) + list(info.get("doubtful", []))
    if all_entries:
        active: list[dict] = []
        filtered_any = False
        for e in all_entries:
            ret = str(e.get("expected_return") or "")[:10]
            if len(ret) == 10 and ret < kickoff_str:
                filtered_any = True
                continue
            active.append(e)
        if filtered_any:
            if not active:
                return 0.0, 0.0, 0
            from .team_news import _compute_team_drags
            res = _compute_team_drags(
                [dict(e) for e in active], (squad_ctx or {}).get(team, []),
            )
            if len(res) not in (3, 4):
                raise ValueError(f"Unexpected _compute_team_drags return length: {len(res)}")
            key_abs, d_att, d_def = res[0], res[-2], res[-1]
            return float(d_att) * horizon_w, float(d_def) * horizon_w, int(key_abs)

    d_att = float(info.get("drag_att", 0.0)) * horizon_w
    d_def = float(info.get("drag_def", 0.0)) * horizon_w
    key_abs = int(info.get("key_absences", 0))
    return d_att, d_def, key_abs


def _extract_row_stats(
    fx,
    raw_stats_map: dict[tuple[str, str, str], dict[str, float | None]],
    datestr: str,
    home: str,
    away: str,
    xg_calibrator: CausalXGCalibrator | None = None,
) -> tuple[dict, dict, int]:
    """Build per-side match stats dicts plus red-card flag with raw CSV fallback."""
    def _num(v) -> float | None:
        return None if v is None or pd.isna(v) else float(v)

    hc = _num(fx.get("hc") if hasattr(fx, "get") else getattr(fx, "hc", None))
    ac = _num(fx.get("ac") if hasattr(fx, "get") else getattr(fx, "ac", None))
    hxg = _num(fx.get("hxg") if hasattr(fx, "get") else getattr(fx, "hxg", None))
    axg = _num(fx.get("axg") if hasattr(fx, "get") else getattr(fx, "axg", None))

    if hc is None or ac is None or hxg is None or axg is None:
        raw_rec = raw_stats_map.get((home, away, datestr))
        if raw_rec is None:
            dt = date.fromisoformat(datestr)
            for off in (-1, 1):
                raw_rec = raw_stats_map.get((home, away, (dt + timedelta(days=off)).isoformat()))
                if raw_rec is not None:
                    break
        if raw_rec is not None:
            if hc is None:
                hc = raw_rec.get("hc")
            if ac is None:
                ac = raw_rec.get("ac")
            if hxg is None:
                hxg = raw_rec.get("hxg")
            if axg is None:
                axg = raw_rec.get("axg")

    hs = _num(fx.get("hs"))
    as_ = _num(fx.get("as_"))
    hst = _num(fx.get("hst"))
    ast = _num(fx.get("ast"))
    hf = _num(fx.get("hf"))
    af = _num(fx.get("af"))
    hy, hr = _num(fx.get("hy")), _num(fx.get("hr"))
    ay, ar = _num(fx.get("ay")), _num(fx.get("ar"))
    h_cards = ((hy or 0.0) + (hr or 0.0) * 2.0) if (hy is not None or hr is not None) else None
    a_cards = ((ay or 0.0) + (ar or 0.0) * 2.0) if (ay is not None or ar is not None) else None
    has_red = 1 if ((hr or 0.0) > 0.0 or (ar or 0.0) > 0.0) else 0

    h_xg_p = compute_xg_proxy(hs, hst, hc, real_xg=None if xg_calibrator else hxg,
                              calibrator=xg_calibrator, is_home=True)
    a_xg_p = compute_xg_proxy(as_, ast, ac, real_xg=None if xg_calibrator else axg,
                              calibrator=xg_calibrator, is_home=False)

    h_stats = {
        "shots": hs, "shots_conc": as_, "sot": hst,
        "corners": hc, "corners_conc": ac,
        "shot_diff": (hs - as_) if (hs is not None and as_ is not None) else None,
        "corner_diff": (hc - ac) if (hc is not None and ac is not None) else None,
        "real_xg": hxg,
        "xg_proxy": h_xg_p,
        "xga_proxy": a_xg_p,
        "fouls": hf, "cards": h_cards,
    }
    a_stats = {
        "shots": as_, "shots_conc": hs, "sot": ast,
        "corners": ac, "corners_conc": hc,
        "shot_diff": (as_ - hs) if (as_ is not None and hs is not None) else None,
        "corner_diff": (ac - hc) if (ac is not None and hc is not None) else None,
        "real_xg": axg,
        "xg_proxy": a_xg_p,
        "xga_proxy": h_xg_p,
        "fouls": af, "cards": a_cards,
    }
    return h_stats, a_stats, has_red


def latest_team_states(league: str) -> dict[str, dict[str, float]]:
    """Post-match TeamHistory features for every team after all finished fixtures."""
    fixtures_path = settings.data_dir / f"fixtures_{league}.csv"
    df = pd.read_csv(fixtures_path, parse_dates=["date"], dtype={"season": str})
    df = df[df["status"] == "finished"].sort_values("date", kind="mergesort")
    raw_stats_map = load_raw_match_stats(league)
    histories: dict[str, TeamHistory] = {}
    league_stats = OnlineLeagueStats()
    xg_cal = CausalXGCalibrator()
    cur_season = str(df.iloc[-1]["season"]) if not df.empty else None
    for _, r in df.iterrows():
        datestr = str(r["date"])[:10]
        seas = str(r["season"])
        hg, ag = int(r["home_goals"]), int(r["away_goals"])
        h_stats, a_stats, _ = _extract_row_stats(
            r, raw_stats_map, datestr, r["home"], r["away"], xg_calibrator=xg_cal,
        )
        priors = league_stats.priors()
        histories.setdefault(r["home"], TeamHistory()).add(
            datestr, "H", hg, ag, h_stats, r["away"], season=seas, league_priors=priors)
        histories.setdefault(r["away"], TeamHistory()).add(
            datestr, "A", ag, hg, a_stats, r["home"], season=seas, league_priors=priors)
        xg_cal.update(h_stats["shots"], h_stats["sot"], h_stats["corners"], True, hg)
        xg_cal.update(a_stats["shots"], a_stats["sot"], a_stats["corners"], False, ag)
        league_stats.update(hg, ag, h_stats, a_stats)
    priors = league_stats.priors()
    return {
        team: hist.features(league_priors=priors, cur_season=cur_season)
        for team, hist in histories.items()
    }


def load_h2h_dated(league: str) -> dict[str, list[dict]]:
    """Directed H2H meetings (domestic + European rivals) with dates for cutoff filtering."""
    fixtures_path = settings.data_dir / f"fixtures_{league}.csv"
    df = pd.read_csv(fixtures_path, dtype={"date": str, "season": str})
    fin = df[df["status"] == "finished"]
    league_teams = set(df["home"]) | set(df["away"])
    seen: set[tuple[str, str, str]] = set()
    idx: dict[str, list[dict]] = {}

    def _add(datestr: str, home_t: str, away_t: str, hg: int, ag: int) -> None:
        key_dedup = (datestr[:10], home_t, away_t)
        if key_dedup in seen:
            return
        seen.add(key_dedup)
        for a, b, gf, ga, at_home in (
            (home_t, away_t, hg, ag, True),
            (away_t, home_t, ag, hg, False),
        ):
            w = 1 if gf > ga else 0
            d = 1 if gf == ga else 0
            idx.setdefault(f"{a} vs {b}", []).append(
                {"date": datestr[:10], "w": w, "d": d, "at_home": at_home}
            )

    for _, r in fin.iterrows():
        _add(str(r["date"]), r["home"], r["away"], int(r["home_goals"]), int(r["away_goals"]))

    euro_path = fixtures_path.parent / "european_fixtures.jsonl"
    if euro_path.exists():
        for line in euro_path.read_text().splitlines():
            try:
                fx = json.loads(line)
            except json.JSONDecodeError:
                continue
            if fx.get("status") != "finished" or fx.get("home_goals") is None or fx.get("away_goals") is None:
                continue
            if fx.get("home") in league_teams and fx.get("away") in league_teams:
                _add(str(fx["date"]), fx["home"], fx["away"],
                     int(fx["home_goals"]), int(fx["away_goals"]))

    for v in idx.values():
        v.sort(key=lambda x: x["date"])
    return idx


def h2h_metrics_before(h2h_idx: dict[str, list[dict]], home: str, away: str,
                       datestr: str) -> dict[str, float]:
    """Multi-horizon leakage-free H2H stats strictly before datestr."""
    prior = [m for m in h2h_idx.get(f"{home} vs {away}", []) if m["date"] < datestr]
    if not prior:
        return {"h2h_edge": 0.5, "h2h_recent_edge": 0.5, "h2h_venue_edge": 0.5, "h2h_meetings": 0.0}
    tot = len(prior)
    edge = sum(m["w"] + 0.5 * m["d"] for m in prior) / tot
    last5 = prior[-5:]
    recent_edge = sum(m["w"] + 0.5 * m["d"] for m in last5) / len(last5)
    at_venue = [m for m in prior if m["at_home"]]
    venue_edge = (sum(m["w"] + 0.5 * m["d"] for m in at_venue) / len(at_venue)) if at_venue else edge
    return {
        "h2h_edge": float(edge),
        "h2h_recent_edge": float(recent_edge),
        "h2h_venue_edge": float(venue_edge),
        "h2h_meetings": float(min(tot, 20)),
    }


def h2h_edge_before(h2h_idx: dict[str, list[dict]], home: str, away: str,
                    datestr: str) -> float:
    """H2H edge from meetings strictly before datestr. 0.5 if none."""
    return h2h_metrics_before(h2h_idx, home, away, datestr)["h2h_edge"]


def compute_rest_days(
    team: str,
    datestr: str,
    last_date: dict[str, str],
    euro: dict[str, list[dict]] | None = None,
) -> int:
    """Calculate physical rest days before a fixture at datestr."""
    candidates: list[str] = []
    last_dom = last_date.get(team)
    if last_dom and last_dom < datestr:
        candidates.append(last_dom)

    if euro and team in euro:
        for em in euro[team]:
            edate = str(em.get("date", ""))[:10]
            if edate and edate < datestr:
                candidates.append(edate)

    if not candidates:
        return 7

    most_recent = max(candidates)
    delta = (date.fromisoformat(datestr) - date.fromisoformat(most_recent)).days

    if delta <= 0:
        return 1
    if delta > 30:
        return 14
    return min(delta, 21)


# Exact keys emitted per team from TeamHistory into the ML feature table.
TEAM_MODEL_STAT_KEYS = (
    # form (short 5-match)
    "w5", "d5", "l5", "ppg_l5", "gf5", "ga5", "gf_pg_l5", "ga_pg_l5", "momentum",
    # season_ewma (EB K=6 + cross-season EWMA HL=15 + finishing/defensive residuals)
    "ppg_eb", "gf_eb", "ga_eb", "cs_rate_eb", "fts_rate_eb",
    "gf_ewma", "ga_ewma", "xg_proxy_eb", "xg_proxy_ewma",
    "xga_proxy_eb", "xga_proxy_ewma", "fin_resid_ewma", "def_resid_ewma",
    # shots_corners_gap
    "shots_eb", "shots_conc_eb", "sot_eb", "shot_diff_eb",
    "corners_eb", "corners_conc_eb", "corner_diff_eb",
    "shots_ewma", "sot_ewma", "corners_ewma", "shot_diff_ewma", "corner_diff_ewma",
    # venue
    "home_ppg_eb", "away_ppg_eb", "home_gf_eb", "home_ga_eb", "away_gf_eb", "away_ga_eb",
    # discipline
    "fouls_eb", "cards_eb",
)


def _season_stakes(
    team: str,
    season_pts: dict[str, int],
    season_gp: dict[str, int],
    n_teams: int,
) -> float:
    """Late-season motivation proxy in [0, 1] from current-table target proximity."""
    gp = season_gp.get(team, 0)
    total_rounds = max(34, (n_teams - 1) * 2) if n_teams >= 10 else 38
    if gp < 20 or len(season_pts) < 6:
        return 0.0
    sorted_pts = sorted(season_pts.values(), reverse=True)
    pts = season_pts.get(team, 0)
    p1 = sorted_pts[0]
    p4 = sorted_pts[min(3, len(sorted_pts) - 1)]
    drop_idx = max(0, len(sorted_pts) - (3 if n_teams >= 20 else 2))
    p_drop = sorted_pts[drop_idx]
    min_dist = min(abs(pts - p1), abs(pts - p4), abs(pts - p_drop))
    progress = min(1.0, gp / float(total_rounds))
    return float(progress * max(0.0, 1.0 - float(min_dist) / 9.0))


def build_features(league: str, mode: str = "train") -> tuple[pd.DataFrame, dict]:
    """Build lagged feature rows.

    mode="train": one row per finished fixture (for model fitting).
    mode="predict": histories are built from all finished fixtures, then one
    row per scheduled fixture is emitted (no goals/result columns).
    """
    fixtures_path = settings.data_dir / f"fixtures_{league}.csv"
    df = pd.read_csv(fixtures_path, parse_dates=["date"], dtype={"season": str})
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)
    n_league_teams = int(settings.leagues.get(league, {}).get("n_teams", 20))

    h2h_idx = load_h2h_dated(league)
    euro = load_european()
    euro_all = load_european_calendar()
    rest_cal = load_rest_calendar(finished_only=(mode != "predict"))
    squad_hist = load_squad_match_history(league)
    fetched_date, team_news = _load_team_news_payload(league)
    odds_map = load_devigged_odds(league)
    raw_stats_map = load_raw_match_stats(league)

    squad_ctx: dict[str, list[dict]] | None = None
    if mode == "predict" and any(
        (info.get("out") or info.get("doubtful")) for info in team_news.values()
    ):
        from .team_news import _load_squad_context
        squad_ctx = _load_squad_context(league)

    # Anchor date for live injury horizon gating.
    ref_date: date | None = None
    if mode == "predict":
        if fetched_date is not None:
            ref_date = date.fromisoformat(fetched_date)
        else:
            fin_dates = df.loc[df["status"] == "finished", "date"]
            if not fin_dates.empty:
                ref_date = pd.to_datetime(fin_dates).max().date()
            elif not df.empty:
                ref_date = pd.to_datetime(df["date"]).min().date()
            else:
                ref_date = date.today()

    histories: dict[str, TeamHistory] = {}
    league_stats = OnlineLeagueStats()
    xg_cal = CausalXGCalibrator()
    opp_ratings = OnlineOpponentAdjustedRatings()
    pi_ratings = PiRatings()
    season_pts: dict[str, int] = {}
    season_gp: dict[str, int] = {}
    last_date: dict[str, str] = {}
    all_dates: dict[str, list[str]] = {}
    elo_ratings: dict[str, float] = {}
    first_season: str | None = None
    cur_season: str | None = None
    active_prev_teams: set[str] = set()
    cur_season_teams: set[str] = set()
    squad_obs_vals: list[float] = []
    rows: list[dict] = []

    def _advance_season_and_init_teams(season_str: str, home: str, away: str) -> None:
        nonlocal first_season, cur_season, active_prev_teams, cur_season_teams, season_pts, season_gp
        if first_season is None:
            first_season = season_str
            cur_season = season_str
        elif season_str != cur_season:
            for t in cur_season_teams:
                elo_ratings[t] = ELO_SEASON_PERSIST * elo_ratings[t] + (1.0 - ELO_SEASON_PERSIST) * ELO_START
            opp_ratings.on_season_change(cur_season_teams)
            active_prev_teams = cur_season_teams
            cur_season_teams = set()
            season_pts = {}
            season_gp = {}
            cur_season = season_str

        for t in (home, away):
            if t not in elo_ratings:
                elo_ratings[t] = ELO_START if season_str == first_season else ELO_PROMOTED_START
            elif season_str != first_season and t not in active_prev_teams and t not in cur_season_teams:
                elo_ratings[t] = ELO_PROMOTED_START
            cur_season_teams.add(t)

    def feature_row(fx, home: str, away: str, datestr: str, season_str: str,
                    raw_stats_h: dict | None = None, raw_stats_a: dict | None = None,
                    has_red: int = 0) -> dict:
        priors = league_stats.priors()
        hh = histories.setdefault(home, TeamHistory())
        ah = histories.setdefault(away, TeamHistory())
        hf = hh.features(league_priors=priors, cur_season=season_str)
        af = ah.features(league_priors=priors, cur_season=season_str)

        row: dict = {
            "fixture_id": fx["fixture_id"],
            "date": datestr,
            "season": season_str,
            "home": home,
            "away": away,
        }
        if mode == "train":
            row["home_goals"] = int(fx["home_goals"])
            row["away_goals"] = int(fx["away_goals"])
            row["result"] = 2 if fx["home_goals"] > fx["away_goals"] else (
                1 if fx["home_goals"] == fx["away_goals"] else 0)
            row["has_red"] = int(has_red)
            row["ctx_real_xg_home"] = raw_stats_h.get("real_xg") if raw_stats_h else np.nan
            row["ctx_real_xg_away"] = raw_stats_a.get("real_xg") if raw_stats_a else np.nan

        for prefix, feats in (("h_", hf), ("a_", af)):
            for k in TEAM_MODEL_STAT_KEYS:
                row[f"{prefix}{k}"] = feats[k]

        row.update(opp_ratings.get(home, away))

        for prefix, team, side_lbl in (("h_", home, "home"), ("a_", away, "away")):
            sq = _squad_features_before(squad_hist.get(team, []), datestr)
            sq_val = sq.get("squad_top3_ga_l5", np.nan)
            row[f"{prefix}squad_top3_ga_l5"] = sq_val
            row[f"{prefix}squad_avail"] = 1 if not pd.isna(sq_val) else 0
            row[f"ctx_gk_save_{side_lbl}"] = sq.get("gk_save_pct_l5", np.nan)

        row.update(h2h_metrics_before(h2h_idx, home, away, datestr))
        hc_coord, ac_coord = CITY_COORDS.get(home), CITY_COORDS.get(away)
        row["h_travel_km"] = 0.0
        row["a_travel_km"] = haversine_km(ac_coord, hc_coord) if hc_coord and ac_coord else 0.0

        dt_cur = date.fromisoformat(datestr)
        cut_14d = (dt_cur - timedelta(days=14)).isoformat()
        for prefix, team, side_lbl in (("h_", home, "home"), ("a_", away, "away")):
            row[f"{prefix}rest_days"] = compute_rest_days(team, datestr, last_date, rest_cal)
            dom_14 = sum(1 for d in all_dates.get(team, []) if cut_14d <= d < datestr)
            cup_14 = sum(1 for e in rest_cal.get(team, []) if cut_14d <= e["date"] < datestr)
            row[f"ctx_games14_{side_lbl}"] = float(dom_14 + cup_14)
        row["rest_diff"] = float(row["h_rest_days"] - row["a_rest_days"])

        for prefix, team in (("h_", home), ("a_", away)):
            cal_entries = euro_all.get(team, [])
            cal_played = [e for e in cal_entries if str(e.get("date", ""))[:10] < datestr]
            if cal_played:
                last_cal = cal_played[-1]
                raw_gap = max(0, (dt_cur - date.fromisoformat(str(last_cal["date"])[:10])).days)
                row[f"{prefix}euro_days_since"] = min(raw_gap, EURO_DAYS_CAP)
                row[f"{prefix}euro_midweek"] = 1 if raw_gap <= 4 else 0
                row[f"{prefix}euro_recency"] = (
                    0.0 if raw_gap > EURO_DAYS_CAP else math.exp(-raw_gap / 7.0)
                )
            else:
                row[f"{prefix}euro_days_since"] = EURO_DAYS_CAP
                row[f"{prefix}euro_midweek"] = 0
                row[f"{prefix}euro_recency"] = 0.0

            # Forward-looking upcoming UCL/UEL fixture schedule (known pre-kickoff)
            nxt_gaps = [
                (date.fromisoformat(str(e["date"])[:10]) - dt_cur).days
                for e in cal_entries
                if datestr < str(e.get("date", ""))[:10]
                and 1 <= (date.fromisoformat(str(e["date"])[:10]) - dt_cur).days <= NEXT_EURO_DAYS_CAP
            ]
            nxt_d = min(nxt_gaps) if nxt_gaps else NEXT_EURO_DAYS_CAP
            row[f"{prefix}next_euro_days"] = nxt_d
            row[f"{prefix}next_euro_soon"] = 1 if nxt_d <= 4 else 0

            played_fin = [e for e in euro.get(team, []) if str(e.get("date", ""))[:10] < datestr]
            season_euro = [
                e for e in played_fin
                if str(e.get("date", ""))[:10] >= f"{season_str}-07-01"
            ]
            if season_euro:
                row[f"{prefix}euro_ppg"] = sum(e["pts"] for e in season_euro) / len(season_euro)
                row[f"{prefix}euro_gd"] = sum(e["gf"] - e["ga"] for e in season_euro)
            else:
                row[f"{prefix}euro_ppg"] = 1.0
                row[f"{prefix}euro_gd"] = 0

        # Late-season chronological stakes proxy.
        h_stk = _season_stakes(home, season_pts, season_gp, n_league_teams)
        a_stk = _season_stakes(away, season_pts, season_gp, n_league_teams)
        row["h_stakes"] = h_stk
        row["a_stakes"] = a_stk
        row["stakes_diff"] = float(h_stk - a_stk)

        # Live injury drags: emitted purely as ctx_* (excluded from ML features)
        # and horizon-gated <= 21 days in predict mode.
        if mode == "predict":
            assert ref_date is not None
            h_w = _injury_horizon_weight(datestr, ref_date)
            h_att, h_def, h_key = _gated_team_injury(
                home, team_news.get(home, {}), datestr, h_w, squad_ctx,
            )
            a_att, a_def, a_key = _gated_team_injury(
                away, team_news.get(away, {}), datestr, h_w, squad_ctx,
            )
        else:
            h_att = h_def = a_att = a_def = 0.0
            h_key = a_key = 0

        row["ctx_inj_att_home"] = h_att
        row["ctx_inj_def_home"] = h_def
        row["ctx_inj_att_away"] = a_att
        row["ctx_inj_def_away"] = a_def
        row["ctx_key_abs_home"] = h_key
        row["ctx_key_abs_away"] = a_key

        # Elo & Pi-ratings: strictly pre-match (shift(1)).
        rh = elo_ratings[home]
        ra = elo_ratings[away]
        elo_d = rh - ra
        row["h_elo"] = rh
        row["a_elo"] = ra
        row["elo_diff"] = elo_d
        pi_h, pi_a, pi_d = pi_ratings.get(home, away)
        row["pi_home"] = pi_h
        row["pi_away"] = pi_a
        row["pi_diff"] = pi_d

        # Shin de-vigged sharp closing odds: benchmark-only columns (bench_odds_*).
        probs = odds_map.get((home, away, datestr))
        if probs is None:
            for off in (-1, 1):
                probs = odds_map.get((home, away, (dt_cur + timedelta(days=off)).isoformat()))
                if probs is not None:
                    break
        if probs is not None:
            row["bench_odds_p_home"], row["bench_odds_p_draw"], row["bench_odds_p_away"] = probs
            row["bench_odds_available"] = 1
        else:
            row["bench_odds_p_home"] = 1.0 / 3.0
            row["bench_odds_p_draw"] = 1.0 / 3.0
            row["bench_odds_p_away"] = 1.0 / 3.0
            row["bench_odds_available"] = 0
        return row

    for _, fx in df.iterrows():
        datestr = str(fx["date"])[:10]
        season_str = str(fx["season"])
        home, away = fx["home"], fx["away"]
        if fx["status"] != "finished":
            if mode == "predict":
                _advance_season_and_init_teams(season_str, home, away)
                rows.append(feature_row(fx, home, away, datestr, season_str))
                last_date[home] = datestr
                last_date[away] = datestr
                all_dates.setdefault(home, []).append(datestr)
                all_dates.setdefault(away, []).append(datestr)
            continue

        _advance_season_and_init_teams(season_str, home, away)
        hg, ag = int(fx["home_goals"]), int(fx["away_goals"])
        h_stats, a_stats, has_red = _extract_row_stats(
            fx, raw_stats_map, datestr, home, away, xg_calibrator=xg_cal,
        )
        row = feature_row(fx, home, away, datestr, season_str, h_stats, a_stats, has_red)
        if mode == "train":
            rows.append(row)
        else:
            for col in ("h_squad_top3_ga_l5", "a_squad_top3_ga_l5"):
                if not pd.isna(row[col]):
                    squad_obs_vals.append(float(row[col]))

        priors = league_stats.priors()
        histories.setdefault(home, TeamHistory()).add(
            datestr, "H", hg, ag, h_stats, away, season=season_str, league_priors=priors)
        histories.setdefault(away, TeamHistory()).add(
            datestr, "A", ag, hg, a_stats, home, season=season_str, league_priors=priors)

        match_w = RED_CARD_WEIGHT if has_red else 1.0
        opp_ratings.update(
            home, away,
            {"goals": float(hg), "sot": h_stats["sot"], "corners": h_stats["corners"], "xg_proxy": h_stats["xg_proxy"]},
            {"goals": float(ag), "sot": a_stats["sot"], "corners": a_stats["corners"], "xg_proxy": a_stats["xg_proxy"]},
            weight=match_w,
        )
        pi_ratings.update(home, away, hg, ag, weight=match_w)
        xg_cal.update(h_stats["shots"], h_stats["sot"], h_stats["corners"], True, hg)
        xg_cal.update(a_stats["shots"], a_stats["sot"], a_stats["corners"], False, ag)
        rh, ra = elo_update(elo_ratings[home], elo_ratings[away], hg, ag)
        elo_ratings[home], elo_ratings[away] = rh, ra
        league_stats.update(hg, ag, h_stats, a_stats)

        season_pts[home] = season_pts.get(home, 0) + (3 if hg > ag else (1 if hg == ag else 0))
        season_pts[away] = season_pts.get(away, 0) + (3 if ag > hg else (1 if hg == ag else 0))
        season_gp[home] = season_gp.get(home, 0) + 1
        season_gp[away] = season_gp.get(away, 0) + 1

        last_date[home] = datestr
        last_date[away] = datestr
        all_dates.setdefault(home, []).append(datestr)
        all_dates.setdefault(away, []).append(datestr)

    feats_df = pd.DataFrame(rows)
    if not feats_df.empty:
        squad_predict_fill = (
            float(np.mean(squad_obs_vals)) if squad_obs_vals else SQUAD_TOP3_GA_DEFAULT
        )
        for col in feature_columns(feats_df):
            if not feats_df[col].isna().any():
                continue
            default = NEUTRAL_DEFAULTS.get(col)
            if col in ("h_squad_top3_ga_l5", "a_squad_top3_ga_l5"):
                if mode == "train":
                    feats_df[col] = feats_df[col].fillna(
                        feats_df[col].expanding().mean()
                    ).fillna(SQUAD_TOP3_GA_DEFAULT)
                else:
                    feats_df[col] = feats_df[col].fillna(squad_predict_fill)
            elif default is not None:
                feats_df[col] = feats_df[col].fillna(default)
            elif mode == "train":
                feats_df[col] = feats_df[col].fillna(
                    feats_df[col].expanding().mean()
                ).fillna(0.0)
            else:
                feats_df[col] = feats_df[col].fillna(0.0)

    data_hash = hashlib.sha1(
        pd.read_csv(fixtures_path, usecols=["fixture_id", "home_goals", "away_goals"])
        .to_csv(index=False).encode()
    ).hexdigest()[:12]
    meta = {
        "feature_logic_version": feature_logic_version(),
        "built_at": datetime.now(timezone.utc).isoformat(),
        "n_rows": len(feats_df),
        "data_hash": data_hash,
    }
    return feats_df, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build lagged team features.")
    parser.add_argument("--leagues", nargs="*", default=settings.league_order,
                        choices=settings.league_order)
    args = parser.parse_args(argv)
    for league in args.leagues:
        feats_df, meta = build_features(league)
        version8 = meta["feature_logic_version"][:8]
        out = settings.data_dir / f"features_{league}.csv"
        feats_df.to_csv(out, index=False)
        write_parquet(feats_df, features_lake_versioned_path(league, version8))
        write_parquet(feats_df, features_lake_path(league))
        (settings.data_dir / f"features_{league}.meta.json").write_text(
            json.dumps(meta, indent=1))
        log.info("features_written", league=league, rows=len(feats_df),
                 version=meta["feature_logic_version"], path=str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
