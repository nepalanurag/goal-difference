"""Anytime-scorer probabilities for upcoming fixtures (Phase 8.2).

Method (per the player-layer research notes):
  per90 = goals / (minutes / 90), shrunk toward a position prior:
      shrunk_rate = (goals + PRIOR_GOALS) / (minutes / 90 + PRIOR_90S)
  with PRIOR_GOALS = 2 and PRIOR_90S = 10. The prior is roughly "a generic
  attacker scores 0.2 goals per 90", so a player with few minutes regresses
  toward that instead of trusting a 1-goal-in-20-minutes sample.
  expected_minutes: minutes per appearance, capped at 90. Where the feed has
  no appearance count, a documented proxy is used (see _expected_minutes).
  team_lambda = xg_home / xg_away from predict_upcoming for the player's
  team; league_avg_lambda = mean of all xg values in that week's fixtures.
      X = shrunk_rate * (expected_minutes / 90) * (team_lambda / league_avg_lambda)
      P = 1 - exp(-X)

Penalty-taker uplift (PL only): X * 1.25 when the player's FPL
penalties_order is 1. The processed data/players_pl.json does not carry
set-piece notes, but the raw cache data/raw/fpl_bootstrap_static.json does,
so the uplift is read from there.

Bundesliga is excluded: its official feed publishes no minutes and no
positions, so per-90 rates cannot be computed. This is noted on the site.

Output: data/scorer_probs.csv with columns
player, team, fixture_id, home, away, date, per90, x_minutes, team_xg, prob.
per90 is the raw (unshrunk) rate; the shrunk rate is an internal input.

Usage: python -m etl.scorer_probs
"""
from __future__ import annotations

import json
import math
import re
import unicodedata

import pandas as pd

from .config import settings
from .logging_setup import get_logger
from .storage import read_parquet
from .team_names import CANONICAL, canonicalize

log = get_logger(__name__)

# --- documented defaults ----------------------------------------------------
PRIOR_GOALS = 2.0     # goals in the empirical-Bayes prior
PRIOR_90S = 10.0      # 90-minute equivalents in the prior (~10 games)
POS_PRIOR_PER90: dict[str, float] = {"FWD": 0.42, "MID": 0.18, "DEF": 0.05}
_POS_CANON: dict[str, str] = {
    "FWD": "FWD", "FORWARD": "FWD", "DELANTERO": "FWD",
    "MID": "MID", "MIDFIELDER": "MID", "CENTROCAMPISTA": "MID",
    "DEF": "DEF", "DEFENDER": "DEF", "DEFENSA": "DEF",
}
PENALTY_UPLIFT = 1.25  # multiplier on X for designated penalty takers (PL)
ATT_GOAL_SHARE = 0.90  # ~10% of goals come from DEF/OG outside MID+FWD pools
STARTER_ATT_SHARE = 0.74  # empirical share for MID+FWD starters alone (~26% subs/DEF)
MIN_MINUTES = 90      # players below this do not qualify
SCORER_CSV_COLS = ["player", "team", "fixture_id", "home", "away", "date",
                   "per90", "x_minutes", "team_xg", "prob"]

# Positions counted as attackers/midfielders per league. Ligue 1's feed is a
# scorers/assists ranking with no position field, so every listed player is
# eligible. Bundesliga has neither minutes nor positions: excluded.
ATT_POSITIONS: dict[str, set[str] | None] = {
    "pl": {"MID", "FWD"},
    "laliga": {"Delantero", "Centrocampista"},
    "seriea": {"Forward", "Midfielder"},
    "ligue1": None,
}

# DFL club id -> canonical team name. Derived 2026-10-06 by joining each
# club_id to the head coach in the official Firebase matchday lineups, then
# to the club via the published 2026-27 Bundesliga manager list. Spot check:
# Phillip Tietz (4 goals, DFL-CLU-000006) is listed as a Mainz 05 player in
# the same published source, and the map says Mainz.
BUNDESLIGA_CLUB_MAP = {
    "DFL-CLU-000002": "Hoffenheim",
    "DFL-CLU-000004": "M'gladbach",
    "DFL-CLU-000006": "Mainz",
    "DFL-CLU-000007": "Dortmund",
    "DFL-CLU-000008": "FC Koln",
    "DFL-CLU-000009": "Schalke 04",
    "DFL-CLU-00000A": "Freiburg",
    "DFL-CLU-00000B": "Leverkusen",
    "DFL-CLU-00000C": "Hamburg",
    "DFL-CLU-00000D": "Stuttgart",
    "DFL-CLU-00000E": "Werder Bremen",
    "DFL-CLU-00000F": "Ein Frankfurt",
    "DFL-CLU-00000G": "Bayern Munich",
    "DFL-CLU-00000L": "Paderborn",
    "DFL-CLU-00000V": "Union Berlin",
    "DFL-CLU-000010": "Augsburg",
    "DFL-CLU-000017": "RB Leipzig",
    "DFL-CLU-000N6L": "Elversberg",
}


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text)
                   if unicodedata.category(c) != "Mn")


# Official LaLiga backend names are full legal names ("Valencia Club de
# Fútbol SAD"); map them to the canonical short names used on the site.
_LALIGA_RULES: list[tuple[str, str]] = [
    ("atletico de madrid", "Ath Madrid"),
    ("athletic", "Ath Bilbao"),
    ("espanyol", "Espanyol"),
    ("barcelona", "Barcelona"),
    ("real madrid", "Real Madrid"),
    ("betis", "Betis"),
    ("cadiz", "Cadiz"),
    ("celta", "Celta"),
    ("coruna", "La Coruna"),
    ("alaves", "Alaves"),
    ("elche", "Elche"),
    ("getafe", "Getafe"),
    ("girona", "Girona"),
    ("granada", "Granada"),
    ("las palmas", "Las Palmas"),
    ("leganes", "Leganes"),
    ("levante", "Levante"),
    ("mallorca", "Mallorca"),
    ("malaga", "Malaga"),
    ("osasuna", "Osasuna"),
    ("oviedo", "Oviedo"),
    ("rayo", "Rayo Vallecano"),
    ("real sociedad", "Real Sociedad"),
    ("racing", "Santander"),
    ("sevilla", "Sevilla"),
    ("valencia", "Valencia"),
    ("valladolid", "Valladolid"),
    ("villarreal", "Villarreal"),
    ("almeria", "Almeria"),
]


def normalize_laliga_team(name: str | None) -> str | None:
    """Map an official LaLiga backend team name to the canonical name.

    Returns None for reserve sides and clubs outside the league's team set.
    """
    if not name:
        return None
    n = _strip_accents(name).lower()
    if "fortuna" in n or re.search(r"\bb$", n):
        return None  # reserve sides (e.g. "R. Sociedad B", "RC Celta Fortuna")
    for sub, canon in _LALIGA_RULES:
        if sub in n:
            return canon
    return None


# --- pure math ----------------------------------------------------------------

def canonical_position(pos: str | None) -> str | None:
    """Map league-specific position strings to FWD / MID / DEF."""
    return _POS_CANON.get(str(pos or "").strip().upper())


def shrunk_per90(goals: float, minutes: float,
                 prior_goals: float | None = None,
                 prior_90s: float = PRIOR_90S,
                 position: str | None = None) -> float:
    """Goals per 90 shrunk toward a position-specific empirical-Bayes prior."""
    p90s = float(prior_90s)
    if prior_goals is None:
        cpos = canonical_position(position)
        pg = POS_PRIOR_PER90[cpos] * p90s if cpos in POS_PRIOR_PER90 else PRIOR_GOALS
    else:
        pg = float(prior_goals)
    n90 = max(0.0, float(minutes or 0)) / 90.0
    return max(0.0, float(goals or 0) + pg) / (n90 + p90s)


def _raw_x(shrunk_rate: float, x_minutes: float, team_xg: float,
           league_avg_xg: float, penalty: bool = False) -> float:
    avg_xg = max(float(league_avg_xg or 1.0), 1e-4)
    x = float(shrunk_rate) * (float(x_minutes) / 90.0) * (float(team_xg) / avg_xg)
    if penalty:
        x *= PENALTY_UPLIFT
    return max(0.0, x)


def scorer_prob(shrunk_rate: float, x_minutes: float, team_xg: float,
                league_avg_xg: float, penalty: bool = False) -> float:
    """Anytime-scorer probability: P = 1 - exp(-X)."""
    return 1.0 - math.exp(-_raw_x(shrunk_rate, x_minutes, team_xg,
                                  league_avg_xg, penalty=penalty))


def _normalize_team_x(raw_xs: list[float], team_xg: float,
                      min_full_squad: int = 5) -> list[float]:
    """Scale per-player intensities so sum(X_i) ~= team_xg for full squads."""
    total = sum(raw_xs)
    txg = max(0.0, float(team_xg or 0.0))
    if not raw_xs or total <= 0.0 or txg <= 0.0:
        return list(raw_xs)
    scale = (txg / total) if len(raw_xs) >= min_full_squad else min(1.0, txg / total)
    return [x * scale for x in raw_xs]


# --- player pools ---------------------------------------------------------------

def _pl_pool() -> list[dict]:
    """PL players from players_pl.json plus starts/penalty data from the raw
    FPL bootstrap (matched on id when available, fallback web_name + team)."""
    d = settings.data_dir
    pl = json.loads((d / "players_pl.json").read_text())
    raw_path = d / "raw" / "fpl_bootstrap_static.json"
    extra_id: dict[int, dict] = {}
    extra: dict[tuple[str, str], dict] = {}
    if raw_path.exists():
        boot = json.loads(raw_path.read_text())
        teams = {t["id"]: canonicalize(t["name"], "pl", source="fpl")
                 for t in boot.get("teams", [])}
        for el in boot.get("elements", []):
            if el.get("id") is not None:
                extra_id[el["id"]] = el
            extra[(el.get("web_name"), teams.get(el.get("team")))] = el
    else:
        log.warning("fpl_bootstrap_missing", path=str(raw_path))
    pool = []
    for p in pl.get("players", []):
        if p.get("position") not in (ATT_POSITIONS["pl"] or set()):
            continue
        if (p.get("minutes") or 0) < MIN_MINUTES:
            continue
        pid = p.get("id")
        el = extra_id.get(pid) if pid in extra_id else extra.get((p.get("web_name"), p.get("team")), {})
        raw_goals = float(p.get("goals") or 0)
        try:
            fpl_xg = float(el.get("expected_goals") or 0.0)
        except (TypeError, ValueError):
            fpl_xg = 0.0
        eff_goals = (0.70 * fpl_xg + 0.30 * raw_goals) if fpl_xg > 0.0 else raw_goals
        pool.append({
            "name": p.get("web_name") or p.get("name"),
            "team": p.get("team"),
            "goals": raw_goals,
            "eff_goals": eff_goals,
            "minutes": p.get("minutes") or 0,
            "appearances": None,
            "starts": el.get("starts"),
            "penalty": (el.get("penalties_order") == 1),
            "position": canonical_position(p.get("position")),
            "_league": "pl",
        })
    log.info("pl_pool", n=len(pool))
    return pool


def _expected_minutes(p: dict) -> float:
    """Minutes per appearance, capped at 90.

    Uses the feed's appearance count where available. PL has no appearance
    count: starters get minutes-per-start; non-starters are capped at 45
    (bench role). Ligue 1 has neither: minutes per ceil(minutes/90) is an
    upper-bound proxy, documented as such.
    """
    minutes = p.get("minutes") or 0
    apps = p.get("appearances")
    if apps:
        return min(90.0, minutes / max(apps, 1))
    starts = p.get("starts")
    if starts:
        return min(90.0, minutes / max(starts, 1))
    if p.get("_league") == "pl":
        return min(45.0, float(minutes))  # PL non-starter: bench role
    n = max(1, math.ceil(minutes / 90.0))
    return min(90.0, minutes / n)


def _laliga_pool() -> list[dict]:
    d = json.loads((settings.data_dir /
                    "player_rankings_official_laliga.json").read_text())
    pool = []
    for p in d.get("players", []):
        if p.get("position") not in (ATT_POSITIONS["laliga"] or set()):
            continue
        if (p.get("minutes") or 0) < MIN_MINUTES:
            continue
        pool.append({
            "name": p.get("nickname") or p.get("name"),
            "team": normalize_laliga_team(p.get("team")),
            "goals": p.get("goals") or 0,
            "minutes": p.get("minutes") or 0,
            "appearances": p.get("appearances"),
            "starts": p.get("starts"),
            "penalty": False,
            "position": canonical_position(p.get("position")),
            "_league": "laliga",
        })
    return pool


def _seriea_pool() -> list[dict]:
    d = json.loads((settings.data_dir /
                    "player_rankings_official_seriea.json").read_text())
    pool = []
    for p in d.get("players", []):
        if p.get("position") not in (ATT_POSITIONS["seriea"] or set()):
            continue
        if (p.get("minutes") or 0) < MIN_MINUTES:
            continue
        team = canonicalize(p.get("team") or "", "seriea", source="any")
        if team not in CANONICAL["seriea"]:
            team = p.get("team_short")
        pool.append({
            "name": p.get("name"),
            "team": team,
            "goals": p.get("goals") or 0,
            "minutes": p.get("minutes") or 0,
            "appearances": p.get("appearances"),
            "starts": None,
            "penalty": False,
            "position": canonical_position(p.get("position")),
            "_league": "seriea",
        })
    return pool


def _ligue1_pool() -> list[dict]:
    d = json.loads((settings.data_dir /
                    "player_rankings_official_ligue1.json").read_text())
    by_name: dict[str, dict] = {}
    for e in d.get("scorers", []) + d.get("assists", []):
        key = e.get("player")
        cur = by_name.setdefault(key, {"goals": 0, "assists": 0,
                                       "minutes": 0, "club": e.get("club")})
        cur["goals"] = max(cur["goals"], e.get("goals") or 0)
        cur["assists"] = max(cur["assists"], e.get("assists") or 0)
        cur["minutes"] = max(cur["minutes"], e.get("minutes") or 0)
    pool = []
    for name, e in by_name.items():
        if (e["minutes"] or 0) < MIN_MINUTES:
            continue
        pool.append({
            "name": name,
            "team": e["club"],
            "goals": e["goals"],
            "minutes": e["minutes"],
            "appearances": None,
            "starts": None,
            "penalty": False,
            "position": None,
            "_league": "ligue1",
        })
    return pool


def _bundesliga_pool() -> list[dict]:
    """Bundesliga eligible attackers/midfielders from ESPN squad rosters."""
    sq_path = settings.data_dir / "squad_players_bundesliga.json"
    if not sq_path.exists():
        log.info("bundesliga_scorers_skipped", reason="squad_players_bundesliga.json missing")
        return []
    d = json.loads(sq_path.read_text())
    pool = []
    for p in d.get("players", []):
        if p.get("position") not in ("MID", "FWD"):
            continue
        mins = p.get("minutes_est") or 0
        if mins < MIN_MINUTES:
            continue
        pool.append({
            "name": p.get("name"),
            "team": p.get("team"),
            "goals": p.get("goals") or 0,
            "minutes": mins,
            "appearances": p.get("appearances"),
            "starts": p.get("starts"),
            "penalty": False,
            "position": canonical_position(p.get("position")),
            "_league": "bundesliga",
        })
    return pool


def load_player_pool(league: str) -> list[dict]:
    """Eligible attackers/midfielders (90+ mins) for all 5 leagues."""
    if league == "pl":
        return _pl_pool()
    if league == "laliga":
        return _laliga_pool()
    if league == "bundesliga":
        return _bundesliga_pool()
    if league == "seriea":
        return _seriea_pool()
    if league == "ligue1":
        return _ligue1_pool()
    return []


def _availability_modifiers(league: str) -> dict[tuple[str, str], float]:
    """Per-(team, normalized_player) availability factor: 0.0 if out, 0.5 if doubtful."""
    tn_path = settings.data_dir / f"team_news_{league}.json"
    if not tn_path.exists():
        return {}
    try:
        tn = json.loads(tn_path.read_text())
    except Exception:
        return {}

    def _norm(s: str) -> str:
        s2 = "".join(c for c in unicodedata.normalize("NFD", s or "") if unicodedata.category(c) != "Mn").lower()
        return " ".join(re.sub(r"[^a-z0-9\s]", " ", s2).split())

    mods: dict[tuple[str, str], float] = {}
    for team, info in tn.get("teams", {}).items():
        for e in info.get("out", []):
            mods[(team, _norm(e.get("player", "")))] = 0.0
        for e in info.get("doubtful", []):
            key = (team, _norm(e.get("player", "")))
            mods.setdefault(key, 0.5)
    return mods


# --- main computation -----------------------------------------------------------

def _this_week(pred: pd.DataFrame) -> pd.DataFrame:
    first = pd.to_datetime(pred["date"]).min()
    return pred[pd.to_datetime(pred["date"]) <= first + pd.Timedelta(days=4)]


def compute_scorer_probs(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Anytime-scorer probabilities for this week's fixtures, respecting team news."""
    def _norm(s: str) -> str:
        s2 = "".join(c for c in unicodedata.normalize("NFD", s or "") if unicodedata.category(c) != "Mn").lower()
        return " ".join(re.sub(r"[^a-z0-9\s]", " ", s2).split())

    rows = []
    for league, pred in preds.items():
        if pred is None or pred.empty:
            continue
        pool = load_player_pool(league)
        if not pool:
            continue
        avail_mods = _availability_modifiers(league)
        week = _this_week(pred)
        xh_col = "xg_home_ens" if "xg_home_ens" in week.columns else "xg_home"
        xa_col = "xg_away_ens" if "xg_away_ens" in week.columns else "xg_away"
        lams = pd.concat([week[xh_col].fillna(week["xg_home"]),
                          week[xa_col].fillna(week["xg_away"])]).astype(float)
        league_avg = float(lams.mean()) if len(lams) else 1.0
        by_team: dict[str, list[dict]] = {}
        for p in pool:
            if p["team"]:
                by_team.setdefault(p["team"], []).append(p)
        for _, r in week.iterrows():
            r_xh = r[xh_col] if pd.notna(r.get(xh_col)) else r.xg_home
            r_xa = r[xa_col] if pd.notna(r.get(xa_col)) else r.xg_away
            for team, team_xg in ((r.home, r_xh), (r.away, r_xa)):
                cands = []
                for p in by_team.get(team, []):
                    nk = _norm(p["name"] or "")
                    avail = avail_mods.get((team, nk))
                    if avail is None and " " in nk:
                        last = nk.split()[-1]
                        matches = [v for (t, k), v in avail_mods.items() if t == team and k.split()[-1:] == [last]]
                        if len(matches) == 1:
                            avail = matches[0]
                    if avail == 0.0:
                        continue
                    minutes = p["minutes"]
                    eff_goals = p.get("eff_goals", p["goals"])
                    rate = shrunk_per90(eff_goals, minutes, position=p.get("position"))
                    x_min = _expected_minutes(p) * (avail if avail is not None else 1.0)
                    rx = _raw_x(rate, x_min, float(team_xg), league_avg, penalty=p["penalty"])
                    cands.append({
                        "p": p,
                        "minutes": minutes,
                        "x_min": x_min,
                        "raw_x": rx,
                    })
                norm_xs = _normalize_team_x(
                    [c["raw_x"] for c in cands], float(team_xg) * ATT_GOAL_SHARE
                )
                for c, nx in zip(cands, norm_xs):
                    p = c["p"]
                    prob = 1.0 - math.exp(-nx)
                    rows.append({
                        "player": p["name"],
                        "team": team,
                        "fixture_id": r.fixture_id,
                        "home": r.home,
                        "away": r.away,
                        "date": r.date,
                        "per90": round(p["goals"] / (c["minutes"] / 90.0), 3),
                        "x_minutes": round(c["x_min"], 1),
                        "team_xg": round(float(team_xg), 2),
                        "prob": round(prob, 4),
                    })
    df = pd.DataFrame(rows, columns=SCORER_CSV_COLS)
    if not df.empty:
        df = df.sort_values("prob", ascending=False).reset_index(drop=True)
    return df


def evaluate_lineup_calibration(league: str, min_prior_apps: int = 5) -> dict:
    """Walk-forward historical calibration check using actual match lineups."""
    lp_path = settings.data_dir / f"lineups_{league}.parquet"
    if not lp_path.exists():
        return {"league": league, "n": 0}
    df = read_parquet(lp_path)
    if df.empty:
        return {"league": league, "n": 0}
    df = df.sort_values(["date", "espn_id"]).reset_index(drop=True)
    # Causal player state: pid -> [cum_goals, cum_est_mins, cum_apps]
    p_state: dict[str, list[float]] = {}
    t_xg: dict[str, float] = {}
    preds: list[float] = []
    actuals: list[float] = []
    eps = 1e-6

    for _key, mdf in df.groupby(["date", "espn_id"], sort=False):
        for team, tdf in mdf.groupby("team", sort=False):
            txg = t_xg.get(team, 1.35)
            scored_total = float(tdf["goals"].sum())
            starters = tdf[(tdf["starter"]) & (tdf["pos"].isin(["MID", "FWD"]))]
            eval_idx: list[int] = []
            raw_xs: list[float] = []
            for idx, row in starters.iterrows():
                pid = str(row["player_id"])
                st = p_state.get(pid)
                if st and st[2] >= min_prior_apps:
                    rate = shrunk_per90(st[0], st[1], position=row["pos"])
                    raw_xs.append(_raw_x(rate, 80.0, txg, league_avg_xg=1.35))
                    eval_idx.append(idx)
            if eval_idx:
                norm_xs = _normalize_team_x(
                    raw_xs, txg * STARTER_ATT_SHARE, min_full_squad=4
                )
                for idx, nx in zip(eval_idx, norm_xs):
                    prob = min(1.0 - eps, max(eps, 1.0 - math.exp(-nx)))
                    preds.append(prob)
                    actuals.append(1.0 if float(tdf.loc[idx, "goals"]) > 0 else 0.0)
            # Causal state updates strictly after scoring this match.
            for _, row in tdf.iterrows():
                if not (row["starter"] or row["sub_in"]):
                    continue
                pid = str(row["player_id"])
                st = p_state.setdefault(pid, [0.0, 0.0, 0.0])
                st[0] += float(row["goals"] or 0.0)
                st[1] += 80.0 if row["starter"] else 25.0
                st[2] += 1.0
            t_xg[team] = 0.15 * scored_total + 0.85 * txg

    n = len(preds)
    if n == 0:
        return {"league": league, "n": 0}
    mean_pred = sum(preds) / n
    mean_actual = sum(actuals) / n
    brier = sum((p - y) ** 2 for p, y in zip(preds, actuals)) / n
    ll = -sum(y * math.log(p) + (1.0 - y) * math.log(1.0 - p)
              for p, y in zip(preds, actuals)) / n
    return {
        "league": league,
        "n": n,
        "mean_pred": round(mean_pred, 4),
        "mean_actual": round(mean_actual, 4),
        "calib_ratio": round(mean_actual / max(mean_pred, 1e-6), 3),
        "brier": round(brier, 4),
        "log_loss": round(ll, 4),
    }


def main() -> int:
    from .fit import predict_upcoming
    preds = {}
    for league in settings.league_order:
        try:
            preds[league] = predict_upcoming(league)
        except Exception as exc:  # noqa: BLE001 - keep the batch going
            log.warning("predictions_failed", league=league,
                        error=str(exc)[:160])
            preds[league] = pd.DataFrame()
    df = compute_scorer_probs(preds)
    out = settings.data_dir / "scorer_probs.csv"
    df.to_csv(out, index=False)
    log.info("scorer_probs_written", rows=len(df), path=str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
