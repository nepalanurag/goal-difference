"""Simulate: 10,000 Monte Carlo season run-outs per league.

From the current table and the remaining fixtures, each run samples every
remaining fixture's scoreline from the Dixon-Coles scoreline grid reshaped to
the calibrated ensemble 1X2 marginals (when ensemble probabilities and dc.rho
are available, preserving low-score dependence), falling back gracefully to
independent Poisson distributions parameterized by expected goals when mock
fixtures omit ensemble marginals or params_{league}.json is absent. Updates
points/goals dynamically and records who finishes where. Tie-breaks follow
each league's actual rules:

  LaLiga, Serie A     points -> head-to-head points -> head-to-head GD
                      -> overall GD -> goals scored
                      (Serie A title playoff since 2022/23 is NOT simulated;
                      H2H decides it here, documented as a simplification.)
  Premier League,     points -> goal difference -> goals scored
  Bundesliga, Ligue 1

Outputs per-league data/odds_{league}.csv (title / top-4 / relegation odds)
and appends a date-stamped snapshot to data/odds_history.csv.

Sanity: p_title, p_top4, p_relegation each sum to ~1 across teams
(top-4 sums to 4, relegation to the size of the drop zone).

Usage: python -m etl.simulate [--leagues ...]
"""
from __future__ import annotations

import argparse
import json
from datetime import date

import numpy as np
import pandas as pd

from .config import settings
from .fit import dc_scoreline_grid, predict_upcoming, reshape_grid_to_marginals
from .logging_setup import get_logger

log = get_logger(__name__)

# Leagues whose first tie-breaker is head-to-head, not goal difference.
H2H_TIEBREAK_LEAGUES = {"laliga", "seriea"}


def current_table(league: str) -> pd.DataFrame:
    """Live-season table (finished fixtures of settings.live_season only)."""
    df = pd.read_csv(settings.data_dir / f"fixtures_{league}.csv",
                     dtype={"season": str})
    fin = df[(df["status"] == "finished") & (df["season"] == settings.live_season)]
    pts: dict[str, int] = {}
    gf: dict[str, int] = {}
    ga: dict[str, int] = {}
    played: dict[str, int] = {}
    for _, r in fin.iterrows():
        for team, gf_k, ga_k in ((r["home"], r["home_goals"], r["away_goals"]),
                                 (r["away"], r["away_goals"], r["home_goals"])):
            gf_v, ga_v = int(gf_k), int(ga_k)
            played[team] = played.get(team, 0) + 1
            gf[team] = gf.get(team, 0) + gf_v
            ga[team] = ga.get(team, 0) + ga_v
            p = 3 if gf_v > ga_v else (1 if gf_v == ga_v else 0)
            pts[team] = pts.get(team, 0) + p
    live = df[df["season"] == settings.live_season]
    teams = sorted(set(live["home"]) | set(live["away"]))
    table = pd.DataFrame([{
        "team": t, "played": played.get(t, 0), "points": pts.get(t, 0),
        "gf": gf.get(t, 0), "ga": ga.get(t, 0),
        "gd": gf.get(t, 0) - ga.get(t, 0),
    } for t in teams])
    return table


def real_h2h_matches(league: str, idx: dict[str, int]) -> list[tuple[int, int, int, int]]:
    """Finished live-season fixtures as (home_idx, away_idx, hg, ag)."""
    df = pd.read_csv(settings.data_dir / f"fixtures_{league}.csv",
                     dtype={"season": str})
    fin = df[(df["status"] == "finished") & (df["season"] == settings.live_season)]
    out = []
    for _, r in fin.iterrows():
        out.append((idx[r["home"]], idx[r["away"]],
                    int(r["home_goals"]), int(r["away_goals"])))
    return out


def _mini_table(group: list[int],
                matches: list[tuple[int, int, int, int]]) -> dict[int, tuple[int, int]]:
    """(h2h_points, h2h_gd) per team from matches within the group."""
    gset = set(group)
    hpts: dict[int, int] = {t: 0 for t in group}
    hgd: dict[int, int] = {t: 0 for t in group}
    for h, a, hg, ag in matches:
        if h in gset and a in gset:
            if hg > ag:
                hpts[h] += 3
            elif hg < ag:
                hpts[a] += 3
            else:
                hpts[h] += 1
                hpts[a] += 1
            hgd[h] += hg - ag
            hgd[a] += ag - hg
    return {t: (hpts[t], hgd[t]) for t in group}


def rank_teams(pts: np.ndarray, gf: np.ndarray, ga: np.ndarray,
               matches: list[tuple[int, int, int, int]],
               league: str) -> np.ndarray:
    """Final table order (best first) with league-specific tie-breaks."""
    gd = gf - ga
    # Primary sort by points desc; resolve tied groups below.
    order = np.argsort(-pts, kind="stable")
    pts_sorted = pts[order]
    # Find tied-on-points groups.
    result: list[int] = []
    i = 0
    n = len(order)
    use_h2h = league in H2H_TIEBREAK_LEAGUES
    while i < n:
        j = i + 1
        while j < n and pts_sorted[j] == pts_sorted[i]:
            j += 1
        group = order[i:j].tolist()
        if len(group) > 1 and use_h2h:
            mini = _mini_table(group, matches)
            group.sort(key=lambda t: (-mini[t][0], -mini[t][1],
                                      -gd[t], -gf[t], t))
        elif len(group) > 1:
            group.sort(key=lambda t: (-gd[t], -gf[t], t))
        result.extend(group)
        i = j
    return np.array(result, dtype=int)


def _load_dc_rho(league: str) -> float | None:
    """Return fitted Dixon-Coles rho from params_{league}.json, or None."""
    params_path = settings.data_dir / f"params_{league}.json"
    if not params_path.exists():
        return None
    try:
        params = json.loads(params_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    dc = params.get("dc")
    if not isinstance(dc, dict) or dc.get("rho") is None:
        return None
    try:
        rho = float(dc["rho"])
    except (TypeError, ValueError):
        return None
    return rho if np.isfinite(rho) else None


def sample_scorelines(
    upcoming: pd.DataFrame,
    rho: float | None,
    n_runs: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample (home_goals, away_goals) matrices of shape (n_runs, n_fixtures).

    When ``rho`` is present and ``upcoming`` carries valid ensemble 1X2
    probabilities (``p_away_ens``, ``p_draw_ens``, ``p_home_ens``), builds each
    fixture's Dixon-Coles scoreline grid, reshapes it to match the calibrated
    ensemble marginals, and samples exact scorelines via vectorized discrete CDF
    inverse transform. Otherwise falls back gracefully to independent Poisson
    sampling parameterized by ``xg_home`` / ``xg_away``.
    """
    m = len(upcoming)
    if m == 0:
        return np.empty((n_runs, 0), dtype=int), np.empty((n_runs, 0), dtype=int)

    xg_h = np.clip(
        pd.to_numeric(upcoming["xg_home"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        0.0, None,
    )
    xg_a = np.clip(
        pd.to_numeric(upcoming["xg_away"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        0.0, None,
    )
    ens_cols = ["p_away_ens", "p_draw_ens", "p_home_ens"]
    if rho is None or not set(ens_cols).issubset(upcoming.columns):
        return rng.poisson(xg_h, size=(n_runs, m)), rng.poisson(xg_a, size=(n_runs, m))

    p_ens = upcoming[ens_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    p_sum = p_ens.sum(axis=1)
    valid = (
        np.all(np.isfinite(p_ens), axis=1)
        & np.all(p_ens >= 0.0, axis=1)
        & (p_sum > 0.0)
        & np.isfinite(xg_h)
        & np.isfinite(xg_a)
    )

    sh_all = np.empty((n_runs, m), dtype=int)
    sa_all = np.empty((n_runs, m), dtype=int)

    valid_idx = np.flatnonzero(valid)
    if len(valid_idx):
        cdfs: list[np.ndarray] = []
        grid_sizes: list[int] = []
        fallback_mask = np.zeros(len(valid_idx), dtype=bool)
        for pos, i in enumerate(valid_idx):
            target = p_ens[i] / p_sum[i]
            grid = dc_scoreline_grid(float(xg_h[i]), float(xg_a[i]), float(rho))
            reshaped = reshape_grid_to_marginals(grid, target)
            total = float(reshaped.sum())
            if not np.isfinite(total) or total <= 0.0:
                fallback_mask[pos] = True
                cdfs.append(np.empty(0, dtype=float))
                grid_sizes.append(0)
                continue
            cdf = np.cumsum(reshaped.ravel())
            cdf = cdf / cdf[-1]
            cdf[-1] = 1.0
            cdfs.append(cdf)
            grid_sizes.append(reshaped.shape[0])

        use_cdf = np.flatnonzero(~fallback_mask)
        if len(use_cdf):
            u = rng.random((n_runs, len(use_cdf)))
            for j, pos in enumerate(use_cdf):
                i = valid_idx[pos]
                cdf = cdfs[pos]
                size = grid_sizes[pos]
                flat = np.minimum(np.searchsorted(cdf, u[:, j], side="right"), size * size - 1)
                sh_all[:, i] = flat // size
                sa_all[:, i] = flat % size

        if fallback_mask.any():
            fb_idx = valid_idx[fallback_mask]
            sh_all[:, fb_idx] = rng.poisson(xg_h[fb_idx], size=(n_runs, len(fb_idx)))
            sa_all[:, fb_idx] = rng.poisson(xg_a[fb_idx], size=(n_runs, len(fb_idx)))

    invalid_idx = np.flatnonzero(~valid)
    if len(invalid_idx):
        sh_all[:, invalid_idx] = rng.poisson(xg_h[invalid_idx], size=(n_runs, len(invalid_idx)))
        sa_all[:, invalid_idx] = rng.poisson(xg_a[invalid_idx], size=(n_runs, len(invalid_idx)))

    return sh_all, sa_all


def simulate_league(league: str) -> pd.DataFrame:
    n_teams = int(settings.leagues[league]["n_teams"])
    table = current_table(league)
    upcoming = predict_upcoming(league)
    if upcoming.empty:
        log.warning("no_upcoming_fixtures", league=league)

    teams = table["team"].tolist()
    idx = {t: i for i, t in enumerate(teams)}
    base_pts = table.set_index("team")["points"].to_numpy(dtype=float)
    base_gf = table.set_index("team")["gf"].to_numpy(dtype=float)
    base_ga = table.set_index("team")["ga"].to_numpy(dtype=float)
    real_matches = real_h2h_matches(league, idx)

    rng = np.random.default_rng(settings.simulation_seed)
    n = settings.simulation_runs
    rho = _load_dc_rho(league)
    sh_all, sa_all = sample_scorelines(upcoming, rho, n, rng)

    has_upcoming = len(upcoming) > 0
    if has_upcoming:
        home_idx = upcoming["home"].map(idx).to_numpy()
        away_idx = upcoming["away"].map(idx).to_numpy()
        home_pts_all = np.where(sh_all > sa_all, 3.0, np.where(sh_all == sa_all, 1.0, 0.0))
        away_pts_all = np.where(sa_all > sh_all, 3.0, np.where(sh_all == sa_all, 1.0, 0.0))

    titles = np.zeros(len(teams))
    top4 = np.zeros(len(teams))
    releg = np.zeros(len(teams))
    drop_zone = 3 if n_teams == 20 else 2
    use_h2h = league in H2H_TIEBREAK_LEAGUES

    for run_i in range(n):
        pts = base_pts.copy()
        gf = base_gf.copy()
        ga = base_ga.copy()
        if has_upcoming:
            sh = sh_all[run_i]
            sa = sa_all[run_i]
            np.add.at(pts, home_idx, home_pts_all[run_i])
            np.add.at(pts, away_idx, away_pts_all[run_i])
            np.add.at(gf, home_idx, sh)
            np.add.at(ga, home_idx, sa)
            np.add.at(gf, away_idx, sa)
            np.add.at(ga, away_idx, sh)
            sim_matches = (
                list(zip(home_idx.tolist(), away_idx.tolist(), sh.tolist(), sa.tolist()))
                if use_h2h
                else []
            )
        else:
            sim_matches = []
        order = rank_teams(pts, gf, ga, real_matches + sim_matches, league)
        titles[order[0]] += 1
        top4[order[:4]] += 1
        releg[order[-drop_zone:]] += 1

    odds = pd.DataFrame({
        "team": teams,
        "p_title": titles / n,
        "p_top4": top4 / n,
        "p_relegation": releg / n,
        "sims": n,
        "sim_date": date.today().isoformat(),
    }).sort_values("p_title", ascending=False).reset_index(drop=True)
    assert abs(odds["p_title"].sum() - 1.0) < 1e-9, "title odds must sum to 1"
    assert abs(odds["p_top4"].sum() - 4.0) < 1e-9, "top-4 odds must sum to 4"
    assert abs(odds["p_relegation"].sum() - drop_zone) < 1e-9, "drop odds mismatch"
    return odds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Monte Carlo season simulations.")
    parser.add_argument("--leagues", nargs="*", default=settings.league_order,
                        choices=settings.league_order)
    args = parser.parse_args(argv)
    hist_path = settings.data_dir / "odds_history.csv"
    for league in args.leagues:
        odds = simulate_league(league)
        odds.to_csv(settings.data_dir / f"odds_{league}.csv", index=False)
        snap = odds[["team", "p_title", "p_top4", "p_relegation"]].copy()
        snap["date"] = date.today().isoformat()
        snap["league"] = league
        snap.to_csv(hist_path, mode="a", header=not hist_path.exists(), index=False)
        log.info("odds_written", league=league,
                 leader=f"{odds.iloc[0]['team']} {odds.iloc[0]['p_title']:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
