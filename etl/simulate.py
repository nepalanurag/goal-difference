"""Simulate: 10,000 Monte Carlo season run-outs per league.

From the current table and the remaining fixtures, each run samples remaining
fixture scorelines from the Dixon-Coles grid reshaped to the calibrated ensemble
1X2 marginals, perturbed across hierarchical parameter-uncertainty draws
N(theta_hat, sigma_team^2) when fitted team effective-match weights are present.
Updates points/goals dynamically and records finishing odds and match leverage.
Tie-breaks follow each league's rules:

  LaLiga, Serie A     points -> H2H points -> H2H GD -> overall GD -> goals
                      (Serie A also resolves tied 1st and 17th/18th via spareggio.)
  Premier League      points -> goal difference -> goals scored
  Bundesliga, Ligue 1 points -> GD -> GF; tracks 16th relegation playoff too.

Outputs per-league data/odds_{league}.csv and data/match_leverage_{league}.csv
and appends a date-stamped snapshot to data/odds_history.csv.

Usage: python -m etl.simulate [--leagues ...]
"""
from __future__ import annotations

import argparse
import json
from datetime import date
import math

import numpy as np
import pandas as pd

from .config import settings
from .fit import dc_scoreline_grid, predict_upcoming, reshape_grid_to_marginals
from .logging_setup import get_logger

log = get_logger(__name__)

H2H_TIEBREAK_LEAGUES = {"laliga", "seriea"}
PLAYOFF_16TH_LEAGUES = {"bundesliga", "ligue1"}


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


def _load_dc_params(league: str) -> dict | None:
    """Return fitted Dixon-Coles params dict from params_{league}.json, or None."""
    params_path = settings.data_dir / f"params_{league}.json"
    if not params_path.exists():
        return None
    try:
        params = json.loads(params_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    dc = params.get("dc")
    return dc if isinstance(dc, dict) else None


def _load_dc_rho(league: str) -> float | None:
    """Return fitted Dixon-Coles rho from params_{league}.json, or None."""
    dc = _load_dc_params(league)
    if dc is None or dc.get("rho") is None:
        return None
    try:
        rho = float(dc["rho"])
    except (TypeError, ValueError):
        return None
    return rho if np.isfinite(rho) else None


def _neutral_spareggio_prob(dc: dict | None, t0: str, t1: str) -> float:
    """Neutral-ground single-match win probability P(t0 beats t1)."""
    if not dc:
        return 0.5
    att = dc.get("attack") or {}
    dfn = dc.get("defense") or {}
    pa = float(dc.get("prior_attack", 0.0))
    pd_ = float(dc.get("prior_defense", 0.0))
    diff = (float(att.get(t0, pa)) - float(dfn.get(t1, pd_))) - (
        float(att.get(t1, pa)) - float(dfn.get(t0, pd_))
    )
    return float(1.0 / (1.0 + math.exp(-max(-5.0, min(5.0, diff * 1.25)))))


def _resolve_seriea_spareggio(
    order: np.ndarray,
    pts: np.ndarray,
    teams: list[str],
    dc: dict | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate Serie A neutral-venue single-match playoff for tied 1st or 17th/18th."""
    out = order.copy()
    if len(out) >= 2 and pts[out[0]] == pts[out[1]]:
        p0 = _neutral_spareggio_prob(dc, teams[out[0]], teams[out[1]])
        if float(rng.random()) >= p0:
            out[0], out[1] = out[1], out[0]
    if len(out) >= 18 and pts[out[16]] == pts[out[17]]:
        p16 = _neutral_spareggio_prob(dc, teams[out[16]], teams[out[17]])
        if float(rng.random()) >= p16:
            out[16], out[17] = out[17], out[16]
    return out


def _sample_perturbed_scorelines(
    upcoming: pd.DataFrame,
    rho: float | None,
    n_runs: int,
    teams: list[str],
    dc: dict | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample remaining match scorelines across hierarchical DC parameter draws."""
    m = len(upcoming)
    if m == 0:
        return np.empty((n_runs, 0), dtype=int), np.empty((n_runs, 0), dtype=int)
    eff_map = (dc.get("eff_matches") or {}) if dc else {}
    ens_cols = ["p_away_ens", "p_draw_ens", "p_home_ens"]
    if not eff_map or rho is None or not set(ens_cols).issubset(upcoming.columns) or n_runs < 100:
        return sample_scorelines(upcoming, rho, n_runs, rng)

    tix = {t: i for i, t in enumerate(teams)}
    sigmas = np.array(
        [min(0.18, 0.65 / math.sqrt(max(float(eff_map.get(t, 25.0)), 6.0))) for t in teams],
        dtype=float,
    )
    h_idx = upcoming["home"].map(tix).fillna(0).to_numpy(dtype=int)
    a_idx = upcoming["away"].map(tix).fillna(0).to_numpy(dtype=int)
    xg_h0 = np.clip(pd.to_numeric(upcoming["xg_home"], errors="coerce").fillna(1.2).to_numpy(dtype=float), 0.05, None)
    xg_a0 = np.clip(pd.to_numeric(upcoming["xg_away"], errors="coerce").fillna(1.0).to_numpy(dtype=float), 0.05, None)
    p_ens0 = upcoming[ens_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    n_blocks = min(50, max(10, n_runs // 100))
    base_block, rem = divmod(n_runs, n_blocks)
    sh_parts: list[np.ndarray] = []
    sa_parts: list[np.ndarray] = []

    for b in range(n_blocks):
        b_runs = base_block + (1 if b < rem else 0)
        eps_att = rng.normal(0.0, sigmas)
        eps_dfn = rng.normal(0.0, sigmas)
        dlh = np.clip(eps_att[h_idx] - eps_dfn[a_idx], -0.45, 0.45)
        dla = np.clip(eps_att[a_idx] - eps_dfn[h_idx], -0.45, 0.45)

        up_b = upcoming.copy()
        up_b["xg_home"] = xg_h0 * np.exp(dlh)
        up_b["xg_away"] = xg_a0 * np.exp(dla)
        edge = dlh - dla
        logits = np.log(np.clip(p_ens0, 1e-6, 1.0)) + np.stack([-edge, np.zeros_like(edge), edge], axis=1)
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        up_b["p_away_ens"], up_b["p_draw_ens"], up_b["p_home_ens"] = probs.T

        sh_b, sa_b = sample_scorelines(up_b, rho, b_runs, rng)
        sh_parts.append(sh_b)
        sa_parts.append(sa_b)

    return np.vstack(sh_parts), np.vstack(sa_parts)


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


def _tally_outcomes(
    base_pts: np.ndarray,
    base_gf: np.ndarray,
    base_ga: np.ndarray,
    sh_all: np.ndarray,
    sa_all: np.ndarray,
    home_idx: np.ndarray,
    away_idx: np.ndarray,
    real_matches: list[tuple[int, int, int, int]],
    teams: list[str],
    league: str,
    n_teams: int,
    dc: dict | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run season outcome tallies over sampled scoreline matrices."""
    n = sh_all.shape[0]
    m = sh_all.shape[1]
    drop_zone = 3 if n_teams == 20 else 2
    use_h2h = league in H2H_TIEBREAK_LEAGUES
    has_playoff = league in PLAYOFF_16TH_LEAGUES
    is_seriea = league == "seriea"

    if m > 0:
        home_pts_all = np.where(sh_all > sa_all, 3.0, np.where(sh_all == sa_all, 1.0, 0.0))
        away_pts_all = np.where(sa_all > sh_all, 3.0, np.where(sa_all == sh_all, 1.0, 0.0))

    titles = np.zeros(len(teams))
    top4 = np.zeros(len(teams))
    releg = np.zeros(len(teams))
    playoff = np.zeros(len(teams))

    for run_i in range(n):
        pts = base_pts.copy()
        gf = base_gf.copy()
        ga = base_ga.copy()
        if m > 0:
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
                if use_h2h else []
            )
        else:
            sim_matches = []
        order = rank_teams(pts, gf, ga, real_matches + sim_matches, league)
        if is_seriea:
            order = _resolve_seriea_spareggio(order, pts, teams, dc, rng)
        titles[order[0]] += 1
        top4[order[:4]] += 1
        releg[order[-drop_zone:]] += 1
        if has_playoff and len(order) >= 3:
            playoff[order[-3]] += 1

    return titles / n, top4 / n, releg / n, playoff / n


def compute_match_leverage(
    league: str,
    upcoming: pd.DataFrame,
    base_pts: np.ndarray,
    base_gf: np.ndarray,
    base_ga: np.ndarray,
    sh_all: np.ndarray,
    sa_all: np.ndarray,
    idx: dict[str, int],
    real_matches: list[tuple[int, int, int, int]],
    teams: list[str],
    n_teams: int,
    dc: dict | None,
    rng: np.random.Generator,
    horizon_days: int = 7,
    max_runs: int = 2000,
) -> pd.DataFrame:
    """Paired-CRN counterfactual win-vs-loss swings for upcoming matchweek fixtures."""
    cols = [
        "fixture_id", "date", "home", "away",
        "home_title_swing", "home_top4_swing", "home_releg_swing",
        "away_title_swing", "away_top4_swing", "away_releg_swing", "max_leverage",
    ]
    if upcoming.empty or len(sh_all) == 0:
        return pd.DataFrame(columns=cols)

    up = upcoming.reset_index(drop=True)
    dts = pd.to_datetime(up["date"], errors="coerce")
    cutoff = dts.min() + pd.Timedelta(days=horizon_days)
    week_positions = np.flatnonzero((dts <= cutoff).to_numpy())
    if len(week_positions) == 0:
        return pd.DataFrame(columns=cols)

    m_runs = min(int(max_runs), sh_all.shape[0])
    sh_sub = sh_all[:m_runs].copy()
    sa_sub = sa_all[:m_runs].copy()
    home_idx = up["home"].map(idx).fillna(0).to_numpy(dtype=int)
    away_idx = up["away"].map(idx).fillna(0).to_numpy(dtype=int)

    lev_rows = []
    for k in week_positions:
        orig_sh, orig_sa = sh_sub[:, k].copy(), sa_sub[:, k].copy()
        hi, ai = int(home_idx[k]), int(away_idx[k])

        sh_sub[:, k] = 2
        sa_sub[:, k] = 0
        t_hw, f_hw, r_hw, _ = _tally_outcomes(
            base_pts, base_gf, base_ga, sh_sub, sa_sub, home_idx, away_idx,
            real_matches, teams, league, n_teams, dc, rng,
        )

        sh_sub[:, k] = 0
        sa_sub[:, k] = 2
        t_aw, f_aw, r_aw, _ = _tally_outcomes(
            base_pts, base_gf, base_ga, sh_sub, sa_sub, home_idx, away_idx,
            real_matches, teams, league, n_teams, dc, rng,
        )

        sh_sub[:, k], sa_sub[:, k] = orig_sh, orig_sa

        ht_s = float(t_hw[hi] - t_aw[hi])
        h4_s = float(f_hw[hi] - f_aw[hi])
        hr_s = float(r_aw[hi] - r_hw[hi])
        at_s = float(t_aw[ai] - t_hw[ai])
        a4_s = float(f_aw[ai] - f_hw[ai])
        ar_s = float(r_hw[ai] - r_aw[ai])
        max_l = max(abs(ht_s), abs(h4_s), abs(hr_s), abs(at_s), abs(a4_s), abs(ar_s))
        r = up.iloc[k]
        lev_rows.append({
            "fixture_id": str(r.get("fixture_id", "")),
            "date": str(r["date"])[:10],
            "home": str(r["home"]),
            "away": str(r["away"]),
            "home_title_swing": ht_s,
            "home_top4_swing": h4_s,
            "home_releg_swing": hr_s,
            "away_title_swing": at_s,
            "away_top4_swing": a4_s,
            "away_releg_swing": ar_s,
            "max_leverage": max_l,
        })
    return pd.DataFrame(lev_rows).sort_values("max_leverage", ascending=False).reset_index(drop=True)


def simulate_league(league: str, return_leverage: bool = False):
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
    dc = _load_dc_params(league)
    rho = _load_dc_rho(league)
    sh_all, sa_all = _sample_perturbed_scorelines(upcoming, rho, n, teams, dc, rng)

    has_upcoming = len(upcoming) > 0
    home_idx = upcoming["home"].map(idx).fillna(0).to_numpy(dtype=int) if has_upcoming else np.empty(0, dtype=int)
    away_idx = upcoming["away"].map(idx).fillna(0).to_numpy(dtype=int) if has_upcoming else np.empty(0, dtype=int)

    p_title, p_top4, p_releg, p_playoff = _tally_outcomes(
        base_pts, base_gf, base_ga, sh_all, sa_all, home_idx, away_idx,
        real_matches, teams, league, n_teams, dc, rng,
    )
    drop_zone = 3 if n_teams == 20 else 2

    odds = pd.DataFrame({
        "team": teams,
        "p_title": p_title,
        "p_top4": p_top4,
        "p_relegation": p_releg,
        "p_relegation_playoff": p_playoff,
        "sims": n,
        "sim_date": date.today().isoformat(),
    }).sort_values("p_title", ascending=False).reset_index(drop=True)
    assert abs(odds["p_title"].sum() - 1.0) < 1e-9, "title odds must sum to 1"
    assert abs(odds["p_top4"].sum() - 4.0) < 1e-9, "top-4 odds must sum to 4"
    assert abs(odds["p_relegation"].sum() - drop_zone) < 1e-9, "drop odds mismatch"
    if league in PLAYOFF_16TH_LEAGUES:
        assert abs(odds["p_relegation_playoff"].sum() - 1.0) < 1e-9, "playoff odds must sum to 1"

    if not return_leverage:
        return odds
    lev = compute_match_leverage(
        league, upcoming, base_pts, base_gf, base_ga, sh_all, sa_all,
        idx, real_matches, teams, n_teams, dc, rng,
    )
    return odds, lev


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Monte Carlo season simulations.")
    parser.add_argument("--leagues", nargs="*", default=settings.league_order,
                        choices=settings.league_order)
    args = parser.parse_args(argv)
    hist_path = settings.data_dir / "odds_history.csv"
    for league in args.leagues:
        odds, leverage = simulate_league(league, return_leverage=True)
        odds.to_csv(settings.data_dir / f"odds_{league}.csv", index=False)
        leverage.to_csv(settings.data_dir / f"match_leverage_{league}.csv", index=False)
        snap = odds[["team", "p_title", "p_top4", "p_relegation"]].copy()
        snap["date"] = date.today().isoformat()
        snap["league"] = league
        snap.to_csv(hist_path, mode="a", header=not hist_path.exists(), index=False)
        log.info("odds_written", league=league,
                 leader=f"{odds.iloc[0]['team']} {odds.iloc[0]['p_title']:.1%}",
                 n_leverage=len(leverage))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
