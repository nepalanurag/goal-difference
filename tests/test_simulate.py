"""Tests for etl.simulate: Dixon-Coles reshaped scoreline sampling & fallbacks."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from etl import config as cfg
from etl import simulate
from etl.fit import dc_scoreline_grid, reshape_grid_to_marginals
from etl.team_names import CANONICAL


def test_sample_scorelines_matches_ensemble_marginals():
    upcoming = pd.DataFrame([
        {"xg_home": 1.5, "xg_away": 1.5, "p_away_ens": 0.10, "p_draw_ens": 0.20, "p_home_ens": 0.70},
        {"xg_home": 1.5, "xg_away": 1.5, "p_away_ens": 0.65, "p_draw_ens": 0.20, "p_home_ens": 0.15},
        {"xg_home": 1.1, "xg_away": 1.1, "p_away_ens": 0.25, "p_draw_ens": 0.50, "p_home_ens": 0.25},
    ])
    rng = np.random.default_rng(42)
    sh, sa = simulate.sample_scorelines(upcoming, rho=-0.06, n_runs=20_000, rng=rng)
    assert sh.shape == (20_000, 3)
    assert sa.shape == (20_000, 3)

    for i, row in upcoming.iterrows():
        p_away = float((sh[:, i] < sa[:, i]).mean())
        p_draw = float((sh[:, i] == sa[:, i]).mean())
        p_home = float((sh[:, i] > sa[:, i]).mean())
        assert abs(p_away - row["p_away_ens"]) < 0.015
        assert abs(p_draw - row["p_draw_ens"]) < 0.015
        assert abs(p_home - row["p_home_ens"]) < 0.015


def test_sample_scorelines_preserves_dc_low_score_dependence():
    xg_h, xg_a, rho = 1.3, 1.1, -0.10
    p_ens = np.array([0.25, 0.30, 0.45])
    upcoming = pd.DataFrame([{
        "xg_home": xg_h, "xg_away": xg_a,
        "p_away_ens": p_ens[0], "p_draw_ens": p_ens[1], "p_home_ens": p_ens[2],
    }])
    expected_grid = reshape_grid_to_marginals(dc_scoreline_grid(xg_h, xg_a, rho), p_ens)

    rng = np.random.default_rng(7)
    sh, sa = simulate.sample_scorelines(upcoming, rho=rho, n_runs=25_000, rng=rng)
    for h, a in ((0, 0), (1, 0), (0, 1), (1, 1), (2, 1)):
        emp = float(((sh[:, 0] == h) & (sa[:, 0] == a)).mean())
        assert abs(emp - expected_grid[h, a]) < 0.01


def test_sample_scorelines_fallbacks():
    rng = np.random.default_rng(42)
    empty = pd.DataFrame(columns=["xg_home", "xg_away"])
    sh_e, sa_e = simulate.sample_scorelines(empty, rho=-0.05, n_runs=100, rng=rng)
    assert sh_e.shape == (100, 0) and sa_e.shape == (100, 0)

    # Missing p_*_ens columns -> falls back to independent Poisson.
    no_ens = pd.DataFrame([{"xg_home": 2.0, "xg_away": 0.5}])
    sh_p, sa_p = simulate.sample_scorelines(no_ens, rho=-0.05, n_runs=10_000, rng=rng)
    assert abs(sh_p[:, 0].mean() - 2.0) < 0.05
    assert abs(sa_p[:, 0].mean() - 0.5) < 0.05

    # Missing rho (None) -> falls back to independent Poisson even if p_*_ens present.
    with_ens = pd.DataFrame([{
        "xg_home": 1.8, "xg_away": 0.6,
        "p_away_ens": 0.80, "p_draw_ens": 0.10, "p_home_ens": 0.10,
    }])
    sh_n, sa_n = simulate.sample_scorelines(with_ens, rho=None, n_runs=10_000, rng=rng)
    assert sh_n[:, 0].mean() > sa_n[:, 0].mean() + 0.9


def _write_league_fixtures(tmp_path, league: str, teams: list[str], upcoming_pairs: list[tuple[str, str]]):
    rows = []
    # Give every team identical baseline stats except remaining matches.
    for i in range(0, len(teams), 2):
        rows.append({
            "fixture_id": f"fin-{i}", "date": "2026-08-15", "season": cfg.settings.live_season,
            "league": league, "home": teams[i], "away": teams[i + 1],
            "home_goals": 1, "away_goals": 1, "status": "finished",
        })
    for j, (h, a) in enumerate(upcoming_pairs):
        rows.append({
            "fixture_id": f"up-{j}", "date": "2026-08-22", "season": cfg.settings.live_season,
            "league": league, "home": h, "away": a,
            "home_goals": None, "away_goals": None, "status": "scheduled",
        })
    pd.DataFrame(rows).to_csv(tmp_path / f"fixtures_{league}.csv", index=False)


def test_simulate_league_uses_ensemble_marginals_end_to_end(tmp_path, monkeypatch):
    teams = sorted(CANONICAL["pl"])[:20]
    _write_league_fixtures(tmp_path, "pl", teams, [(teams[0], teams[1])])
    (tmp_path / "params_pl.json").write_text(json.dumps({"dc": {"rho": -0.06}}))

    # Symmetric xg_home == xg_away == 1.2, but ensemble strongly favors home team[0].
    mock_up = pd.DataFrame([{
        "fixture_id": "up-0", "date": "2026-08-22", "home": teams[0], "away": teams[1],
        "xg_home": 1.2, "xg_away": 1.2,
        "p_away_ens": 0.05, "p_draw_ens": 0.15, "p_home_ens": 0.80,
    }])
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "simulation_runs", 2000)
    monkeypatch.setattr(simulate, "predict_upcoming", lambda league: mock_up)

    odds = simulate.simulate_league("pl")
    assert abs(odds["p_title"].sum() - 1.0) < 1e-9
    assert abs(odds["p_top4"].sum() - 4.0) < 1e-9
    assert abs(odds["p_relegation"].sum() - 3.0) < 1e-9

    p0 = float(odds.loc[odds["team"] == teams[0], "p_title"].iloc[0])
    p1 = float(odds.loc[odds["team"] == teams[1], "p_title"].iloc[0])
    assert p0 > 0.70 and p1 < 0.10


def test_simulate_league_graceful_fallback_without_params_or_ens(tmp_path, monkeypatch):
    teams = sorted(CANONICAL["bundesliga"])[:18]
    _write_league_fixtures(tmp_path, "bundesliga", teams, [(teams[0], teams[1])])

    mock_up = pd.DataFrame([{
        "fixture_id": "up-0", "date": "2026-08-22", "home": teams[0], "away": teams[1],
        "xg_home": 2.2, "xg_away": 0.4,
    }])
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "simulation_runs", 500)
    monkeypatch.setattr(simulate, "predict_upcoming", lambda league: mock_up)

    odds = simulate.simulate_league("bundesliga")
    assert abs(odds["p_title"].sum() - 1.0) < 1e-9
    assert abs(odds["p_top4"].sum() - 4.0) < 1e-9
    assert abs(odds["p_relegation"].sum() - 2.0) < 1e-9
    assert abs(odds["p_relegation_playoff"].sum() - 1.0) < 1e-9
    p0 = float(odds.loc[odds["team"] == teams[0], "p_title"].iloc[0])
    p1 = float(odds.loc[odds["team"] == teams[1], "p_title"].iloc[0])
    assert p0 > p1


def test_seriea_spareggio_parameter_uncertainty_and_leverage(tmp_path, monkeypatch):
    # Serie A tied top-2 teams must resolve via ~50/50 spareggio when equal strength
    teams = sorted(CANONICAL["seriea"])[:20]
    _write_league_fixtures(tmp_path, "seriea", teams, [(teams[0], teams[1])])
    (tmp_path / "params_seriea.json").write_text(json.dumps({
        "dc": {
            "rho": -0.06,
            "attack": {t: 0.0 for t in teams},
            "defense": {t: 0.0 for t in teams},
            "eff_matches": {t: 15.0 for t in teams},
        }
    }))
    # Upcoming draw guaranteed -> teams[0] and teams[1] end tied at top -> spareggio coin flip!
    mock_up = pd.DataFrame([{
        "fixture_id": "up-0", "date": "2026-08-22", "home": teams[0], "away": teams[1],
        "xg_home": 1.1, "xg_away": 1.1,
        "p_away_ens": 0.40, "p_draw_ens": 0.20, "p_home_ens": 0.40,
    }])
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "simulation_runs", 1000)
    monkeypatch.setattr(simulate, "predict_upcoming", lambda league: mock_up)

    odds, lev = simulate.simulate_league("seriea", return_leverage=True)
    assert abs(odds["p_title"].sum() - 1.0) < 1e-9
    assert abs(odds["p_relegation_playoff"].sum()) < 1e-9
    p0 = float(odds.loc[odds["team"] == teams[0], "p_title"].iloc[0])
    p1 = float(odds.loc[odds["team"] == teams[1], "p_title"].iloc[0])
    assert 0.35 < p0 < 0.65 and 0.35 < p1 < 0.65
    assert len(lev) == 1
    assert lev.iloc[0]["home_title_swing"] > 0.50
    assert lev.iloc[0]["away_title_swing"] > 0.50
