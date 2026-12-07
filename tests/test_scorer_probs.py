"""Tests for etl/scorer_probs.py (Phase 8.2 math)."""
from __future__ import annotations

import math

import pytest

from etl.scorer_probs import (
    PENALTY_UPLIFT,
    POS_PRIOR_PER90,
    PRIOR_90S,
    PRIOR_GOALS,
    _expected_minutes,
    evaluate_lineup_calibration,
    normalize_laliga_team,
    scorer_prob,
    shrunk_per90,
)


def test_shrunk_per90_regresses_to_prior():
    # 5 goals in 450 minutes: (5+2)/(5+10) = 7/15
    assert shrunk_per90(5, 450) == (5 + PRIOR_GOALS) / (5 + PRIOR_90S)
    # tiny sample regresses hard toward the prior
    tiny = shrunk_per90(1, 20)
    prior = PRIOR_GOALS / PRIOR_90S
    assert abs(tiny - prior) < abs(1 / (20 / 90) - prior)
    # big sample converges toward the raw rate (prior weight fades)
    big = shrunk_per90(30, 2700)
    assert PRIOR_GOALS / PRIOR_90S < big < 30 / 30
    assert abs(big - 30 / 30) < 0.25


def test_scorer_prob_is_one_minus_exp():
    x_minutes, team_xg, league_avg = 90.0, 1.8, 1.5
    rate = shrunk_per90(5, 450)
    x = rate * (x_minutes / 90.0) * (team_xg / league_avg)
    assert scorer_prob(rate, x_minutes, team_xg, league_avg) == \
        1 - math.exp(-x)


def test_scorer_prob_scales_with_team_xg():
    rate = shrunk_per90(5, 450)
    low = scorer_prob(rate, 90.0, 1.0, 1.5)
    high = scorer_prob(rate, 90.0, 2.5, 1.5)
    assert high > low


def test_penalty_uplift_multiplies_x():
    rate = shrunk_per90(5, 450)
    base = scorer_prob(rate, 90.0, 1.8, 1.5)
    boosted = scorer_prob(rate, 90.0, 1.8, 1.5, penalty=True)
    x = -math.log(1 - base)
    assert boosted == pytest.approx(1 - math.exp(-x * PENALTY_UPLIFT))
    assert boosted > base


def test_expected_minutes_capped_at_90():
    assert _expected_minutes({"minutes": 450, "appearances": 5}) == 90.0
    assert _expected_minutes({"minutes": 450, "appearances": 5,
                              "starts": 5, "_league": "x"}) == 90.0
    # per-appearance rate below 90 is kept
    assert _expected_minutes({"minutes": 200, "appearances": 5}) == 40.0
    # PL non-starter with no starts: bench-role cap
    assert _expected_minutes({"minutes": 120, "appearances": None,
                              "starts": 0, "_league": "pl"}) == 45.0
    # PL starter: minutes per start
    assert _expected_minutes({"minutes": 270, "appearances": None,
                              "starts": 3, "_league": "pl"}) == 90.0


def test_normalize_laliga_team():
    assert normalize_laliga_team("Valencia Club de Fútbol SAD") == "Valencia"
    assert normalize_laliga_team("Club Atlético de Madrid SAD") == "Ath Madrid"
    assert normalize_laliga_team("RCD Espanyol de Barcelona") == "Espanyol"
    assert normalize_laliga_team("Fútbol Club Barcelona") == "Barcelona"
    assert normalize_laliga_team("Real Club Celta de Vigo SAD") == "Celta"
    assert normalize_laliga_team("Real Racing Club SAD") == "Santander"
    # reserve sides and foreign clubs map to None (no team link)
    assert normalize_laliga_team("R. Sociedad B") is None
    assert normalize_laliga_team("RC Celta Fortuna") is None
    assert normalize_laliga_team("Strasbourg") is None
    assert normalize_laliga_team(None) is None


def test_compute_scorer_probs_includes_bundesliga_and_excludes_injured(tmp_path, monkeypatch):
    import json
    import pandas as pd
    from etl import config as cfg
    from etl.scorer_probs import compute_scorer_probs

    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    (tmp_path / "squad_players_bundesliga.json").write_text(json.dumps({
        "players": [
            {"name": "Fit Striker", "team": "Bayern Munich", "position": "FWD",
             "goals": 8, "minutes_est": 720, "appearances": 9, "starts": 8},
            {"name": "Injured Star", "team": "Bayern Munich", "position": "FWD",
             "goals": 10, "minutes_est": 720, "appearances": 9, "starts": 8},
        ]
    }))
    (tmp_path / "team_news_bundesliga.json").write_text(json.dumps({
        "teams": {
            "Bayern Munich": {
                "out": [{"player": "Injured Star", "kind": "injured"}],
                "doubtful": [],
            }
        }
    }))
    pred = pd.DataFrame([{
        "fixture_id": "b1", "date": "2026-11-28",
        "home": "Bayern Munich", "away": "Dortmund",
        "xg_home": 2.4, "xg_away": 1.1,
    }])
    df = compute_scorer_probs({"bundesliga": pred})
    assert list(df["player"]) == ["Fit Striker"]


def test_shrunk_per90_position_priors():
    assert shrunk_per90(0, 0, position="FWD") == pytest.approx(POS_PRIOR_PER90["FWD"])
    assert shrunk_per90(0, 0, position="Centrocampista") == pytest.approx(POS_PRIOR_PER90["MID"])
    assert shrunk_per90(0, 0, position="DEF") == pytest.approx(POS_PRIOR_PER90["DEF"])


def test_pl_pool_blends_fpl_expected_goals(tmp_path, monkeypatch):
    import json
    from etl import config as cfg
    from etl.scorer_probs import load_player_pool

    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    (tmp_path / "raw").mkdir()
    (tmp_path / "players_pl.json").write_text(json.dumps({
        "players": [
            {"id": 10, "web_name": "Saka", "team": "Arsenal",
             "position": "MID", "goals": 4, "minutes": 900},
        ]
    }))
    (tmp_path / "raw" / "fpl_bootstrap_static.json").write_text(json.dumps({
        "teams": [{"id": 1, "name": "Arsenal"}],
        "elements": [{"id": 10, "web_name": "Saka", "team": 1,
                      "starts": 10, "penalties_order": 1, "expected_goals": "8.00"}],
    }))
    pool = load_player_pool("pl")
    assert len(pool) == 1
    assert pool[0]["goals"] == 4.0
    assert pool[0]["eff_goals"] == pytest.approx(0.70 * 8.0 + 0.30 * 4.0)
    assert pool[0]["position"] == "MID"
    assert pool[0]["penalty"] is True


def test_compute_scorer_probs_normalizes_full_squad_to_team_xg(tmp_path, monkeypatch):
    import json
    import pandas as pd
    from etl import config as cfg
    from etl.scorer_probs import compute_scorer_probs

    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    players = [
        {"name": f"Attacker {i}", "team": "Bayern Munich", "position": "FWD" if i < 2 else "MID",
         "goals": 6 - i, "minutes_est": 810, "appearances": 9, "starts": 9}
        for i in range(6)
    ]
    (tmp_path / "squad_players_bundesliga.json").write_text(json.dumps({"players": players}))
    pred = pd.DataFrame([{
        "fixture_id": "b1", "date": "2026-11-28",
        "home": "Bayern Munich", "away": "Dortmund",
        "xg_home": 1.85, "xg_away": 1.15,
    }])
    df = compute_scorer_probs({"bundesliga": pred})
    assert len(df) == 6
    implied_x = sum(-math.log(1.0 - p) for p in df["prob"])
    from etl.scorer_probs import ATT_GOAL_SHARE
    assert implied_x == pytest.approx(1.85 * ATT_GOAL_SHARE, abs=0.01)


def test_evaluate_lineup_calibration(tmp_path, monkeypatch):
    import pandas as pd
    from etl import config as cfg
    from etl.storage import write_parquet

    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    rows = []
    for m_idx in range(7):
        d = f"2025-09-0{m_idx + 1}"
        for p_idx in range(5):
            rows.append({
                "date": d, "espn_id": f"m{m_idx}", "team": "Arsenal",
                "opp": "Chelsea", "is_home": True, "player_id": f"p{p_idx}",
                "player_name": f"Player {p_idx}", "pos": "FWD" if p_idx < 2 else "MID",
                "starter": True, "sub_in": False,
                "goals": 1 if (m_idx % 2 == 0 and p_idx == 0) else 0,
            })
    write_parquet(pd.DataFrame(rows), tmp_path / "lineups_pl.parquet")
    res = evaluate_lineup_calibration("pl", min_prior_apps=5)
    assert res["n"] == 10
    assert 0.0 < res["mean_pred"] < 1.0
    assert 0.0 < res["brier"] < 0.5


def test_compute_scorer_probs_prefers_ensemble_xg_when_present(tmp_path, monkeypatch):
    import json
    import pandas as pd
    from etl import config as cfg
    from etl.scorer_probs import compute_scorer_probs

    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    (tmp_path / "squad_players_bundesliga.json").write_text(json.dumps({
        "players": [
            {"name": "Fit Striker", "team": "Bayern Munich", "position": "FWD",
             "goals": 8, "minutes_est": 720, "appearances": 9, "starts": 8},
        ]
    }))
    pred = pd.DataFrame([{
        "fixture_id": "b1", "date": "2026-11-28",
        "home": "Bayern Munich", "away": "Dortmund",
        "xg_home": 1.20, "xg_away": 1.40,
        "xg_home_ens": 2.35, "xg_away_ens": 0.95,
    }])
    df = compute_scorer_probs({"bundesliga": pred})
    assert float(df.iloc[0]["team_xg"]) == pytest.approx(2.35)
