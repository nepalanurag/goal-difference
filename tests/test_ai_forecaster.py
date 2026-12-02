"""Tests for etl.ai_forecaster: horizon window, orphan pruning, newly-scored count."""
from __future__ import annotations

import pandas as pd

from etl import ai_forecaster, ledger
from etl.config import settings


def test_forecast_league_limits_to_matchweek_and_prunes_orphans(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    pd.DataFrame([
        {"fixture_id": "f1", "date": "2026-10-24", "season": "2026", "league": "pl",
         "home": "Arsenal", "away": "Chelsea", "home_goals": None, "away_goals": None, "status": "scheduled"},
        {"fixture_id": "f2", "date": "2026-12-20", "season": "2026", "league": "pl",
         "home": "Arsenal", "away": "Everton", "home_goals": None, "away_goals": None, "status": "scheduled"},
    ]).to_csv(tmp_path / "fixtures_pl.csv", index=False)

    # Pre-seed ledger with an orphaned unscored rescheduled fixture
    ledger.init_ledger("pl")
    ledger.append_predictions("pl", [{
        "fixture_date": "2026-10-20", "home": "Arsenal", "away": "Chelsea",
        "p_home_poisson": 0.5, "p_draw_poisson": 0.25, "p_away_poisson": 0.25,
        "p_home_ml": 0.5, "p_draw_ml": 0.25, "p_away_ml": 0.25,
        "p_home_ens": 0.5, "p_draw_ens": 0.25, "p_away_ens": 0.25,
        "model_version": "v0",
    }])

    fake_preds = pd.DataFrame([
        {"fixture_id": "f1", "date": "2026-10-24", "home": "Arsenal", "away": "Chelsea",
         "p_home_poisson": 0.6, "p_draw_poisson": 0.2, "p_away_poisson": 0.2,
         "p_home_ml": 0.6, "p_draw_ml": 0.2, "p_away_ml": 0.2,
         "p_home_ens": 0.6, "p_draw_ens": 0.2, "p_away_ens": 0.2,
         "xg_home": 1.5, "xg_away": 0.8, "model_version": "v1"},
        {"fixture_id": "f2", "date": "2026-12-20", "home": "Arsenal", "away": "Everton",
         "p_home_poisson": 0.7, "p_draw_poisson": 0.2, "p_away_poisson": 0.1,
         "p_home_ml": 0.7, "p_draw_ml": 0.2, "p_away_ml": 0.1,
         "p_home_ens": 0.7, "p_draw_ens": 0.2, "p_away_ens": 0.1,
         "xg_home": 1.8, "xg_away": 0.5, "model_version": "v1"},
    ])
    monkeypatch.setattr(ai_forecaster.fit, "predict_upcoming", lambda lg: fake_preds)
    n = ai_forecaster.forecast_league("pl", horizon_days=7)
    assert n == 1
    led = pd.read_csv(tmp_path / "predictions_ledger_pl.csv")
    assert list(led["fixture_date"]) == ["2026-10-24"]


def test_score_unscored_counts_only_newly_scored(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    pd.DataFrame([
        {"fixture_id": "f1", "date": "2026-10-10", "season": "2026", "league": "pl",
         "home": "Arsenal", "away": "Chelsea", "home_goals": 2, "away_goals": 0, "status": "finished"},
        {"fixture_id": "f2", "date": "2026-10-17", "season": "2026", "league": "pl",
         "home": "Liverpool", "away": "Everton", "home_goals": 1, "away_goals": 1, "status": "finished"},
    ]).to_csv(tmp_path / "fixtures_pl.csv", index=False)

    ledger.init_ledger("pl")
    ledger.append_predictions("pl", [
        {"fixture_date": "2026-10-10", "home": "Arsenal", "away": "Chelsea",
         "p_home_poisson": 0.6, "p_draw_poisson": 0.2, "p_away_poisson": 0.2,
         "p_home_ml": 0.6, "p_draw_ml": 0.2, "p_away_ml": 0.2,
         "p_home_ens": 0.6, "p_draw_ens": 0.2, "p_away_ens": 0.2, "model_version": "v1"},
        {"fixture_date": "2026-10-17", "home": "Liverpool", "away": "Everton",
         "p_home_poisson": 0.5, "p_draw_poisson": 0.3, "p_away_poisson": 0.2,
         "p_home_ml": 0.5, "p_draw_ml": 0.3, "p_away_ml": 0.2,
         "p_home_ens": 0.5, "p_draw_ens": 0.3, "p_away_ens": 0.2, "model_version": "v1"},
    ])
    # First score row 1 only
    ledger.score_league("pl", pd.DataFrame([
        {"fixture_date": "2026-10-10", "home": "Arsenal", "away": "Chelsea", "result": 2},
    ]))
    # Now score_unscored must report ONLY row 2 as newly_scored
    stats = ai_forecaster.score_unscored("pl")
    assert stats["newly_scored"] == 1


def test_cohort_decay_watch_ignores_stale_v0_and_team_news_damping(tmp_path, monkeypatch):
    import json
    from etl import team_news
    monkeypatch.setattr(settings, "data_dir", tmp_path)

    # Team news damping & MAX_TEAM_DRAG=0.20 cap check
    ka, da, att, dfn = team_news._compute_team_drags([
        {"player": "Star1", "bucket": "out", "kind": "injured", "position": "FWD",
         "minutes": 2700, "goals": 25, "assists": 10, "chance_this_round": 0},
        {"player": "Star2", "bucket": "out", "kind": "injured", "position": "FWD",
         "minutes": 2700, "goals": 20, "assists": 10, "chance_this_round": 0},
        {"player": "Star3", "bucket": "out", "kind": "injured", "position": "FWD",
         "minutes": 2700, "goals": 20, "assists": 10, "chance_this_round": 0},
    ], [
        {"name": "Star1", "starts": 30, "minutes": 2700, "goals": 25, "assists": 10},
        {"name": "Star2", "starts": 30, "minutes": 2700, "goals": 20, "assists": 10},
        {"name": "Star3", "starts": 30, "minutes": 2700, "goals": 20, "assists": 10},
    ])
    assert ka == 3 and 0.0 < att <= 0.20 and dfn == 0.0

    # Seed bad v0 legacy rows + good v2 cohort (>=15 matches)
    (tmp_path / "params_pl.json").write_text(json.dumps({
        "chosen_ml": "ordinal_logit", "model_version": "v2",
        "fit_date": "2026-12-02T00:00:00Z",
        "walkforward": {"poisson": {"logloss": 1.0}, "ordinal_logit": {"logloss": 0.98},
                        "ensemble": {"logloss": 0.97}, "baseline": {"logloss": 1.07}},
    }))
    rows = []
    for i in range(5):
        rows.append({
            "fixture_date": f"2026-10-{10+i:02d}", "home": f"H{i}", "away": f"A{i}",
            "p_home_poisson": 0.9, "p_draw_poisson": 0.05, "p_away_poisson": 0.05,
            "p_home_ml": 0.9, "p_draw_ml": 0.05, "p_away_ml": 0.05,
            "p_home_ens": 0.9, "p_draw_ens": 0.05, "p_away_ens": 0.05,
            "model_version": "v0", "result": 0, "logloss_ens": 2.99, "market_logloss": 2.8,
        })
    for i in range(16):
        rows.append({
            "fixture_date": f"2026-11-{10+i:02d}", "home": f"B{i}", "away": f"C{i}",
            "p_home_poisson": 0.6, "p_draw_poisson": 0.2, "p_away_poisson": 0.2,
            "p_home_ml": 0.6, "p_draw_ml": 0.2, "p_away_ml": 0.2,
            "p_home_ens": 0.6, "p_draw_ens": 0.2, "p_away_ens": 0.2,
            "model_version": "v2", "result": 2, "logloss_ens": 0.51, "market_logloss": 0.55,
        })
    pd.DataFrame(rows).to_csv(tmp_path / "predictions_ledger_pl.csv", index=False)
    memo = ai_forecaster.build_memo(["pl"], {}, pd.Timestamp("2026-12-02").date())
    assert "[cohort:v2, n=16]" in memo
    assert "DECAY FLAG" not in memo
