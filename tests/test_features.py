"""Tests for etl.features: shift(1) no-leakage, Shin odds, Pi/GAP/EB/EWMA, and gating."""
from __future__ import annotations

import json
import math

import pandas as pd
import pytest

from etl import features
from etl.features import (
    EB_PRIOR_WEIGHT,
    ELO_PROMOTED_START,
    ELO_SEASON_PERSIST,
    ELO_START,
    EURO_DAYS_CAP,
    EWMA_ALPHA,
    NEXT_EURO_DAYS_CAP,
    RED_CARD_WEIGHT,
    SQUAD_TOP3_GA_DEFAULT,
    CausalXGCalibrator,
    OnlineOpponentAdjustedRatings,
    PiRatings,
    TeamHistory,
    _season_stakes,
    compute_xg_proxy,
    elo_update,
    feature_columns,
    haversine_km,
    shin_devig,
)


def test_haversine_london_manchester():
    km = haversine_km((51.5074, -0.1278), (53.4808, -2.2426))
    assert 250 < km < 350


def test_team_history_shift1_no_leakage():
    th = TeamHistory()
    assert th.features() == {}
    th.add("2023-08-01", "H", 2, 0, {}, "B", season="2023")
    f = th.features()
    assert f["w5"] == 1 and f["gf5"] == 2 and f["ga5"] == 0
    assert f["ppg"] == 3.0
    # The match just added must NOT appear twice.
    assert f["gf_pg"] == 2.0
    # EB shrunk with K=6 toward default prior (1.35): (6*1.35 + 2) / 7
    expected_eb = (EB_PRIOR_WEIGHT * 1.35 + 2.0) / (EB_PRIOR_WEIGHT + 1.0)
    assert abs(f["gf_eb"] - expected_eb) < 1e-9
    # EWMA updated once from prior 1.35 toward 2.0
    expected_ewma = (1.0 - EWMA_ALPHA) * 1.35 + EWMA_ALPHA * 2.0
    assert abs(f["gf_ewma"] - expected_ewma) < 1e-9


def test_build_features_uses_only_past(tmp_path, monkeypatch):
    """A team's feature row for fixture N uses only fixtures before N."""
    from etl import config as cfg
    rows = [
        # Team A beats B 3-0, then A loses to B 0-1.
        {"fixture_id": "f1", "date": "2023-08-01", "season": "2023",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": 3, "away_goals": 0, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
        {"fixture_id": "f2", "date": "2023-08-08", "season": "2023",
         "league": "pl", "home": "Chelsea", "away": "Arsenal",
         "home_goals": 1, "away_goals": 0, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
    ]
    for c in ["hs", "as_", "hst", "ast", "hf", "af", "hy", "ay", "hr", "ar"]:
        for r in rows:
            r[c] = None
    df = pd.DataFrame(rows)
    df.to_csv(tmp_path / "fixtures_pl.csv", index=False)
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path)

    feats, meta = features.build_features("pl")
    assert len(feats) == 2
    # Fixture 2: Arsenal's features must reflect ONLY the 3-0 win (shift(1)).
    r2 = feats[feats.fixture_id == "f2"].iloc[0]
    assert r2["a_w5"] == 1
    assert r2["a_gf5"] == 3
    assert r2["a_ga5"] == 0
    # Prior before f2 is causal league mean after f1 = (3+0)/2 = 1.5; EB: (6*1.5 + 3)/7
    assert abs(r2["a_gf_eb"] - (6.0 * 1.5 + 3.0) / 7.0) < 1e-9
    # Fixture 1: no history -> neutral prior imputation, zero NaN across h_ and all model cols.
    r1 = feats[feats.fixture_id == "f1"].iloc[0]
    assert r1.filter(like="h_").notna().all()
    fcols = feature_columns(feats)
    assert feats[fcols].notna().all().all()
    assert meta["feature_logic_version"] == features.feature_logic_version()
    assert len(meta["feature_logic_version"]) == 12


def test_zero_odds_and_injury_in_feature_columns(tmp_path, monkeypatch):
    """Benchmark odds and live context/injury columns must never enter feature_columns()."""
    from etl import config as cfg
    rows = [
        {"fixture_id": "f1", "date": "2025-08-16", "season": "2025",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": 2, "away_goals": 1, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
    ]
    for c in ["hs", "as_", "hst", "ast", "hf", "af", "hy", "ay", "hr", "ar"]:
        rows[0][c] = None
    pd.DataFrame(rows).to_csv(tmp_path / "fixtures_pl.csv", index=False)
    (tmp_path / "csv_pl_2025.csv").write_text(
        "Date,HomeTeam,AwayTeam,BFECH,BFECD,BFECA\n16/08/2025,Arsenal,Chelsea,1.9,3.6,4.2\n"
    )
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path)

    feats, _ = features.build_features("pl", mode="train")
    assert feats.iloc[0]["bench_odds_available"] == 1
    assert "bench_odds_p_home" in feats.columns
    assert "ctx_inj_att_home" in feats.columns

    fcols = feature_columns(feats)
    assert not any(c.startswith("odds_") for c in fcols)
    assert not any(c.startswith("bench_odds_") for c in fcols)
    assert not any(c.startswith("ctx_") for c in fcols)
    assert not any("injury_drag" in c or "effective_elo" in c or "key_absences" in c for c in fcols)
    # Even if a legacy DataFrame is passed to feature_columns(), legacy skewed cols are excluded.
    legacy = feats.copy()
    legacy["odds_p_home"] = 0.5
    legacy["odds_available"] = 1
    legacy["h_injury_drag_att"] = 0.1
    legacy["effective_elo_diff"] = 10.0
    assert feature_columns(legacy) == fcols


def test_elo_is_point_in_time(tmp_path, monkeypatch):
    """A fixture's Elo must equal the chronological rating after only the
    earlier fixtures, never including its own result."""
    from etl import config as cfg
    rows = [
        {"fixture_id": "f1", "date": "2023-08-01", "season": "2023",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": 3, "away_goals": 0, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
        {"fixture_id": "f2", "date": "2023-08-08", "season": "2023",
         "league": "pl", "home": "Chelsea", "away": "Arsenal",
         "home_goals": 1, "away_goals": 0, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
        {"fixture_id": "f3", "date": "2023-08-15", "season": "2023",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": 2, "away_goals": 0, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
    ]
    for c in ["hs", "as_", "hst", "ast", "hf", "af", "hy", "ay", "hr", "ar"]:
        for r in rows:
            r[c] = None
    pd.DataFrame(rows).to_csv(tmp_path / "fixtures_pl.csv", index=False)
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path)

    feats, _ = features.build_features("pl")
    ar1, ch1 = elo_update(ELO_START, ELO_START, 3, 0)
    ch2, ar2 = elo_update(ch1, ar1, 1, 0)
    r3 = feats[feats.fixture_id == "f3"].iloc[0]
    assert r3["h_elo"] == ar2
    assert r3["a_elo"] == ch2
    assert r3["elo_diff"] == ar2 - ch2
    ar3, ch3 = elo_update(ar2, ch2, 2, 0)
    assert r3["h_elo"] != ar3
    assert r3["a_elo"] != ch3
    r2 = feats[feats.fixture_id == "f2"].iloc[0]
    assert r2["h_elo"] == ch1 and r2["a_elo"] == ar1


def test_elo_inter_season_reversion_and_promoted_start(tmp_path, monkeypatch):
    """Returning teams revert 0.75*elo + 0.25*1500 at season boundaries; promoted clubs start at 1400."""
    from etl import config as cfg
    rows = [
        {"fixture_id": "s1_f1", "date": "2023-08-10", "season": "2023",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": 3, "away_goals": 0, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
        {"fixture_id": "s2_f1", "date": "2024-08-10", "season": "2024",
         "league": "pl", "home": "Arsenal", "away": "Ipswich Town",
         "home_goals": 2, "away_goals": 0, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
    ]
    for c in ["hs", "as_", "hst", "ast", "hf", "af", "hy", "ay", "hr", "ar"]:
        for r in rows:
            r[c] = None
    pd.DataFrame(rows).to_csv(tmp_path / "fixtures_pl.csv", index=False)
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path)

    feats, _ = features.build_features("pl")
    ar1, _ = elo_update(ELO_START, ELO_START, 3, 0)
    expected_ars_s2 = ELO_SEASON_PERSIST * ar1 + (1.0 - ELO_SEASON_PERSIST) * ELO_START
    r_s2 = feats[feats.fixture_id == "s2_f1"].iloc[0]
    assert abs(r_s2["h_elo"] - expected_ars_s2) < 1e-9
    assert r_s2["a_elo"] == ELO_PROMOTED_START  # 1400.0 promoted start


def test_injury_drag_horizon_gating_and_no_leakage(tmp_path, monkeypatch):
    """Train emits zero ctx_inj_*; predict gates by <=7d (1.0), 8-21d (taper), >21d (0.0), and expected_return."""
    from etl import config as cfg

    rows = [
        {"fixture_id": "f_fin", "date": "2026-10-01", "season": "2026",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": 2, "away_goals": 1, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
        # 5d horizon (weight 1.0); both players out
        {"fixture_id": "f_near", "date": "2026-10-06", "season": "2026",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": None, "away_goals": None, "status": "scheduled",
         "provenance": "fpl_fixtures", "api_fixture_id": None},
        # 14d horizon (weight (22-14)/15 = 8/15); Player B returns on 2026-10-10 (< 2026-10-15)
        {"fixture_id": "f_mid", "date": "2026-10-15", "season": "2026",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": None, "away_goals": None, "status": "scheduled",
         "provenance": "fpl_fixtures", "api_fixture_id": None},
        # 30d horizon (>21d -> 0.0)
        {"fixture_id": "f_far", "date": "2026-10-31", "season": "2026",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": None, "away_goals": None, "status": "scheduled",
         "provenance": "fpl_fixtures", "api_fixture_id": None},
    ]
    for c in ["hs", "as_", "hst", "ast", "hf", "af", "hy", "ay", "hr", "ar"]:
        for r in rows:
            r[c] = None
    pd.DataFrame(rows).to_csv(tmp_path / "fixtures_pl.csv", index=False)

    news_payload = {
        "league": "pl",
        "fetched_at": "2026-10-01T12:00:00+00:00",
        "teams": {
            "Arsenal": {
                "drag_att": 0.15, "drag_def": 0.0, "key_absences": 2,
                "out": [
                    {"player": "Player A", "bucket": "out", "position": "MID",
                     "regular_starter": True, "expected_return": "2026-11-20",
                     "goals": 5, "assists": 2, "minutes": 540},
                    {"player": "Player B", "bucket": "out", "position": "FWD",
                     "regular_starter": True, "expected_return": "2026-10-10",
                     "goals": 2, "assists": 1, "minutes": 450},
                ],
                "doubtful": [],
            },
            "Chelsea": {"drag_att": 0.0, "drag_def": 0.0, "key_absences": 0, "out": [], "doubtful": []},
        },
    }
    (tmp_path / "team_news_pl.json").write_text(json.dumps(news_payload))
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path)

    feats_train, _ = features.build_features("pl", mode="train")
    r_train = feats_train.iloc[0]
    assert r_train["ctx_inj_att_home"] == 0.0
    assert r_train["ctx_inj_def_home"] == 0.0
    assert r_train["ctx_key_abs_home"] == 0

    feats_pred, _ = features.build_features("pl", mode="predict")
    r_near = feats_pred[feats_pred.fixture_id == "f_near"].iloc[0]
    r_mid = feats_pred[feats_pred.fixture_id == "f_mid"].iloc[0]
    r_far = feats_pred[feats_pred.fixture_id == "f_far"].iloc[0]

    assert abs(r_near["ctx_inj_att_home"] - 0.15) < 1e-9
    assert r_near["ctx_key_abs_home"] == 2
    # On f_mid (14d), Player B returned (< 2026-10-15) and horizon taper is 8/15 < 1.0
    assert 0.0 < r_mid["ctx_inj_att_home"] < r_near["ctx_inj_att_home"]
    assert r_mid["ctx_key_abs_home"] == 1
    # Beyond 21d -> strictly zeroed
    assert r_far["ctx_inj_att_home"] == 0.0
    assert r_far["ctx_inj_def_home"] == 0.0
    assert r_far["ctx_key_abs_home"] == 0


def test_gated_team_injury_supports_3_and_4_tuple_team_drags(monkeypatch):
    """_gated_team_injury supports both 3-tuple and 4-tuple _compute_team_drags contracts."""
    from etl import team_news

    info = {
        "drag_att": 0.20,
        "drag_def": 0.10,
        "key_absences": 2,
        "out": [
            {"player": "Player A", "bucket": "out", "expected_return": "2026-11-20"},
            {"player": "Player B", "bucket": "out", "expected_return": "2026-10-10"},
        ],
        "doubtful": [],
    }

    monkeypatch.setattr(team_news, "_compute_team_drags", lambda active, sq: (1, 0.12, 0.04))
    d_att3, d_def3, key3 = features._gated_team_injury("Arsenal", info, "2026-10-15", 0.5, None)
    assert (key3, round(d_att3, 6), round(d_def3, 6)) == (1, 0.06, 0.02)

    monkeypatch.setattr(team_news, "_compute_team_drags", lambda active, sq: (1, 2, 0.12, 0.04))
    d_att4, d_def4, key4 = features._gated_team_injury("Arsenal", info, "2026-10-15", 0.5, None)
    assert (key4, round(d_att4, 6), round(d_def4, 6)) == (1, 0.06, 0.02)

    monkeypatch.setattr(team_news, "_compute_team_drags", lambda active, sq: (1, 0.12))
    with pytest.raises(ValueError):
        features._gated_team_injury("Arsenal", info, "2026-10-15", 0.5, None)


def test_team_history_xg_fallback_key():
    """TeamHistory.add accepts either 'real_xg' or legacy 'xg' stats key for xg_proxy."""
    th = TeamHistory()
    th.add(
        "2026-09-01", "H", 2, 0,
        {"shots": 10.0, "sot": 4.0, "corners": 5.0, "xg": 2.4},
        "Chelsea", season="2026",
    )
    expected = (1.0 - EWMA_ALPHA) * features.DOMAIN_PRIORS["xg_proxy"] + EWMA_ALPHA * 2.4
    assert abs(th.features()["xg_proxy_ewma"] - expected) < 1e-9


def test_load_injury_drags_fallback(tmp_path, monkeypatch):
    """Unknown or missing league must return empty dict gracefully."""
    from etl import config as cfg
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    res = features.load_injury_drags("unknown_league")
    assert res == {}


def test_compute_rest_days_accounts_for_european_midweek():
    """European competition match 3 days prior must be preferred over 7-day domestic match."""
    from etl.features import compute_rest_days
    last_date = {"Arsenal": "2026-10-17"}
    euro = {"Arsenal": [{"date": "2026-10-21", "pts": 3, "gf": 2, "ga": 0}]}
    rest = compute_rest_days("Arsenal", "2026-10-24", last_date, euro)
    assert rest == 3


def test_compute_rest_days_bounds_and_summer_break():
    """Summer break (>30d) normalizes to fully rested 14d, same-day/negative bounds to 1d."""
    from etl.features import compute_rest_days
    assert compute_rest_days("Man City", "2026-08-15", {"Man City": "2026-05-19"}, {}) == 14
    assert compute_rest_days("Man City", "2026-10-20", {"Man City": "2026-10-20"}, {}) == 7
    assert compute_rest_days("Man City", "2026-10-20", {"Man City": "2026-10-19"}, {}) == 1


def test_predict_mode_advances_rest_days_calendar(tmp_path, monkeypatch):
    """Multiple sequential scheduled fixtures must not saturate at 30 days."""
    from etl import config as cfg
    rows = [
        {"fixture_id": "f_fin", "date": "2026-10-10", "season": "2026",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": 2, "away_goals": 1, "status": "finished",
         "provenance": "csv", "api_fixture_id": None},
        {"fixture_id": "f_sch1", "date": "2026-10-17", "season": "2026",
         "league": "pl", "home": "Arsenal", "away": "Everton",
         "home_goals": None, "away_goals": None, "status": "scheduled",
         "provenance": "fpl", "api_fixture_id": None},
        {"fixture_id": "f_sch2", "date": "2026-10-24", "season": "2026",
         "league": "pl", "home": "Liverpool", "away": "Arsenal",
         "home_goals": None, "away_goals": None, "status": "scheduled",
         "provenance": "fpl", "api_fixture_id": None},
        {"fixture_id": "f_sch3", "date": "2026-11-07", "season": "2026",
         "league": "pl", "home": "Arsenal", "away": "Tottenham",
         "home_goals": None, "away_goals": None, "status": "scheduled",
         "provenance": "fpl", "api_fixture_id": None},
    ]
    for c in ["hs", "as_", "hst", "ast", "hf", "af", "hy", "ay", "hr", "ar"]:
        for r in rows:
            r[c] = None
    pd.DataFrame(rows).to_csv(tmp_path / "fixtures_pl.csv", index=False)
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path)

    feats_pred, _ = features.build_features("pl", mode="predict")
    assert len(feats_pred) == 3
    r1 = feats_pred[feats_pred.fixture_id == "f_sch1"].iloc[0]
    r2 = feats_pred[feats_pred.fixture_id == "f_sch2"].iloc[0]
    r3 = feats_pred[feats_pred.fixture_id == "f_sch3"].iloc[0]
    assert r1["h_rest_days"] == 7
    assert r2["a_rest_days"] == 7
    assert r3["h_rest_days"] == 14


def test_load_european_skips_scheduled_fixtures(tmp_path, monkeypatch):
    from etl import config as cfg
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    rows = [
        {"fixture_id": "e1", "date": "2026-09-09", "competition": "UCL",
         "home": "Arsenal", "away": "Napoli", "home_goals": 2, "away_goals": 0, "status": "finished"},
        {"fixture_id": "e2", "date": "2026-10-20", "competition": "UCL",
         "home": "Arsenal", "away": "Roma", "home_goals": None, "away_goals": None, "status": "scheduled"},
    ]
    (tmp_path / "european_fixtures.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    euro = features.load_european()
    assert len(euro["Arsenal"]) == 1
    assert euro["Arsenal"][0]["pts"] == 3
    assert "Roma" not in euro


def test_euro_days_since_capped_and_recency_bounded(tmp_path, monkeypatch):
    """Long European absences cap euro_days_since at 90 and decay euro_recency = exp(-gap/7) cleanly."""
    from etl import config as cfg
    rows = [
        {"fixture_id": "f1", "date": "2026-11-28", "season": "2026",
         "league": "bundesliga", "home": "Mainz", "away": "Bayern Munich",
         "home_goals": 1, "away_goals": 2, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
    ]
    for c in ["hs", "as_", "hst", "ast", "hf", "af", "hy", "ay", "hr", "ar"]:
        rows[0][c] = None
    pd.DataFrame(rows).to_csv(tmp_path / "fixtures_bundesliga.csv", index=False)
    # Mainz last played in Europe 3642 days ago (2016-12-08); Bayern played 3 days ago (2026-11-25)
    euro_rows = [
        {"fixture_id": "e1", "date": "2016-12-08", "competition": "UEL",
         "home": "Mainz", "away": "Qabala", "home_goals": 2, "away_goals": 0, "status": "finished"},
        {"fixture_id": "e2", "date": "2026-11-25", "competition": "UCL",
         "home": "Bayern Munich", "away": "Paris SG", "home_goals": 1, "away_goals": 0, "status": "finished"},
    ]
    (tmp_path / "european_fixtures.jsonl").write_text("\n".join(json.dumps(r) for r in euro_rows) + "\n")
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path)

    feats, _ = features.build_features("bundesliga", mode="train")
    r = feats.iloc[0]
    assert r["h_euro_days_since"] == EURO_DAYS_CAP  # 90, NOT 3642
    assert r["h_euro_recency"] == 0.0
    assert r["h_euro_midweek"] == 0
    assert r["a_euro_days_since"] == 3
    assert r["a_euro_midweek"] == 1
    assert abs(r["a_euro_recency"] - math.exp(-3.0 / 7.0)) < 1e-9


def test_predict_mode_imputes_missing_stats_with_league_mean(tmp_path, monkeypatch):
    """Cold-start promoted team in predict mode initializes EB/EWMA from causal league mean, matching train."""
    from etl import config as cfg
    rows = [
        {"fixture_id": "f1", "date": "2026-09-01", "season": "2026",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": 2, "away_goals": 1, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None,
         "hs": 14.0, "as_": 10.0, "hst": 6.0, "ast": 4.0,
         "hf": 9.0, "af": 11.0, "hy": 1.0, "ay": 2.0, "hr": 0.0, "ar": 0.0},
        {"fixture_id": "f2", "date": "2026-09-10", "season": "2026",
         "league": "pl", "home": "Coventry City", "away": "Arsenal",
         "home_goals": None, "away_goals": None, "status": "scheduled",
         "provenance": "fpl_api", "api_fixture_id": None,
         "hs": None, "as_": None, "hst": None, "ast": None,
         "hf": None, "af": None, "hy": None, "ay": None, "hr": None, "ar": None},
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "fixtures_pl.csv", index=False)
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path)

    pred_df, _ = features.build_features("pl", mode="predict")
    assert len(pred_df) == 1
    assert pred_df.iloc[0]["h_shots_eb"] == 12.0   # causal league mean of (14, 10)
    assert pred_df.iloc[0]["h_shots_ewma"] == 12.0
    assert pred_df.iloc[0]["h_fouls_eb"] == 10.0   # causal league mean of (9, 11)

    # MD1 in train mode also uses domain/causal priors (never 0.0 distortion for shots/goals)
    train_df, _ = features.build_features("pl", mode="train")
    assert train_df.iloc[0]["h_shots_eb"] == features.DOMAIN_PRIORS["shots"]
    assert train_df.iloc[0]["h_gf_eb"] == features.DOMAIN_PRIORS["gf"]
    assert train_df.iloc[0]["h_gf_pg_l5"] == features.DOMAIN_PRIORS["gf"]


def test_load_devigged_odds_shin_and_priority(tmp_path, monkeypatch):
    """Shin de-vigging removes favorite-longshot bias and prioritizes BFECH > PSCH > AvgCH > B365CH > B365H."""
    from etl import config as cfg
    # Verify Shin shifts probability onto the favorite compared to proportional normalization
    p_shin = shin_devig((1.2, 7.0, 13.0))
    inv = [1.0 / 1.2, 1.0 / 7.0, 1.0 / 13.0]
    p_prop = [x / sum(inv) for x in inv]
    assert abs(sum(p_shin) - 1.0) < 1e-9
    assert p_shin[0] > p_prop[0]
    assert p_shin[2] < p_prop[2]
    # Zero/negative vig rounding safely normalizes without error
    p_tight = shin_devig((2.02, 4.0, 4.0))
    assert abs(sum(p_tight) - 1.0) < 1e-9

    csv_content = (
        "Date,HomeTeam,AwayTeam,BFECH,BFECD,BFECA,PSCH,PSCD,PSCA,B365CH,B365CD,B365CA,B365H,B365D,B365A\n"
        "16/08/2024,Ipswich,Chelsea,3.6,3.5,2.05,3.5,3.5,2.1,3.4,3.4,2.1,3.3,3.4,2.15\n"
        "17/08/2024,Arsenal,Everton,,,,1.30,5.50,10.0,1.25,6.0,12.0,1.28,5.8,11.0\n"
    )
    (tmp_path / "csv_pl_2024.csv").write_text(csv_content)
    csv_old = (
        "Date,HomeTeam,AwayTeam,B365H,B365D,B365A\n"
        "10/08/2015,Arsenal,Chelsea,2.1,3.4,3.5\n"
    )
    (tmp_path / "csv_pl_2015.csv").write_text(csv_old)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path)

    odds = features.load_devigged_odds("pl")
    assert ("Ipswich Town", "Chelsea", "2024-08-16") in odds
    assert ("Arsenal", "Everton", "2024-08-17") in odds
    assert ("Arsenal", "Chelsea", "2015-08-10") in odds
    # Row 1 chose BFECH (3.6, 3.5, 2.05) over PSCH/B365CH
    assert odds[("Ipswich Town", "Chelsea", "2024-08-16")] == shin_devig((3.6, 3.5, 2.05))
    # Row 2 lacked BFECH and chose PSCH (1.30, 5.50, 10.0) over B365CH
    assert odds[("Arsenal", "Everton", "2024-08-17")] == shin_devig((1.30, 5.50, 10.0))


def test_pi_ratings_chronological_no_leakage(tmp_path, monkeypatch):
    """Pi-ratings start at 0.0 and only update strictly after each finished match."""
    from etl import config as cfg
    pi = PiRatings()
    assert pi.get("Arsenal", "Chelsea") == (0.0, 0.0, 0.0)
    pi.update("Arsenal", "Chelsea", 3, 0)
    ph, pa, pdiff = pi.get("Arsenal", "Chelsea")
    assert ph > 0.0 and pa < 0.0 and pdiff > 0.0

    rows = [
        {"fixture_id": "f1", "date": "2024-08-10", "season": "2024",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": 3, "away_goals": 0, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
        {"fixture_id": "f2", "date": "2024-08-17", "season": "2024",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": 0, "away_goals": 4, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
    ]
    for c in ["hs", "as_", "hst", "ast", "hf", "af", "hy", "ay", "hr", "ar"]:
        for r in rows:
            r[c] = None
    pd.DataFrame(rows).to_csv(tmp_path / "fixtures_pl.csv", index=False)
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path)

    feats, _ = features.build_features("pl", mode="train")
    r1 = feats[feats.fixture_id == "f1"].iloc[0]
    r2 = feats[feats.fixture_id == "f2"].iloc[0]
    assert (r1["pi_home"], r1["pi_away"], r1["pi_diff"]) == (0.0, 0.0, 0.0)
    # f2 sees only f1 (3-0 Arsenal), not f2's own 0-4 loss.
    assert abs(r2["pi_home"] - ph) < 1e-9
    assert abs(r2["pi_away"] - pa) < 1e-9
    assert abs(r2["pi_diff"] - pdiff) < 1e-9


def test_ewma_cross_season_and_eb_season_reset_no_leakage(tmp_path, monkeypatch):
    """Season-to-date EB resets at season boundaries toward prior season, while EWMA carries across seasons."""
    from etl import config as cfg
    rows = [
        {"fixture_id": "s1_1", "date": "2023-08-10", "season": "2023",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": 4, "away_goals": 0, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
        {"fixture_id": "s2_1", "date": "2024-08-10", "season": "2024",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": 0, "away_goals": 2, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
        {"fixture_id": "s2_2", "date": "2024-08-17", "season": "2024",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": 1, "away_goals": 1, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
    ]
    for c in ["hs", "as_", "hst", "ast", "hf", "af", "hy", "ay", "hr", "ar"]:
        for r in rows:
            r[c] = None
    pd.DataFrame(rows).to_csv(tmp_path / "fixtures_pl.csv", index=False)
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path)

    feats, _ = features.build_features("pl", mode="train")
    r_s2_1 = feats[feats.fixture_id == "s2_1"].iloc[0]
    r_s2_2 = feats[feats.fixture_id == "s2_2"].iloc[0]

    # At start of Season 2 (s2_1): Arsenal had 4 goals in 1 match of Season 1, causal lg mean = 2.0.
    # Prior = (1*4 + 6*2.0)/7 = 16/7 = 2.2857; since n_season=0, gf_eb == prior, NOT 4.0!
    assert abs(r_s2_1["h_gf_eb"] - 16.0 / 7.0) < 1e-9
    # Cross-season EWMA carried Arsenal's s1_1 result into s2_1 without resetting
    ewma_after_s1 = (1.0 - EWMA_ALPHA) * features.DOMAIN_PRIORS["gf"] + EWMA_ALPHA * 4.0
    assert abs(r_s2_1["h_gf_ewma"] - ewma_after_s1) < 1e-9
    # After s2_1 (0 goals), s2_2 updates EWMA downward cleanly and does NOT leak s2_2's 1 goal.
    assert r_s2_2["h_gf_ewma"] < r_s2_1["h_gf_ewma"]


def test_online_opp_adjusted_gap_corners_and_raw_xg_fallback(tmp_path, monkeypatch):
    """hc/ac/hxg/axg fallback from raw CSVs populates corners, xG proxy, and GAP ratings causally."""
    from etl import config as cfg
    # Fixtures CSV WITHOUT hc/ac/hxg/axg columns -> must fall back to raw csv_pl_2026.csv
    rows = [
        {"fixture_id": "f1", "date": "2026-08-21", "season": "2026",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": 3, "away_goals": 0, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None,
         "hs": 18.0, "as_": 6.0, "hst": 8.0, "ast": 2.0,
         "hf": 8.0, "af": 12.0, "hy": 1.0, "ay": 2.0, "hr": 0.0, "ar": 0.0},
        {"fixture_id": "f2", "date": "2026-08-28", "season": "2026",
         "league": "pl", "home": "Arsenal", "away": "Everton",
         "home_goals": 1, "away_goals": 0, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None,
         "hs": 10.0, "as_": 10.0, "hst": 3.0, "ast": 3.0,
         "hf": 10.0, "af": 10.0, "hy": 1.0, "ay": 1.0, "hr": 0.0, "ar": 0.0},
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "fixtures_pl.csv", index=False)
    (tmp_path / "csv_pl_2026.csv").write_text(
        "Date,HomeTeam,AwayTeam,HC,AC,HxG,AxG\n"
        "21/08/2026,Arsenal,Chelsea,10,2,2.8,0.4\n"
        "28/08/2026,Arsenal,Everton,5,5,1.1,0.9\n"
    )
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path)

    # Verify proxy calculation: uses real_xg when populated, else shots+sot+corners
    assert compute_xg_proxy(10, 4, 5, real_xg=2.3) == 2.3
    assert abs(compute_xg_proxy(10, 4, 5, real_xg=None) - (0.5 + 0.6 + 0.1)) < 1e-9

    feats, _ = features.build_features("pl", mode="train")
    r1, r2 = feats.iloc[0], feats.iloc[1]
    assert r1["h_gap_att_corners"] == 0.0
    assert r1["h_opp_att_goals"] == 0.0
    # After Arsenal had 10 corners & 3 goals & 8 SoT vs Chelsea on f1:
    assert r2["h_gap_att_corners"] > 0.0
    assert r2["h_opp_att_goals"] > 0.0
    assert r2["h_opp_att_sot"] > 0.0
    assert r2["h_opp_def_goals"] > 0.0  # conceded 0 goals -> strong defense
    # Real HxG=2.8 stays in ctx_real_xg_home while xg_proxy uses CausalXGCalibrator
    assert abs(float(r1["ctx_real_xg_home"]) - 2.8) < 1e-9
    cal_f1 = CausalXGCalibrator().predict(18, 8, 10, is_home=True)
    expected_xg_ewma = (1.0 - EWMA_ALPHA) * features.DOMAIN_PRIORS["xg_proxy"] + EWMA_ALPHA * cal_f1
    assert abs(r2["h_xg_proxy_ewma"] - expected_xg_ewma) < 1e-9
    assert "h_opp_att_xg" in feats.columns and "h_fin_resid_ewma" in feats.columns
    assert r2["h_opp_att_xg"] > 0.0


def test_squad_avail_indicator_and_pre2023_neutral_fill(tmp_path, monkeypatch):
    """Pre-lineup rows get squad_avail=0 and realistic neutral fill (6.5, not 4.0); lineup rows get squad_avail=1."""
    from etl import config as cfg, storage
    rows = [
        {"fixture_id": "f1", "date": "2022-09-01", "season": "2022",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": 2, "away_goals": 0, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
        {"fixture_id": "f2", "date": "2023-09-10", "season": "2023",
         "league": "pl", "home": "Arsenal", "away": "Chelsea",
         "home_goals": 1, "away_goals": 1, "status": "finished",
         "provenance": "csv_download", "api_fixture_id": None},
    ]
    for c in ["hs", "as_", "hst", "ast", "hf", "af", "hy", "ay", "hr", "ar"]:
        for r in rows:
            r[c] = None
    pd.DataFrame(rows).to_csv(tmp_path / "fixtures_pl.csv", index=False)
    lineup_rows = pd.DataFrame([
        {"team": "Arsenal", "date": "2023-09-01", "espn_id": "1",
         "player_name": "Saka", "pos": "FWD", "goals": 2, "assists": 1, "saves": 0, "shots_faced": 0, "ga_gk": 0},
    ])
    storage.write_parquet(lineup_rows, tmp_path / "lineups_pl.parquet")
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path)

    feats, _ = features.build_features("pl", mode="train")
    r1, r2 = feats.iloc[0], feats.iloc[1]
    assert r1["h_squad_avail"] == 0
    assert r1["h_squad_top3_ga_l5"] == SQUAD_TOP3_GA_DEFAULT  # 6.5 neutral fill, not 4.0
    assert r2["h_squad_avail"] == 1
    assert r2["h_squad_top3_ga_l5"] == 3.0
    assert r2["a_squad_avail"] == 0
    assert r2["a_squad_top3_ga_l5"] == SQUAD_TOP3_GA_DEFAULT


def test_h2h_metrics_before_and_squad_features_no_leakage():
    idx = {
        "Arsenal vs Chelsea": [
            {"date": "2020-01-01", "w": 1, "d": 0, "at_home": True},
            {"date": "2021-01-01", "w": 0, "d": 0, "at_home": False},
            {"date": "2026-01-01", "w": 0, "d": 1, "at_home": True},
        ]
    }
    m = features.h2h_metrics_before(idx, "Arsenal", "Chelsea", "2025-01-01")
    assert m["h2h_meetings"] == 2.0
    assert m["h2h_edge"] == 0.5
    assert m["h2h_venue_edge"] == 1.0  # won only prior home meeting

    hist = [
        {"date": "2026-09-01", "espn_id": "1", "player_ga": {"P1": 2, "P2": 1}, "saves": 3, "shots_faced": 4},
        {"date": "2026-09-10", "espn_id": "2", "player_ga": {"P1": 5}, "saves": 1, "shots_faced": 5},
    ]
    sq = features._squad_features_before(hist, "2026-09-10")
    assert sq["squad_top3_ga_l5"] == 3.0  # must exclude Sep 10 match!
    assert abs(sq["gk_save_pct_l5"] - 0.75) < 1e-9


def test_load_squad_match_history_gk_ga_not_multiplied(tmp_path, monkeypatch):
    from etl import config as cfg, storage
    rows = pd.DataFrame([
        {"team": "Bayern Munich", "date": "2026-11-20", "espn_id": "1",
         "player_name": "GK", "pos": "GK", "goals": 0, "assists": 0, "saves": 3, "shots_faced": 0, "ga_gk": 1},
        {"team": "Bayern Munich", "date": "2026-11-20", "espn_id": "1",
         "player_name": "DEF1", "pos": "DEF", "goals": 0, "assists": 0, "saves": 0, "shots_faced": 0, "ga_gk": 1},
        {"team": "Bayern Munich", "date": "2026-11-20", "espn_id": "1",
         "player_name": "FWD1", "pos": "FWD", "goals": 1, "assists": 0, "saves": 0, "shots_faced": 0, "ga_gk": 1},
    ])
    storage.write_parquet(rows, tmp_path / "lineups_bundesliga.parquet")
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    out = features.load_squad_match_history("bundesliga")["Bayern Munich"]
    assert len(out) == 1
    assert out[0]["saves"] == 3 and out[0]["shots_faced"] == 4


def test_causal_xg_calibrator_and_red_card_half_weight():
    cal = CausalXGCalibrator()
    p0 = cal.predict(10, 4, 5, is_home=True)
    cal.update(10, 4, 5, is_home=True, goals=4)
    p1 = cal.predict(10, 4, 5, is_home=True)
    assert p1 > p0

    pi_full, pi_half = PiRatings(), PiRatings()
    pi_full.update("A", "B", 3, 0, weight=1.0)
    pi_half.update("A", "B", 3, 0, weight=RED_CARD_WEIGHT)
    assert abs(pi_half.get("A", "B")[0] - 0.5 * pi_full.get("A", "B")[0]) < 1e-9

    opp_full, opp_half = OnlineOpponentAdjustedRatings(), OnlineOpponentAdjustedRatings()
    opp_full.update("A", "B", {"goals": 3.0}, {"goals": 0.0}, weight=1.0)
    opp_half.update("A", "B", {"goals": 3.0}, {"goals": 0.0}, weight=RED_CARD_WEIGHT)
    assert abs(opp_half.att["goals"]["A"] - 0.5 * opp_full.att["goals"]["A"]) < 1e-9


def test_cup_rest_next_euro_stakes_and_draw_geometry(tmp_path, monkeypatch):
    from etl import config as cfg

    rows = []
    # 6 clubs so standings & late-season stakes proxy activate once GP >= 20
    extra_clubs = ["Chelsea", "Everton", "Leeds", "Fulham", "Wolves"]
    for i in range(22):
        dt = pd.Timestamp("2025-08-10") + pd.Timedelta(days=7 * i)
        rows.append({
            "fixture_id": f"f{i}", "date": dt.strftime("%Y-%m-%d"), "season": "2025",
            "league": "pl", "home": "Arsenal", "away": extra_clubs[i % len(extra_clubs)],
            "home_goals": 2, "away_goals": 0, "status": "finished",
            "provenance": "csv_download", "api_fixture_id": None,
            "hs": 12.0, "as_": 8.0, "hst": 5.0, "ast": 2.0,
            "hf": 10.0, "af": 10.0, "hy": 1.0, "ay": 1.0, "hr": 1.0 if i == 0 else 0.0, "ar": 0.0,
        })
    last_dt = (pd.Timestamp("2025-08-10") + pd.Timedelta(days=7 * 21))
    midweek_cup = (last_dt + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    next_dom = (last_dt + pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    upcoming_ucl = (last_dt + pd.Timedelta(days=9)).strftime("%Y-%m-%d")
    rows.append({
        "fixture_id": "f_last", "date": next_dom, "season": "2025",
        "league": "pl", "home": "Arsenal", "away": "Chelsea",
        "home_goals": 1, "away_goals": 1, "status": "finished",
        "provenance": "csv_download", "api_fixture_id": None,
        "hs": 10.0, "as_": 10.0, "hst": 3.0, "ast": 3.0,
        "hf": 10.0, "af": 10.0, "hy": 1.0, "ay": 1.0, "hr": 0.0, "ar": 0.0,
    })
    pd.DataFrame(rows).to_csv(tmp_path / "fixtures_pl.csv", index=False)
    (tmp_path / "cup_fixtures.jsonl").write_text(
        json.dumps({
            "fixture_id": "cup1", "date": midweek_cup, "competition": "FA_CUP",
            "home": "Arsenal", "away": "Leeds", "home_goals": 1, "away_goals": 0, "status": "finished",
        }) + "\n"
    )
    (tmp_path / "european_fixtures.jsonl").write_text(
        json.dumps({
            "fixture_id": "ucl1", "date": upcoming_ucl, "competition": "UCL",
            "home": "Arsenal", "away": "Real Madrid", "home_goals": None, "away_goals": None, "status": "scheduled",
        }) + "\n"
    )
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path)

    feats, _ = features.build_features("pl", mode="train")
    assert "has_red" in feats.columns and "has_red" not in feature_columns(feats)
    r_last = feats.iloc[-1]
    assert r_last["h_rest_days"] == 3.0  # FA Cup midweek counted in rest_days
    assert r_last["ctx_games14_home"] == 3.0  # 2 domestic + 1 cup in prior 14d
    assert r_last["h_next_euro_days"] == 3  # upcoming UCL in 3 days
    assert r_last["h_next_euro_soon"] == 1
    assert r_last["a_next_euro_days"] == NEXT_EURO_DAYS_CAP
    assert r_last["h_stakes"] > 0.0 and r_last["a_stakes"] == 0.0
    assert _season_stakes("Arsenal", {"Arsenal": 60, "B": 59, "C": 55, "D": 50, "E": 30, "F": 25},
                          {"Arsenal": 30}, 20) > 0.0
