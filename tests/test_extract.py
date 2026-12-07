"""Tests for etl.extract (corners/xG STAT_COLS, CSV backfill, round-robin) and etl.team_news."""
from __future__ import annotations

import pandas as pd
import pytest

from etl.config import settings
from etl.extract import (
    CSV_STAT_MAP,
    OUTPUT_COLS,
    STAT_COLS,
    _merge_csv_stats,
    _reconstruct_missing_rounds,
    fetch_api_fixtures,
    fetch_csv,
)
from etl.team_names import CANONICAL
from etl.team_news import (
    INJURY_DAMPING,
    MAX_TEAM_DRAG,
    _compute_team_drags,
    build_team_news_pl,
    merge_multi_source_news,
)


def test_stat_cols_and_csv_map_include_corners_and_xg():
    for col in ("hc", "ac", "hxg", "axg"):
        assert col in STAT_COLS
        assert col in OUTPUT_COLS
    assert CSV_STAT_MAP["HC"] == "hc"
    assert CSV_STAT_MAP["AC"] == "ac"
    assert CSV_STAT_MAP["HxG"] == "hxg"
    assert CSV_STAT_MAP["AxG"] == "axg"


def test_fetch_csv_carries_corners_and_xg_and_handles_older_seasons(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "raw_dir", tmp_path)

    # Older season (2025 completed): has HC/AC, lacks HxG/AxG -> nullable float64 NaN
    (tmp_path / "csv_pl_2025.csv").write_text(
        "Date,HomeTeam,AwayTeam,FTHG,FTAG,HS,AS,HST,AST,HC,AC,HF,AF,HY,AY,HR,AR\n"
        "16/08/2025,Arsenal,Chelsea,2,1,15,8,6,3,7,4,10,12,1,2,0,0\n"
    )
    df_old = fetch_csv("pl", "2025")
    assert len(df_old) == 1
    assert df_old.iloc[0]["hc"] == pytest.approx(7.0)
    assert df_old.iloc[0]["ac"] == pytest.approx(4.0)
    assert pd.isna(df_old.iloc[0]["hxg"])
    assert pd.isna(df_old.iloc[0]["axg"])
    assert df_old["hxg"].dtype == "float64"
    assert df_old["hc"].dtype == "float64"

    # Live 2026 season CSV with HxG/AxG and HC/AC (including blank optional cell)
    csv_2026 = (
        b"Date,HomeTeam,AwayTeam,FTHG,FTAG,HxG,AxG,HS,AS,HST,AST,HC,AC,HF,AF,HY,AY,HR,AR\n"
        b"15/08/2026,Alaves,Getafe,3,0,1.93,0.24,18,6,8,2,5,3,16,13,4,3,0,1\n"
        b"16/08/2026,Barcelona,Valencia,2,2,,1.10,12,9,5,4,8,,10,11,1,2,0,0\n"
    )

    class _Resp:
        def __init__(self, payload: bytes):
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=15: _Resp(csv_2026))
    df_new = fetch_csv("laliga", "2026")
    assert len(df_new) == 2
    assert df_new.iloc[0]["hc"] == pytest.approx(5.0)
    assert df_new.iloc[0]["ac"] == pytest.approx(3.0)
    assert df_new.iloc[0]["hxg"] == pytest.approx(1.93)
    assert df_new.iloc[0]["axg"] == pytest.approx(0.24)
    assert pd.isna(df_new.iloc[1]["hxg"])
    assert pd.isna(df_new.iloc[1]["ac"])
    assert df_new.iloc[1]["axg"] == pytest.approx(1.10)


def test_fetch_api_fixtures_emits_nullable_stat_cols(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "raw_dir", tmp_path)
    monkeypatch.setattr("etl.extract.api_get", lambda endpoint, params: {
        "errors": {},
        "response": [{
            "league": {"round": "Regular Season - 1"},
            "fixture": {"id": 99, "date": "2023-08-12T14:00:00+00:00", "status": {"short": "FT"}},
            "teams": {"home": {"name": "Arsenal"}, "away": {"name": "Chelsea"}},
            "goals": {"home": 2, "away": 0},
        }],
    })
    df = fetch_api_fixtures("pl", "2023")
    assert len(df) == 1
    for col in ("hc", "ac", "hxg", "axg"):
        assert col in df.columns
        assert df[col].dtype == "float64"
        assert pd.isna(df.iloc[0][col])


def test_merge_csv_stats_backfills_null_live_cols():
    live = pd.DataFrame([{
        "fixture_id": "pl-2026-2026-08-15-arsenal-v-chelsea",
        "date": "2026-08-15", "season": "2026", "league": "pl",
        "home": "Arsenal", "away": "Chelsea",
        "home_goals": 2, "away_goals": 1, "status": "finished",
        "provenance": "fpl_api", "api_fixture_id": 1,
        **{c: None for c in STAT_COLS},
    }], columns=OUTPUT_COLS)
    csv_df = pd.DataFrame([{
        "fixture_id": "pl-2026-2026-08-16-arsenal-v-chelsea",
        "date": "2026-08-16", "season": "2026", "league": "pl",
        "home": "Arsenal", "away": "Chelsea",
        "home_goals": 2, "away_goals": 1, "status": "finished",
        "provenance": "csv_download", "api_fixture_id": None,
        "hs": 15.0, "as_": 8.0, "hst": 6.0, "ast": 3.0,
        "hc": 9.0, "ac": 2.0, "hxg": 2.15, "axg": 0.65,
        "hf": 10.0, "af": 12.0, "hy": 1.0, "ay": 2.0, "hr": 0.0, "ar": 0.0,
    }], columns=OUTPUT_COLS)
    merged = _merge_csv_stats(live, csv_df)
    assert merged.iloc[0]["hs"] == pytest.approx(15.0)
    assert merged.iloc[0]["hst"] == pytest.approx(6.0)
    assert merged.iloc[0]["hc"] == pytest.approx(9.0)
    assert merged.iloc[0]["ac"] == pytest.approx(2.0)
    assert merged.iloc[0]["hxg"] == pytest.approx(2.15)
    assert merged.iloc[0]["axg"] == pytest.approx(0.65)


def test_reconstruct_missing_rounds_completes_double_round_robin():
    teams = sorted(CANONICAL["bundesliga"])[:18]
    # Seed 1 full matchday (9 matches)
    rows = []
    for i in range(0, 18, 2):
        rows.append({
            "fixture_id": f"b-{i}", "date": "2026-08-22", "season": "2026",
            "league": "bundesliga", "home": teams[i], "away": teams[i + 1],
            "home_goals": 1, "away_goals": 0, "status": "finished",
            "provenance": "espn", "api_fixture_id": None,
            **{c: None for c in STAT_COLS},
        })
    df = pd.DataFrame(rows, columns=OUTPUT_COLS)
    recon = _reconstruct_missing_rounds(df, "bundesliga", "2026")
    full = pd.concat([df, recon], ignore_index=True)
    assert len(full) == 306
    assert full.duplicated(subset=["home", "away"]).sum() == 0
    # Each reconstructed date has at most 1 fixture per team
    for _, grp in recon.groupby("date"):
        played_on_day = list(grp["home"]) + list(grp["away"])
        assert len(played_on_day) == len(set(played_on_day))


def test_uefa_filters_to_ucl_uel_and_top5_clubs(monkeypatch):
    from etl import uefa
    assert set(uefa.ESPN_SLUGS) == {"UCL", "UEL"}

    fake_events = {
        "uefa.champions": [
            {"id": "1", "date": "2026-10-01T19:00Z", "competitions": [{
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": "Arsenal"}, "score": "2"},
                    {"homeAway": "away", "team": {"displayName": "FC Porto"}, "score": "0"},
                ],
                "status": {"type": {"name": "STATUS_FULL_TIME"}},
            }]},
            {"id": "2", "date": "2026-10-01T19:00Z", "competitions": [{
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": "AEK Athens"}, "score": "1"},
                    {"homeAway": "away", "team": {"displayName": "LASK Linz"}, "score": "0"},
                ],
                "status": {"type": {"name": "STATUS_FULL_TIME"}},
            }]},
        ],
        "uefa.europa": [],
    }
    monkeypatch.setattr(uefa, "_get_json", lambda url, timeout=30: {
        "events": fake_events["uefa.champions" if "champions" in url else "uefa.europa"]
    })
    rows = uefa.fetch_espn_uefa("2026-10-01", "2026-10-02", top5_only=True)
    assert len(rows) == 1
    assert rows[0]["home"] == "Arsenal" and rows[0]["competition"] == "UCL"


def test_pl_extract_preserves_schedule_and_uses_espn_when_fpl_fails(tmp_path, monkeypatch):
    from etl import config as cfg, extract, uefa

    assert uefa.LEAGUE_SLUGS.get("pl") == "eng.1"
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path / "raw")
    monkeypatch.setattr(extract, "fetch_fpl", lambda: (_ for _ in ()).throw(RuntimeError("429")))

    espn_df = pd.DataFrame([
        {
            "fixture_id": "pl-2026-2026-12-05-chelsea-v-liverpool", "date": "2026-12-05",
            "season": cfg.settings.live_season, "league": "pl", "home": "Chelsea", "away": "Liverpool",
            "home_goals": 3.0, "away_goals": 0.0, "status": "finished", "provenance": "espn",
            "api_fixture_id": None, **{c: None for c in extract.STAT_COLS},
        },
        {
            "fixture_id": "pl-2026-2026-12-12-arsenal-v-chelsea", "date": "2026-12-12",
            "season": cfg.settings.live_season, "league": "pl", "home": "Arsenal", "away": "Chelsea",
            "home_goals": None, "away_goals": None, "status": "scheduled", "provenance": "espn",
            "api_fixture_id": None, **{c: None for c in extract.STAT_COLS},
        },
    ])
    monkeypatch.setattr(extract, "fetch_espn_results", lambda lg, seas, include_future=False: espn_df)
    csv_df = pd.DataFrame([
        {
            "fixture_id": "pl-2026-2026-12-02-brentford-v-arsenal", "date": "2026-12-02",
            "season": cfg.settings.live_season, "league": "pl", "home": "Brentford", "away": "Arsenal",
            "home_goals": 1.0, "away_goals": 1.0, "status": "finished", "provenance": "csv_download",
            "api_fixture_id": None, **{c: (10.0 if c in ("hs", "as_") else None) for c in extract.STAT_COLS},
        },
    ])
    monkeypatch.setattr(extract, "fetch_csv", lambda lg, seas: csv_df)
    out = extract.extract_league_season("pl", cfg.settings.live_season, prefer_csv=False)
    assert (out["status"] == "scheduled").sum() == 1
    assert (out["status"] == "finished").sum() == 2


def test_pl_extract_falls_back_to_existing_schedule_if_fpl_and_espn_fail(tmp_path, monkeypatch):
    from etl import config as cfg, extract

    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path / "raw")
    monkeypatch.setattr(extract, "fetch_fpl", lambda: (_ for _ in ()).throw(RuntimeError("fpl down")))
    monkeypatch.setattr(extract, "fetch_espn_results", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("espn down")))
    existing = pd.DataFrame([
        {
            "fixture_id": "pl-2026-2026-12-05-chelsea-v-liverpool", "date": "2026-12-05",
            "season": cfg.settings.live_season, "league": "pl", "home": "Chelsea", "away": "Liverpool",
            "home_goals": 3.0, "away_goals": 0.0, "status": "finished", "provenance": "fpl_api",
            "api_fixture_id": None, **{c: None for c in extract.STAT_COLS},
        },
        {
            "fixture_id": "pl-2026-2026-12-12-arsenal-v-chelsea", "date": "2026-12-12",
            "season": cfg.settings.live_season, "league": "pl", "home": "Arsenal", "away": "Chelsea",
            "home_goals": None, "away_goals": None, "status": "scheduled", "provenance": "fpl_api",
            "api_fixture_id": None, **{c: None for c in extract.STAT_COLS},
        },
    ])
    existing.to_csv(tmp_path / "fixtures_pl.csv", index=False)
    csv_df = pd.DataFrame([
        {
            "fixture_id": "pl-2026-2026-12-02-brentford-v-arsenal", "date": "2026-12-02",
            "season": cfg.settings.live_season, "league": "pl", "home": "Brentford", "away": "Arsenal",
            "home_goals": 1.0, "away_goals": 1.0, "status": "finished", "provenance": "csv_download",
            "api_fixture_id": None, **{c: None for c in extract.STAT_COLS},
        },
    ])
    monkeypatch.setattr(extract, "fetch_csv", lambda lg, seas: csv_df)
    out = extract.extract_league_season("pl", cfg.settings.live_season, prefer_csv=False)
    assert (out["status"] == "scheduled").sum() == 1
    assert (out["status"] == "finished").sum() == 2


def test_team_news_uses_minutes_est_in_drags_and_merge():
    squad_pool = [
        {
            "name": f"Starter {i}",
            "position": "MID",
            "starts": 10,
            "appearances": 10,
            "minutes_est": 820,
            "goals": 0,
            "assists": 0,
        }
        for i in range(10)
    ] + [
        {
            "name": "Lamine Yamal",
            "position": "FWD",
            "starts": 5,
            "appearances": 10,
            "minutes_est": 530,
            "goals": 5,
            "assists": 0,
        },
        {
            "name": "Bench Defender",
            "position": "DEF",
            "starts": 6,
            "appearances": 6,
            "minutes_est": 300,
            "goals": 0,
            "assists": 0,
        },
    ]
    sg_rows = [{
        "team": "Barcelona",
        "player": "Lamine Yamal",
        "bucket": "out",
        "kind": "injured",
        "position": "FWD",
        "matches": 10,
        "goals": 5,
        "assists": 0,
        "reason": "Ankle",
        "expected_return": None,
        "source": "SportsGambler",
    }]
    merged = merge_multi_source_news("laliga", None, sg_rows, [], {"Barcelona": squad_pool})
    barca = merged["teams"]["Barcelona"]
    assert barca["key_absences"] == 1
    assert barca["doubtful_absences"] == 0
    assert barca["out"][0]["regular_starter"] is True
    assert barca["out"][0]["minutes"] == 530

    total_starter_usage = 10 * 820 + 530
    expected_m_share = 530 / total_starter_usage
    expected_drag = round(min(MAX_TEAM_DRAG, (0.6 * expected_m_share + 0.4 * 0.25) * INJURY_DAMPING), 4)
    assert barca["drag_att"] == pytest.approx(expected_drag)

    k_abs, d_abs, d_att, d_def = _compute_team_drags(
        [{"player": "Lamine Yamal", "bucket": "out", "position": "FWD", "minutes_est": 530, "goals": 5, "assists": 0}],
        squad_pool,
    )
    assert (k_abs, d_abs, d_att, d_def) == (1, 0, expected_drag, 0.0)


def test_team_news_excludes_doubtful_from_key_absences_and_keeps_fractional_drag():
    elements = [
        {
            "id": 1, "first_name": "Bukayo", "second_name": "Saka", "team": 1,
            "element_type": 4, "status": "i", "minutes": 900,
            "chance_of_playing_this_round": 0, "goals_scored": 3, "assists": 2,
            "news": "Hamstring",
        },
        {
            "id": 2, "first_name": "Declan", "second_name": "Rice", "team": 1,
            "element_type": 3, "status": "d", "minutes": 900,
            "chance_of_playing_this_round": 50, "goals_scored": 1, "assists": 0,
            "news": "Knock - 50% chance",
        },
        {
            "id": 3, "first_name": "Squad", "second_name": "Reserve", "team": 1,
            "element_type": 2, "status": "d", "minutes": 90,
            "chance_of_playing_this_round": 25, "goals_scored": 0, "assists": 0,
            "news": "Minor knock",
        },
    ] + [
        {
            "id": 10 + i, "first_name": "Fit", "second_name": f"Player{i}", "team": 1,
            "element_type": 3, "status": "a", "minutes": 900,
            "chance_of_playing_this_round": 100, "goals_scored": 0, "assists": 0,
            "news": "",
        }
        for i in range(9)
    ]
    boot = {"teams": [{"id": 1, "name": "Arsenal"}], "elements": elements}
    tn = build_team_news_pl(boot)["teams"]["Arsenal"]

    assert len(tn["out"]) == 1
    assert len(tn["doubtful"]) == 2
    assert tn["key_absences"] == 1
    assert tn["doubtful_absences"] == 1

    m_share = 900 / (11 * 900)
    out_only_drag = 1.0 * (0.6 * m_share + 0.4 * 0.25) * INJURY_DAMPING
    doubtful_drag = 0.5 * (0.6 * m_share + 0.4 * (1.0 / 6.0)) * INJURY_DAMPING
    expected_comb = round(min(MAX_TEAM_DRAG, out_only_drag + doubtful_drag), 4)
    assert tn["drag_att"] == pytest.approx(expected_comb)
    assert tn["drag_att"] > round(out_only_drag, 4)

    # Also verify _compute_team_drags excludes doubtful starters from key_absences
    k_abs, d_abs, d_att, _ = _compute_team_drags(
        [
            {"player": "Bukayo Saka", "bucket": "out", "position": "FWD", "minutes": 900,
             "chance_this_round": 0, "goals": 3, "assists": 2, "regular_starter": True},
            {"player": "Declan Rice", "bucket": "doubtful", "position": "MID", "minutes": 900,
             "chance_this_round": 50, "goals": 1, "assists": 0, "regular_starter": True},
        ],
        [{"name": "Bukayo Saka", "minutes": 900, "goals": 3, "assists": 2},
         {"name": "Declan Rice", "minutes": 900, "goals": 1, "assists": 0}]
        + [{"name": f"Fit Player{i}", "minutes": 900, "goals": 0, "assists": 0} for i in range(9)],
    )
    assert k_abs == 1
    assert d_abs == 1
    assert d_att == pytest.approx(expected_comb)


def test_team_news_gk_mult_consistent_between_pl_and_compute_team_drags():
    def _boot_with_out(team_id: int, team_name: str, element_type: int) -> list[dict]:
        return [
            {
                "id": team_id * 100, "first_name": "Star", "second_name": team_name, "team": team_id,
                "element_type": element_type, "status": "i", "minutes_est": 900,
                "chance_of_playing_this_round": 0, "goals_scored": 0, "assists": 0, "news": "Out",
            }
        ] + [
            {
                "id": team_id * 100 + i, "first_name": "Fit", "second_name": f"{team_name}{i}",
                "team": team_id, "element_type": 3, "status": "a", "minutes_est": 900,
                "chance_of_playing_this_round": 100, "goals_scored": 0, "assists": 0, "news": "",
            }
            for i in range(1, 11)
        ]

    boot = {
        "teams": [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Chelsea"}],
        "elements": _boot_with_out(1, "Arsenal", 1) + _boot_with_out(2, "Chelsea", 2),
    }
    teams = build_team_news_pl(boot)["teams"]
    gk_drag = teams["Arsenal"]["drag_def"]
    def_drag = teams["Chelsea"]["drag_def"]

    expected_m_share = 900 / (11 * 900)
    assert def_drag == pytest.approx(round(min(MAX_TEAM_DRAG, expected_m_share * INJURY_DAMPING), 4))
    assert gk_drag == pytest.approx(round(min(MAX_TEAM_DRAG, min(0.18, expected_m_share * 1.2) * INJURY_DAMPING), 4))
    assert gk_drag > def_drag

    pool = [{"name": "Star Arsenal", "minutes_est": 900, "goals": 0, "assists": 0}] + [
        {"name": f"Fit Arsenal{i}", "minutes_est": 900, "goals": 0, "assists": 0} for i in range(1, 11)
    ]
    k_abs, d_abs, _, drag_def_unified = _compute_team_drags(
        [{"player": "Star Arsenal", "bucket": "out", "position": "GK",
          "minutes_est": 900, "chance_this_round": 0}],
        pool,
    )
    assert k_abs == 1
    assert d_abs == 0
    assert drag_def_unified == pytest.approx(gk_drag)
