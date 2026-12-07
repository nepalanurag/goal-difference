import json
import pandas as pd
from etl import config as cfg
from etl.build_site import LeagueData
from etl.refresh import finished_hash


def test_prev_match_info_domestic_and_european(tmp_path, monkeypatch):
    """Verify prev_match_info calculates athletic rest days and turnaround with match provenance."""
    fixtures_rows = [
        {"fixture_id": "f1", "date": "2026-10-17", "season": "2026",
         "home": "Betis", "away": "Barcelona", "home_goals": 2, "away_goals": 5, "status": "finished"},
        {"fixture_id": "f2", "date": "2026-10-18", "season": "2026",
         "home": "Real Madrid", "away": "Sevilla", "home_goals": 4, "away_goals": 1, "status": "finished"},
        {"fixture_id": "f3", "date": "2026-10-25", "season": "2026",
         "home": "Barcelona", "away": "Real Madrid", "home_goals": None, "away_goals": None, "status": "scheduled"},
    ]
    pd.DataFrame(fixtures_rows).to_csv(tmp_path / "fixtures_laliga.csv", index=False)
    pd.DataFrame({"fixture_id": []}).to_csv(tmp_path / "features_laliga.csv", index=False)
    (tmp_path / "h2h_laliga.json").write_text("{}")

    euro_rows = [
        {"fixture_id": "ucl_1", "date": "2026-10-20", "competition": "UCL",
         "home": "Paris SG", "away": "Barcelona", "home_goals": None, "away_goals": None, "status": "scheduled"}
    ]
    (tmp_path / "european_fixtures.jsonl").write_text(
        "\n".join(json.dumps(r) for r in euro_rows) + "\n"
    )

    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    ld = LeagueData("laliga")

    # Barcelona on 2026-10-25 has UCL match on 2026-10-20 -> 5d turnaround, 4d rest
    rest, turnaround, desc = ld.prev_match_info("Barcelona", "2026-10-25")
    assert turnaround == 5
    assert rest == 4  # max(0, 5 - 1)
    assert "2026-10-20" in desc
    assert "Paris SG" in desc

    # Real Madrid on 2026-10-25 has match on 2026-10-18 vs Sevilla -> 7d turnaround, 6d rest
    rest_rm, turnaround_rm, desc_rm = ld.prev_match_info("Real Madrid", "2026-10-25")
    assert turnaround_rm == 7
    assert rest_rm == 6  # max(0, 7 - 1)
    assert "2026-10-18" in desc_rm
    assert "Sevilla" in desc_rm


def test_finished_hash_includes_scheduled_calendar(tmp_path, monkeypatch):
    """Finished hash must change if a scheduled fixture date changes, preventing false refresh no-ops."""
    for lg in cfg.settings.league_order:
        rows = [
            {"fixture_id": f"{lg}_1", "date": "2026-08-10", "season": "2026",
             "home": "TeamA", "away": "TeamB", "home_goals": 1, "away_goals": 0, "status": "finished"},
            {"fixture_id": f"{lg}_2", "date": "2026-10-25", "season": "2026",
             "home": "TeamA", "away": "TeamB", "home_goals": None, "away_goals": None, "status": "scheduled"},
        ]
        pd.DataFrame(rows).to_csv(tmp_path / f"fixtures_{lg}.csv", index=False)

    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    h1 = finished_hash()

    df = pd.read_csv(tmp_path / f"fixtures_{cfg.settings.league_order[0]}.csv")
    df.loc[df["fixture_id"] == f"{cfg.settings.league_order[0]}_2", "date"] = "2026-10-26"
    df.to_csv(tmp_path / f"fixtures_{cfg.settings.league_order[0]}.csv", index=False)

    h2 = finished_hash()
    assert h1 != h2, "finished_hash must detect scheduled calendar updates"


def test_latest_team_features_includes_latest_finished_match(tmp_path, monkeypatch):
    rows = [
        {"fixture_id": "f1", "date": "2026-10-10", "season": "2026",
         "home": "Arsenal", "away": "Chelsea", "home_goals": 3, "away_goals": 0,
         "hc": 7.0, "ac": 2.0, "hxg": 2.45, "axg": 0.40, "status": "finished"},
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "fixtures_pl.csv", index=False)
    pd.DataFrame({"fixture_id": []}).to_csv(tmp_path / "features_pl.csv", index=False)
    (tmp_path / "h2h_pl.json").write_text("{}")
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    ld = LeagueData("pl")
    assert ld.latest_team_features("Arsenal")["gf_pg"] == 3.0
    assert ld.latest_team_features("Chelsea")["ga_pg"] == 3.0


def test_latest_team_features_passes_real_xg_and_corners(tmp_path, monkeypatch):
    from etl import build_site

    seen = []
    class _SpyHistory:
        def add(self, date, venue, gf, ga, stats, opp):
            seen.append((venue, stats))
        def features(self):
            return {"gf_pg": 2.0}

    rows = [
        {"fixture_id": "f1", "date": "2026-10-10", "season": "2026",
         "home": "Arsenal", "away": "Chelsea", "home_goals": 2, "away_goals": 1,
         "hc": 8.0, "ac": 3.0, "hxg": 2.35, "axg": 0.75, "status": "finished"},
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "fixtures_pl.csv", index=False)
    pd.DataFrame({"fixture_id": []}).to_csv(tmp_path / "features_pl.csv", index=False)
    (tmp_path / "h2h_pl.json").write_text("{}")
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(build_site, "TeamHistory", _SpyHistory)

    ld = LeagueData("pl")
    ld.latest_team_features("Arsenal")
    by_venue = dict(seen)
    assert by_venue["H"]["real_xg"] == 2.35
    assert by_venue["H"]["corners"] == 8.0 and by_venue["H"]["corners_conc"] == 3.0
    assert by_venue["A"]["real_xg"] == 0.75
    assert by_venue["A"]["corners"] == 3.0 and by_venue["A"]["corners_conc"] == 8.0


def test_build_players_renders_risers_edge_and_bundesliga_ligue1(tmp_path, monkeypatch):
    from etl import build_site
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    (tmp_path / "players_pl.json").write_text(json.dumps({
        "players": [{"name": "Bukayo Saka", "web_name": "Saka", "team": "Arsenal", "position": "MID",
                     "form": 8.0, "total_points": 40, "goals": 4, "assists": 2, "minutes": 360,
                     "ict_index": 30.0, "now_cost": 10.0, "points_per_million": 4.0}],
        "in_form_xi": {"MID": [{"name": "Bukayo Saka", "team": "Arsenal", "form": 8.0}]},
        "risers": [{"name": "Bukayo Saka", "team": "Arsenal", "edge": 2.45}],
    }))
    (tmp_path / "player_rankings_official_bundesliga.json").write_text(json.dumps({
        "goals": [{"player": "Harry Kane", "club_id": "DFL-CLU-00000G", "value": 6}],
        "assists": [{"player": "Harry Kane", "club_id": "DFL-CLU-00000G", "value": 3}],
    }))
    (tmp_path / "player_rankings_official_ligue1.json").write_text(json.dumps({
        "scorers": [{"player": "Ousmane Dembele", "club": "Paris SG", "goals": 5, "assists": 2, "minutes": 400}],
        "assists": [],
    }))
    html = build_site.build_players({}, pd.DataFrame(), "2026-10-19")
    assert "+2.45" in html
    assert "Harry Kane" in html
    assert "Ousmane Dembele" in html


def test_team_news_ignores_departed_status_u():
    from etl.team_news import build_team_news_pl
    boot = {
        "teams": [{"id": 1, "name": "Arsenal"}],
        "elements": [
            {"id": 10, "first_name": "Ethan", "second_name": "Nwaneri", "team": 1,
             "element_type": 3, "status": "u", "minutes": 0,
             "chance_of_playing_this_round": 0,
             "news": "Has joined Borussia Dortmund on loan for the rest of the season"},
            {"id": 11, "first_name": "William", "second_name": "Saliba", "team": 1,
             "element_type": 2, "status": "i", "minutes": 450,
             "chance_of_playing_this_round": 0, "news": "Back injury"},
        ],
    }
    tn = build_team_news_pl(boot)["teams"]["Arsenal"]
    names = [p["player"] for p in tn["out"]]
    assert "William Saliba" in names
    assert "Ethan Nwaneri" not in names


def test_multi_source_team_news_parsers_and_merge():
    from etl.team_news import merge_multi_source_news, parse_sportsgambler, parse_transfermarkt

    sg_html = (
        '<div class="injury-block"><h3 class="injuries-title"><a href="/x">Barcelona</a></h3>'
        '<div class="inj-row"><span class="inj-type redcard"></span>'
        '<span class="inj-player">Pedri</span><span class="inj-position h-sm">M</span>'
        '<span class="inj-game h-sm">10</span><span class="inj-goals h-sm">2</span>'
        '<span class="inj-assist h-sm">3</span><span class="inj-info">Yellow cards</span>'
        '<span class="inj-return h-sm">-</span></div></div>'
    )
    sg = parse_sportsgambler(sg_html, "laliga")
    assert len(sg) == 1 and sg[0]["kind"] == "suspended" and sg[0]["team"] == "Barcelona"

    tm_html = (
        '<tr class="odd"><td><table><tr><td><td class="hauptlink">'
        '<a title="Lamine Yamal">Lamine Yamal</a></td></tr><tr><td>Right Winger</td></tr></table></td>'
        '<td class="zentriert no-border-rechts"><a title="FC Barcelona"></a></td>'
        '<td class="links">Ankle problems</td><td class="zentriert">29/11/2026</td>'
        '<td class="rechts">€220.00M</td></tr>'
    )
    tm = parse_transfermarkt(tm_html, "laliga")
    assert len(tm) == 1 and tm[0]["market_value_m"] == 220.0 and tm[0]["expected_return"] == "2026-11-29"

    merged = merge_multi_source_news("laliga", None, sg, tm, {})
    barca = merged["teams"]["Barcelona"]
    assert len(barca["out"]) == 2
    assert barca["drag_att"] > 0


def test_build_europe_filters_to_top5_ucl_uel(tmp_path, monkeypatch):
    from etl import build_site
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    (tmp_path / "european_fixtures.jsonl").write_text("\n".join([
        json.dumps({"fixture_id": "e1", "date": "2026-11-25", "competition": "UCL",
                    "home": "Arsenal", "away": "FC Porto", "home_goals": None, "away_goals": None, "status": "scheduled"}),
        json.dumps({"fixture_id": "e2", "date": "2026-11-25", "competition": "UEL",
                    "home": "Roma", "away": "Lazio", "home_goals": 2, "away_goals": 1, "status": "finished"}),
    ]) + "\n")
    html = build_site.build_europe({}, "2026-11-25")
    assert "Arsenal" in html and "Roma" in html and "Champions League" in html and "Europa League" in html


def test_dvc_yaml_valid_and_pam_before_fit():
    import yaml

    doc = yaml.safe_load((cfg.settings.repo_root / "dvc.yaml").read_text())
    stages = doc["stages"]
    order = list(stages.keys())
    assert order.index("features") < order.index("pam_select") < order.index("fit")

    pam_deps = set(stages["pam_select"]["deps"])
    assert "etl/features.py" in pam_deps
    assert "etl/pam_select.py" in pam_deps
    assert "data/features_pl.csv" in pam_deps

    pam_outs = set(stages["pam_select"]["outs"])
    fit_deps = set(stages["fit"]["deps"])
    for lg in cfg.settings.league_order:
        assert f"data/pam_selection_{lg}.json" in pam_outs
        assert f"data/pam_selection_{lg}.json" in fit_deps


def _seed_refresh_dir(tmp_path, feature_logic_ver="v2abcdef1234",
                      params_ver="v2abcdef1234", pam_ver="v2abcdef1234",
                      pam_cols=("h_gf_pg", "a_gf_pg"),
                      csv_cols=("fixture_id", "h_gf_pg", "a_gf_pg"),
                      missing_pam=()):
    from datetime import datetime, timezone
    now_iso = datetime.now(timezone.utc).isoformat()
    for lg in cfg.settings.league_order:
        pd.DataFrame([{
            "fixture_id": f"{lg}_1", "date": "2026-10-10", "season": "2026",
            "home": "A", "away": "B", "home_goals": 1, "away_goals": 0, "status": "finished",
        }]).to_csv(tmp_path / f"fixtures_{lg}.csv", index=False)
        pd.DataFrame(columns=list(csv_cols)).to_csv(tmp_path / f"features_{lg}.csv", index=False)
        (tmp_path / f"features_{lg}.meta.json").write_text(json.dumps({
            "feature_logic_version": feature_logic_ver,
        }))
        (tmp_path / f"params_{lg}.json").write_text(json.dumps({
            "feature_logic_version": params_ver,
            "feature_set_version": params_ver[:8],
        }))
        (tmp_path / f"calibration_{lg}.json").write_text(json.dumps({
            "computed_at": now_iso,
        }))
        if lg not in missing_pam:
            pam_payload = {
                "computed_at": now_iso,
                "groups": {"attack_defense": list(pam_cols)},
            }
            if pam_ver is not None:
                pam_payload["feature_set_version"] = pam_ver[:8]
                pam_payload["feature_logic_version"] = pam_ver
            (tmp_path / f"pam_selection_{lg}.json").write_text(json.dumps(pam_payload))


def test_refresh_runs_pam_select_before_fit_when_feature_version_changes(tmp_path, monkeypatch):
    import argparse
    from etl import refresh

    _seed_refresh_dir(
        tmp_path,
        feature_logic_ver="newver123456",
        params_ver="oldver000000",
        pam_ver="oldver000000",
    )
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    calls = []
    monkeypatch.setattr(refresh, "write_manifest", lambda: {})
    monkeypatch.setattr(refresh, "run_module", lambda cmd: calls.append(list(cmd)))

    code, _ = refresh._refresh(argparse.Namespace(force=True))
    assert code == 0

    modules = [c[0] for c in calls]
    assert "pam_select" in modules
    assert modules.index("features") < modules.index("pam_select") < modules.index("fit")
    pam_cmd = calls[modules.index("pam_select")]
    assert "--leagues" in pam_cmd
    for lg in cfg.settings.league_order:
        assert lg in pam_cmd
    fit_cmd = calls[modules.index("fit")]
    assert "--skip-walkforward" not in fit_cmd


def test_refresh_skips_pam_select_when_fresh_and_matching_version(tmp_path, monkeypatch):
    import argparse
    from etl import refresh

    _seed_refresh_dir(tmp_path)
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    calls = []
    monkeypatch.setattr(refresh, "write_manifest", lambda: {})
    monkeypatch.setattr(refresh, "run_module", lambda cmd: calls.append(list(cmd)))

    code, _ = refresh._refresh(argparse.Namespace(force=True))
    assert code == 0

    modules = [c[0] for c in calls]
    assert "pam_select" not in modules
    fit_cmd = calls[modules.index("fit")]
    assert "--skip-walkforward" in fit_cmd


def test_refresh_runs_pam_select_only_for_missing_league(tmp_path, monkeypatch):
    import argparse
    from etl import refresh

    _seed_refresh_dir(tmp_path, missing_pam=("pl",))
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    calls = []
    monkeypatch.setattr(refresh, "write_manifest", lambda: {})
    monkeypatch.setattr(refresh, "run_module", lambda cmd: calls.append(list(cmd)))

    refresh._refresh(argparse.Namespace(force=True))
    modules = [c[0] for c in calls]
    pam_cmd = calls[modules.index("pam_select")]
    assert pam_cmd == ["pam_select", "--leagues", "pl"]
    fit_cmd = calls[modules.index("fit")]
    assert "--skip-walkforward" not in fit_cmd


def _seed_site_league(tmp_path, league="pl", params=None, team_news=None, pam=None):
    pd.DataFrame([
        {"fixture_id": "f_fin", "date": "2026-10-10", "season": "2026",
         "home": "Arsenal", "away": "Chelsea", "home_goals": 2, "away_goals": 1, "status": "finished"},
        {"fixture_id": "f_up", "date": "2026-10-25", "season": "2026",
         "home": "Arsenal", "away": "Chelsea", "home_goals": None, "away_goals": None, "status": "scheduled"},
    ]).to_csv(tmp_path / f"fixtures_{league}.csv", index=False)
    pd.DataFrame([
        {"fixture_id": "f_fin", "season": "2026", "home": "Arsenal", "away": "Chelsea"},
    ]).to_csv(tmp_path / f"features_{league}.csv", index=False)
    (tmp_path / f"h2h_{league}.json").write_text("{}")
    if params is not None:
        (tmp_path / f"params_{league}.json").write_text(json.dumps(params))
    if team_news is not None:
        (tmp_path / f"team_news_{league}.json").write_text(json.dumps(team_news))
    if pam is not None:
        (tmp_path / f"pam_selection_{league}.json").write_text(json.dumps(pam))


def test_build_fixture_what_to_expect_prefers_shrunk_ewma_and_injury_ctx(tmp_path, monkeypatch):
    from etl import build_site

    _seed_site_league(
        tmp_path,
        league="pl",
        params={"chosen_ml": "multinomial_ridge"},
        team_news={
            "source": "FPL",
            "teams": {
                "Arsenal": {
                    "out": [{"player": "Bukayo Saka", "kind": "injured", "regular_starter": True}],
                    "doubtful": [],
                    "drag_att": 0.12,
                    "drag_def": 0.0,
                }
            },
        },
    )
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    ld = LeagueData("pl")
    row = pd.Series({
        "fixture_id": "f_up", "date": "2026-10-25", "home": "Arsenal", "away": "Chelsea",
        "p_home_poisson": 0.50, "p_draw_poisson": 0.25, "p_away_poisson": 0.25,
        "p_home_ml": 0.55, "p_draw_ml": 0.25, "p_away_ml": 0.20,
        "p_home_ens": 0.53, "p_draw_ens": 0.25, "p_away_ens": 0.22,
        "xg_home": 1.75, "xg_away": 1.05,
    })

    # New feature columns present (season-shrunk, EWMA, opp-adj, ctx_inj_*, capped euro=90).
    feats_new = {
        "h_gf_eb": 1.85, "a_ga_eb": 1.12,
        "h_gf_ewma": 1.92, "a_ga_ewma": 1.05,
        "h_opp_att_goals": 0.41, "a_opp_def_goals": -0.18,
        "h_shot_diff_ewma": 4.2, "a_shot_diff_ewma": -1.1,
        "h_xg_proxy_ewma": 1.88, "a_xg_proxy_ewma": 1.04,
        "h_euro_days_since": 90, "a_euro_days_since": 90,
        "ctx_inj_att_home": 0.12, "ctx_inj_def_home": 0.0, "ctx_key_abs_home": 2,
        "ctx_inj_att_away": 0.0, "ctx_inj_def_away": 0.0, "ctx_key_abs_away": 0,
        "ctx_games14_home": 2, "ctx_games14_away": 1,
        "ctx_gk_save_home": 0.74, "ctx_gk_save_away": 0.69,
        "h_squad_top3_ga_l5": 5, "a_squad_top3_ga_l5": 3,
    }
    html_new = build_site.build_fixture("pl", ld, row, feats_new, "2026-10-20")
    assert "season-shrunk" in html_new
    assert "1.85" in html_new and "1.12" in html_new
    assert "EWMA 1.92 vs 1.05" in html_new
    assert "opp-adj +0.41 / -0.18" in html_new
    assert "xG proxy" in html_new
    assert "att -12%" in html_new and "2 key out" in html_new
    assert "Multinomial Ridge" in html_new
    assert "European congestion" not in html_new  # capped at 90 must not trigger alert
    import re
    assert not re.search(r"\bnan\b", html_new.lower())

    # Distant (>21d) fixture where ctx_inj_att_home is gated to 0.0 while team_news has drag_att=0.12.
    feats_far = dict(feats_new, ctx_inj_att_home=0.0, ctx_key_abs_home=0)
    html_far = build_site.build_fixture("pl", ld, row, feats_far, "2026-10-20")
    assert "0% match scaling" in html_far

    # Legacy fallback when feats omits new cols and latest_team_features only has legacy keys.
    monkeypatch.setattr(ld, "latest_team_features", lambda t: {
        "gf_pg_l5": 1.40 if t == "Arsenal" else 1.00,
        "ga_pg_l5": 0.80 if t == "Arsenal" else 1.60,
        "shot_diff_pg": 2.0,
    })
    html_legacy = build_site.build_fixture("pl", ld, row, {
        "h_injury_drag_att": 0.08, "h_injury_drag_def": 0.0, "h_key_absences": 1,
    }, "2026-10-20")
    assert "1.40" in html_legacy and "1.60" in html_legacy and "last-5" in html_legacy
    assert "att -8%" in html_legacy and "1 key out" in html_legacy


def test_build_track_record_methodology_and_insights_reflect_log_pool_and_ridge(tmp_path, monkeypatch):
    from etl import build_site

    params = {
        "chosen_ml": "multinomial_ridge",
        "log_pool": {"method": "log_pool", "w_dc": 0.45, "w_ml": 0.55, "b": [0.0, 0.0, 0.0]},
        "dc": {"xi": 0.002, "home_adv": 0.31, "rho": -0.06, "n_matches": 1000},
        "feature_mask": {
            "source": "pam",
            "pam_compare": {
                "pam_best_ml": "multinomial_ridge",
                "full_best_ml": "xgb_tiny",
                "pam_logloss": 0.9912,
                "full_logloss": 1.0234,
                "pam_wins": True,
            },
        },
        "walkforward": {
            "poisson": {"logloss": 1.0100, "brier": 0.60, "rps": 0.21, "accuracy": 0.50},
            "multinomial_ridge": {"logloss": 0.9912, "brier": 0.59, "rps": 0.20, "accuracy": 0.52},
            "xgb_tiny": {"logloss": 1.0234, "brier": 0.61, "rps": 0.21, "accuracy": 0.49},
            "ensemble": {"logloss": 0.9750, "brier": 0.58, "rps": 0.195, "accuracy": 0.54},
            "odds": {"logloss": 0.9550, "brier": 0.56, "rps": 0.190, "accuracy": 0.55},
            "baseline": {"logloss": 1.0700, "brier": 0.65, "rps": 0.23, "accuracy": 0.44},
            "chosen_ml": "multinomial_ridge",
            "always_home_accuracy": 0.44,
        },
    }
    pam = {
        "groups": {"elo_pi": ["h_elo", "a_elo", "pi_diff"]},
        "selection_frequency": {"elo_pi": 0.95},
        "selected_groups": ["elo_pi"],
        "jaccard_stability": 0.85,
    }
    for lg in cfg.settings.league_order:
        _seed_site_league(tmp_path, league=lg, params=params, pam=pam)

    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    datas = {lg: LeagueData(lg) for lg in cfg.settings.league_order}

    tr_html = build_site.build_track_record(datas, "2026-10-20")
    assert "multinomial_ridge *" in tr_html
    assert "odds (Shin closing benchmark)" in tr_html
    assert "log-pool" in tr_html

    meth_html = build_site.build_methodology(datas, "2026-10-20")
    assert "w_dc=0.45, w_ml=0.55" in meth_html
    assert "Multinomial Ridge" in meth_html
    assert "Shin (2014)" in meth_html
    assert "10,000 Monte Carlo" in meth_html

    ins_html = build_site.build_model_insights(datas, "2026-10-20")
    assert "selected multinomial_ridge vs full xgb_tiny" in ins_html
    assert "0.9912" in ins_html and "1.0234" in ins_html


def test_team_depth_data_passes_log_pool_calibrator(tmp_path, monkeypatch):
    import numpy as np
    from etl import build_site, fit

    build_site._depth_cache.clear()
    _seed_site_league(tmp_path, league="pl")
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    ld = LeagueData("pl")

    class _DummyPoisson:
        def predict_proba_df(self, df, cols):
            return np.full((len(df), 3), [0.2, 0.3, 0.5])

    class _DummyML:
        def predict_proba(self, X):
            return np.full((len(X), 3), [0.25, 0.25, 0.5])

    cal = {"method": "log_pool", "w_dc": 0.4, "w_ml": 0.6, "b": [0.0, 0.0, 0.0]}
    monkeypatch.setattr(fit, "load_models", lambda lg: (_DummyPoisson(), _DummyML(), [], {"log_pool": cal}))

    seen = {}
    def _fake_blend(p_dc, p_ml, calibrator=None):
        seen["calibrator"] = calibrator
        return 0.5 * p_dc + 0.5 * p_ml

    monkeypatch.setattr(fit, "blend_ensemble", _fake_blend, raising=False)
    out = build_site.team_depth_data(ld)
    assert seen["calibrator"] == cal
    assert out["Arsenal"]["exp_pts"] > 0
    build_site._depth_cache.clear()


def test_build_league_renders_playoff_and_match_leverage(tmp_path, monkeypatch):
    from etl import build_site

    _seed_site_league(tmp_path, league="bundesliga")
    pd.DataFrame([
        {"team": "Arsenal", "p_title": 0.45, "p_top4": 0.85,
         "p_relegation_playoff": 0.17, "p_relegation": 0.04},
        {"team": "Chelsea", "p_title": 0.10, "p_top4": 0.35,
         "p_relegation_playoff": 0.25, "p_relegation": 0.15},
    ]).to_csv(tmp_path / "odds_bundesliga.csv", index=False)
    pd.DataFrame([{
        "fixture_id": "f_up", "date": "2026-10-25", "home": "Arsenal", "away": "Chelsea",
        "home_title_swing": 0.142, "home_top4_swing": 0.210, "home_releg_swing": 0.01,
        "away_title_swing": 0.080, "away_top4_swing": 0.195, "away_releg_swing": 0.0,
        "max_leverage": 0.210,
    }]).to_csv(tmp_path / "match_leverage_bundesliga.csv", index=False)
    pred = pd.DataFrame([{
        "fixture_id": "f_up", "date": "2026-10-25", "home": "Arsenal", "away": "Chelsea",
        "p_home_ens": 0.55, "p_draw_ens": 0.25, "p_away_ens": 0.20,
        "xg_home": 1.8, "xg_away": 1.1,
    }])
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    ld = LeagueData("bundesliga")
    html = build_site.build_league("bundesliga", ld, pred, "2026-10-20")
    assert "Playoff" in html
    assert "17%" in html
    assert "High-stakes matches" in html
    assert "Top 4 21.0pp" in html
    assert "21.0pp" in html


def test_build_track_record_renders_new_models_and_cohort_ledger(tmp_path, monkeypatch):
    from etl import build_site

    params = {
        "chosen_ml": "ordinal_logit",
        "log_pool": {"method": "log_pool", "w_dc": 0.45, "w_ml": 0.55, "b": [0.0, 0.0, 0.0]},
        "dc": {"xi": 0.002, "home_adv": 0.31, "rho": -0.06, "n_matches": 1000},
        "walkforward": {
            "poisson": {"logloss": 1.01, "accuracy": 0.50},
            "ordinal_logit": {"logloss": 0.985, "accuracy": 0.53},
            "xgb_poisson": {"logloss": 0.992, "accuracy": 0.51},
            "ensemble": {"logloss": 0.972, "brier": 0.58, "rps": 0.194, "accuracy": 0.54},
            "odds": {"logloss": 0.955, "rps": 0.190, "accuracy": 0.55},
            "baseline": {"logloss": 1.07, "accuracy": 0.44},
            "chosen_ml": "ordinal_logit",
        },
    }
    for lg in cfg.settings.league_order:
        _seed_site_league(tmp_path, league=lg, params=params)
    pd.DataFrame([
        {
            "fixture_id": "f1", "date": "2026-11-28", "model_version": "v2026-12-02",
            "p_away_ens": 0.2, "p_draw_ens": 0.2, "p_home_ens": 0.6,
            "result": 2, "rps_ens": 0.16, "brier_ens": 0.24, "market_logloss": 0.55,
        },
        {
            "fixture_id": "f0", "date": "2026-10-15", "model_version": "v2026-10-06",
            "p_away_ens": 0.5, "p_draw_ens": 0.3, "p_home_ens": 0.2,
            "result": 2, "rps_ens": 0.40, "brier_ens": 0.98, "market_logloss": 0.65,
        },
    ]).to_csv(tmp_path / "predictions_ledger_pl.csv", index=False)

    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    datas = {lg: LeagueData(lg) for lg in cfg.settings.league_order}
    html = build_site.build_track_record(datas, "2026-12-02")
    assert "ordinal_logit *" in html
    assert "xgb_poisson" in html
    assert "v2026-12-02" in html and "v2026-10-06" in html
    assert "vs Mkt LL" in html
    assert "Ordinal Logit" in build_site.build_methodology(datas, "2026-12-02")


def test_build_league_and_fixture_render_ensemble_xg_and_expected_shots(tmp_path, monkeypatch):
    from etl import build_site

    _seed_site_league(tmp_path, league="pl")
    pred = pd.DataFrame([{
        "fixture_id": "f_up", "date": "2026-10-25", "home": "Arsenal", "away": "Chelsea",
        "p_home_poisson": 0.45, "p_draw_poisson": 0.25, "p_away_poisson": 0.30,
        "p_home_ml": 0.58, "p_draw_ml": 0.24, "p_away_ml": 0.18,
        "p_home_ens": 0.54, "p_draw_ens": 0.25, "p_away_ens": 0.21,
        "xg_home": 1.35, "xg_away": 1.05,
        "xg_home_ens": 1.62, "xg_away_ens": 0.94,
        "xs_home": 16.4, "xs_away": 10.2,
        "xsot_home": 5.8, "xsot_away": 3.4,
    }])
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    ld = LeagueData("pl")
    lg_html = build_site.build_league("pl", ld, pred, "2026-10-20")
    assert "xG 1.62 - 0.94" in lg_html
    assert "Shots 16.4 - 10.2 (5.8 - 3.4 SoT)" in lg_html

    fx_html = build_site.build_fixture("pl", ld, pred.iloc[0], {}, "2026-10-20")
    assert "1.62 - 0.94" in fx_html
    assert "1.35 - 1.05" in fx_html
    assert "Expected shots" in fx_html
    assert "16.4" in fx_html and "5.8" in fx_html
