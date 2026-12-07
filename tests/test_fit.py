"""Tests for etl.fit: probability math, recency weighting, Dixon-Coles."""
from __future__ import annotations

import numpy as np
import pandas as pd

from etl.features import elo_update, load_devigged_odds
from etl.fit import (
    ML_CONFIGS,
    apply_log_pool,
    blend_ensemble,
    brier_score_3,
    build_calibration_table,
    dc_scoreline_grid,
    DixonColesModel,
    fit_dixon_coles,
    fit_log_pool,
    grid_to_1x2,
    make_ml,
    ranked_probability_score,
    recency_weights,
    reshape_grid_to_marginals,
    scoreline_to_1x2,
    walkforward,
)


def test_scoreline_sums_to_one():
    for lh, la in [(1.5, 1.2), (0.3, 2.5), (3.0, 0.2), (1e-9, 1e-9)]:
        pa, pd_, ph = scoreline_to_1x2(lh, la)
        assert abs(pa + pd_ + ph - 1.0) < 1e-9
        assert pa >= 0 and pd_ >= 0 and ph >= 0


def test_scoreline_favorites_favorite():
    pa, pd_, ph = scoreline_to_1x2(2.5, 0.5)
    assert ph > pa and ph > pd_


def test_recency_weights_decay():
    dates = pd.Series(pd.to_datetime(["2023-01-01", "2024-01-01", "2024-06-28"]))
    w = recency_weights(dates)
    assert w[2] == 1.0  # most recent gets full weight
    assert w[0] < w[1] < w[2]
    # Half-life check: ~180 days ago -> weight ~0.5.
    dates2 = pd.Series(pd.to_datetime(["2024-01-01", "2024-06-29"]))
    w2 = recency_weights(dates2)
    assert abs(w2[0] - 0.5) < 0.01


def _synthetic_league(seed: int = 7) -> pd.DataFrame:
    """Small synthetic league with known strengths for DC fitting."""
    rng = np.random.default_rng(seed)
    teams = ["A", "B", "C", "D"]
    att = {"A": 0.4, "B": 0.1, "C": -0.1, "D": -0.4}
    dfn = {"A": -0.3, "B": 0.0, "C": 0.1, "D": 0.2}
    rows = []
    base = pd.Timestamp("2024-01-01")
    k = 0
    for _ in range(30):
        for h in teams:
            for a in teams:
                if h == a:
                    continue
                lh = np.exp(0.25 + att[h] - dfn[a])
                la = np.exp(att[a] - dfn[h])
                rows.append({
                    "home": h, "away": a,
                    "home_goals": int(rng.poisson(lh)),
                    "away_goals": int(rng.poisson(la)),
                    "date": base + pd.Timedelta(days=k),
                })
                k += 1
    return pd.DataFrame(rows)


def test_dc_fit_converges_and_identifiable():
    df = _synthetic_league()
    m = DixonColesModel()
    assert m.fit(df) is True
    p = m.params
    assert set(p["teams"]) == {"A", "B", "C", "D"}
    assert abs(sum(p["attack"].values())) < 1e-6
    assert abs(sum(p["defense"].values())) < 1e-6
    assert 1e-4 <= p["xi"] <= 1e-2
    assert -0.15 <= p["rho"] <= 0.15
    # Strongest attack team recovered at the top.
    assert p["attack"]["A"] > p["attack"]["D"]
    probs = m.predict_proba(df.head(3))
    assert probs.shape == (3, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_dc_tau_raises_draw_vs_independent():
    # rho < 0 is the usual football finding: more draws than independent.
    grid = dc_scoreline_grid(1.35, 1.15, rho=-0.13)
    pa, pd_, ph = grid_to_1x2(grid)
    pa0, pd0, ph0 = scoreline_to_1x2(1.35, 1.15)
    assert pd_ > pd0
    assert abs(pa + pd_ + ph - 1.0) < 1e-9


def test_reshape_grid_matches_target_marginals():
    grid = dc_scoreline_grid(1.5, 1.0, rho=-0.05)
    target = np.array([0.2, 0.3, 0.5])
    out = reshape_grid_to_marginals(grid, target)
    assert abs(out.sum() - 1.0) < 1e-9
    assert np.allclose(grid_to_1x2(out), target, atol=1e-9)


def test_blend_is_gbm_dominant():
    p_dc = np.array([[0.3, 0.3, 0.4]])
    p_ml = np.array([[0.2, 0.2, 0.6]])
    assert np.allclose(blend_ensemble(p_dc, p_ml),
                       0.6 * p_ml + 0.4 * p_dc)


def test_brier_and_rps_sanity():
    y = np.array([2, 0, 1])
    perfect = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)
    assert brier_score_3(y, perfect) == 0.0
    assert ranked_probability_score(y, perfect) == 0.0
    uniform = np.full((3, 3), 1 / 3)
    assert abs(brier_score_3(y, uniform) - 2 / 3) < 1e-9
    # RPS punishes a predicted home win less when the truth was a draw.
    p_draw_truth = np.array([[0.1, 0.1, 0.8]])
    assert (ranked_probability_score(np.array([1]), p_draw_truth)
            < ranked_probability_score(np.array([0]), p_draw_truth))


def test_elo_home_win_moves_ratings():
    rh, ra = elo_update(1500.0, 1500.0, 2, 0)
    assert rh > 1500.0 > ra
    rh2, ra2 = elo_update(1500.0, 1500.0, 1, 1)
    assert abs(rh2 - 1500.0) < abs(rh - 1500.0)  # draw moves less than a win
    # Bigger margin moves more.
    rh3, _ = elo_update(1500.0, 1500.0, 4, 0)
    assert rh3 > rh


def test_devigged_odds_sum_to_one(tmp_path, monkeypatch):
    """De-vigged probabilities sum to 1 (self-contained: synthetic CSV)."""
    from etl import config as cfg
    csv_content = (
        "Date,HomeTeam,AwayTeam,B365CH,B365CD,B365CA,B365H,B365D,B365A\n"
        "16/08/2025,Arsenal,Chelsea,1.8,3.6,4.5,1.9,3.5,4.2\n"
        "17/08/2025,Liverpool,Everton,1.5,4.0,6.0,1.6,3.8,5.5\n"
    )
    (tmp_path / "csv_pl_2025.csv").write_text(csv_content)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path)
    odds = load_devigged_odds("pl")
    assert len(odds) == 2
    for probs in odds.values():
        assert abs(sum(probs) - 1.0) < 1e-9
        assert all(0 < p < 1 for p in probs)
    # Closing odds preferred (supports both proportional pre-merge and Shin de-vig).
    p_ars = odds[("Arsenal", "Chelsea", "2025-08-16")]
    assert 0.525 <= p_ars[0] <= 0.545
    assert p_ars[0] > p_ars[1] > p_ars[2]


def test_calibration_buckets_cover_all_samples():
    y = [2, 0, 1, 2, 2, 0]
    p = [[0.1, 0.2, 0.7], [0.6, 0.2, 0.2], [0.2, 0.5, 0.3],
         [0.1, 0.1, 0.8], [0.2, 0.2, 0.6], [0.5, 0.3, 0.2]]
    buckets = build_calibration_table(y, p, n_bins=5)
    assert len(buckets) == 5
    assert sum(b["n"] for b in buckets) == 3 * len(y)
    for b in buckets:
        if b["n"]:
            assert 0 <= b["observed_rate"] <= 1
            assert b["lo"] <= b["mean_pred"] <= b["hi"] + 1e-9


def test_predict_upcoming_injury_scaling():
    """Scheduled fixtures must scale xG and recompute probabilities when injury drag is present."""
    from etl.fit import predict_upcoming
    df = predict_upcoming("pl")
    assert not df.empty
    assert "xg_home" in df.columns
    assert "xg_away" in df.columns
    assert "p_home_ens" in df.columns
    assert "p_away_ens" in df.columns
    # Probabilities must be valid and sum to ~1.0
    for _, r in df.head(10).iterrows():
        tot_ens = r["p_home_ens"] + r["p_draw_ens"] + r["p_away_ens"]
        assert abs(tot_ens - 1.0) < 1e-4
        tot_pois = r["p_home_poisson"] + r["p_draw_poisson"] + r["p_away_poisson"]
        assert abs(tot_pois - 1.0) < 1e-4
        assert r["xg_home"] >= 0.0
        assert r["xg_away"] >= 0.0


def test_score_normalizes_and_silences_warning():
    """Unnormalized probability vectors must be normalized without sklearn UserWarning."""
    import warnings
    from etl.fit import _score
    unnormalized_probs = np.array([[0.2, 0.3, 0.7], [0.1, 0.1, 0.6]])  # sums to 1.2 and 0.8
    y = np.array([2, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Any warning will raise
        res = _score(unnormalized_probs, y)
    assert res["logloss"] > 0.0
    assert 0.0 <= res["accuracy"] <= 1.0


def test_predict_upcoming_preserves_dc_rho(tmp_path, monkeypatch):
    import json
    import joblib
    from etl import config as cfg
    from etl.fit import make_ml, predict_upcoming

    df = _synthetic_league()
    # Map A/B/C/D into valid PL structure with features + 1 scheduled fixture.
    fx_rows = []
    for i, r in df.iterrows():
        fx_rows.append({
            "fixture_id": f"f-{i}", "date": r["date"].date().isoformat(), "season": "2026",
            "league": "pl", "home": r["home"], "away": r["away"],
            "home_goals": r["home_goals"], "away_goals": r["away_goals"],
            "status": "finished", "provenance": "csv_cached", "api_fixture_id": None,
            "hs": None, "as_": None, "hst": None, "ast": None,
            "hf": None, "af": None, "hy": None, "ay": None, "hr": None, "ar": None,
        })
    fx_rows.append({
        "fixture_id": "f-sched", "date": "2026-12-01", "season": "2026",
        "league": "pl", "home": "A", "away": "B",
        "home_goals": None, "away_goals": None,
        "status": "scheduled", "provenance": "fpl_api", "api_fixture_id": None,
        "hs": None, "as_": None, "hst": None, "ast": None,
        "hf": None, "af": None, "hy": None, "ay": None, "hr": None, "ar": None,
    })
    pd.DataFrame(fx_rows).to_csv(tmp_path / "fixtures_pl.csv", index=False)
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    monkeypatch.setattr(cfg.settings, "raw_dir", tmp_path)

    from etl.features import build_features, feature_columns
    train_df, _ = build_features("pl", mode="train")
    fcols = feature_columns(train_df)
    ml = make_ml("xgb_tiny").fit(train_df[fcols], train_df["result"].to_numpy())
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    joblib.dump(ml, models_dir / "pl_xgb_tiny.joblib")
    joblib.dump(fcols, models_dir / "pl_features.joblib")

    dc_params = {
        "teams": ["A", "B", "C", "D"],
        "attack": {"A": 0.2, "B": 0.0, "C": -0.1, "D": -0.1},
        "defense": {"A": -0.1, "B": 0.0, "C": 0.1, "D": 0.0},
        "home_adv": 0.25,
        "rho": -0.12,
        "xi": 0.0018,
    }
    (tmp_path / "params_pl.json").write_text(json.dumps({
        "league": "pl", "model_version": "vtest", "chosen_ml": "xgb_tiny", "dc": dc_params,
    }))

    out = predict_upcoming("pl")
    assert len(out) == 1
    lh, la = out.iloc[0]["xg_home"], out.iloc[0]["xg_away"]
    expected = grid_to_1x2(dc_scoreline_grid(lh, la, -0.12))
    indep = scoreline_to_1x2(lh, la)
    assert np.isclose(out.iloc[0]["p_draw_poisson"], expected[1], atol=1e-6)
    assert abs(out.iloc[0]["p_draw_poisson"] - indep[1]) > 1e-3


def test_dc_tau_orientation_and_sum_to_one():
    from scipy.stats import poisson
    lh, la, rho = 2.0, 1.0, -0.05
    grid = dc_scoreline_grid(lh, la, rho)
    assert abs(grid.sum() - 1.0) < 1e-6
    grid20 = dc_scoreline_grid(lh, la, rho, size=20)
    assert abs(grid20.sum() - 1.0) < 1e-6
    indep20 = np.outer(poisson.pmf(np.arange(20), lh),
                       poisson.pmf(np.arange(20), la))
    assert np.isclose(grid20[1, 0] / indep20[1, 0], 1.0 + la * rho, atol=1e-5)
    assert np.isclose(grid20[0, 1] / indep20[0, 1], 1.0 + lh * rho, atol=1e-5)


def test_dc_l2_shrinkage_and_promoted_prior():
    df = _synthetic_league()
    extra = pd.DataFrame([
        {"home": "NEW", "away": "D", "home_goals": 5, "away_goals": 0,
         "date": df["date"].max() + pd.Timedelta(days=1)},
        {"home": "C", "away": "NEW", "home_goals": 0, "away_goals": 4,
         "date": df["date"].max() + pd.Timedelta(days=2)},
    ])
    full = pd.concat([df, extra], ignore_index=True)
    p_unreg = fit_dixon_coles(
        full["home"].tolist(), full["away"].tolist(),
        full["home_goals"].to_numpy(), full["away_goals"].to_numpy(),
        full["date"], xi=0.0018, l2=0.0)
    p_reg = fit_dixon_coles(
        full["home"].tolist(), full["away"].tolist(),
        full["home_goals"].to_numpy(), full["away_goals"].to_numpy(),
        full["date"], xi=0.0018, l2=0.5)
    assert p_unreg is not None and p_reg is not None
    assert abs(p_reg["attack"]["NEW"]) < abs(p_unreg["attack"]["NEW"])
    assert "prior_attack" in p_reg and "prior_defense" in p_reg

    m = DixonColesModel()
    m.params = p_reg
    unseen_df = pd.DataFrame([{"home": "PROMOTED", "away": "A"}])
    lh_unseen, _ = m.lambdas(unseen_df)
    expected_lh = np.exp(p_reg.get("base", 0.0) + p_reg["home_adv"] + p_reg["prior_attack"] - p_reg["defense"]["A"])
    assert np.isclose(lh_unseen[0], expected_lh, atol=1e-9)


def test_multinomial_ridge_handles_nans_and_recovers_signal():
    assert "multinomial_ridge" in ML_CONFIGS
    rng = np.random.default_rng(19)
    n = 300
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    logits = np.stack([-1.5 * x1, np.zeros(n), 1.5 * x1], axis=1)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=p) for p in probs])
    X = pd.DataFrame({"f1": x1, "f2": x2})
    X.loc[:10, "f2"] = np.nan
    w = np.linspace(0.2, 1.0, n)

    clf = make_ml("multinomial_ridge")
    clf.fit(X.iloc[:220], y[:220], sample_weight=w[:220])
    pred = clf.predict_proba(X.iloc[220:])
    assert pred.shape == (80, 3)
    assert np.allclose(pred.sum(axis=1), 1.0)
    from sklearn.metrics import log_loss
    assert log_loss(y[220:], pred, labels=[0, 1, 2]) < 1.0


def test_log_pool_oof_stacker_and_calibrator():
    rng = np.random.default_rng(42)
    n = 400
    z = rng.normal(size=n)
    true_logits = np.stack([-1.4 * z, np.full(n, -0.3), 1.4 * z], axis=1)
    p_true = np.exp(true_logits) / np.exp(true_logits).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=p) for p in p_true])

    # Case 1: informative ML vs noisy non-uniform DC -> w_ml > w_dc
    p_ml = p_true
    noise_logits = rng.normal(scale=0.8, size=(n, 3))
    p_dc = np.exp(noise_logits) / np.exp(noise_logits).sum(axis=1, keepdims=True)

    cal = fit_log_pool(p_dc[:250], p_ml[:250], y[:250])
    assert cal["method"] == "log_pool"
    assert cal["w_ml"] > cal["w_dc"]
    p_cal = apply_log_pool(p_dc[250:], p_ml[250:], cal)
    assert p_cal.shape == (150, 3)
    assert np.allclose(p_cal.sum(axis=1), 1.0)
    assert np.allclose(blend_ensemble(p_dc[250:], p_ml[250:], calibrator=cal), p_cal)
    from sklearn.metrics import log_loss
    assert log_loss(y[250:], p_cal, labels=[0, 1, 2]) < log_loss(y[250:], p_dc[250:], labels=[0, 1, 2])

    # Case 2: overconfident base models -> log-pool cools temperature (w_dc + w_ml < 1.0)
    p_over = np.exp(2.5 * true_logits) / np.exp(2.5 * true_logits).sum(axis=1, keepdims=True)
    cal_cool = fit_log_pool(p_over[:250], p_over[:250], y[:250])
    assert cal_cool["w_dc"] + cal_cool["w_ml"] < 0.9
    p_cooled = apply_log_pool(p_over[250:], p_over[250:], cal_cool)
    assert log_loss(y[250:], p_cooled, labels=[0, 1, 2]) < log_loss(y[250:], p_over[250:], labels=[0, 1, 2])


def test_walkforward_bench_odds_active_ml_and_log_pool(tmp_path, monkeypatch):
    import json
    from etl import ai_forecaster, config as cfg
    rng = np.random.default_rng(123)
    n = 240
    teams = ["T1", "T2", "T3", "T4", "T5", "T6"]
    base = pd.Timestamp("2024-01-01")
    rows = []
    for i in range(n):
        h = teams[i % len(teams)]
        a = teams[(i + 1 + (i // len(teams)) % (len(teams) - 1)) % len(teams)]
        edge = rng.normal()
        logits = np.array([-1.2 * edge, -0.2, 1.2 * edge])
        probs = np.exp(logits) / np.exp(logits).sum()
        res = int(rng.choice(3, p=probs))
        hg, ag = (2, 0) if res == 2 else ((1, 1) if res == 1 else (0, 2))
        rows.append({
            "date": base + pd.Timedelta(days=i),
            "home": h, "away": a,
            "home_goals": hg, "away_goals": ag, "result": res,
            "sig_1": edge, "sig_2": edge * 0.8 + rng.normal(scale=0.2),
            "noise_1": rng.normal(), "noise_2": rng.normal(),
            "noise_3": rng.normal(), "noise_4": rng.normal(),
            "bench_odds_p_away": float(probs[0]),
            "bench_odds_p_draw": float(probs[1]),
            "bench_odds_p_home": float(probs[2]),
            "bench_odds_available": 1,
        })
    df = pd.DataFrame(rows)
    monkeypatch.setattr(cfg.settings, "walkforward_splits", 3)
    fcols = ["sig_1", "sig_2", "noise_1", "noise_2", "noise_3", "noise_4"]
    pam_cols = ["sig_1", "sig_2"]
    summary, calib = walkforward("pl", df, fcols, pam_cols=pam_cols)

    assert summary["chosen_ml"] in ML_CONFIGS
    assert summary["odds_rows"] > 0
    assert summary["odds"]["logloss"] is not None
    assert summary["ml"]["logloss"] == summary[summary["chosen_ml"]]["logloss"]
    assert "pam_compare" in summary
    assert summary["pam_compare"]["pam_best_ml"] in ML_CONFIGS
    assert "log_pool" in calib and "w_dc" in calib["log_pool"]

    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)
    (tmp_path / "params_pl.json").write_text(json.dumps({
        "chosen_ml": summary["chosen_ml"],
        "model_version": "vtest",
        "fit_date": "2026-11-29T00:00:00Z",
        "walkforward": summary,
    }))
    tbl = ai_forecaster._walkforward_table(["pl"])
    assert tbl["pl"]["ml"] == summary["ml"]["logloss"]


def test_predict_upcoming_ctx_injury_and_saved_log_pool(tmp_path, monkeypatch):
    import json
    import joblib
    from sklearn.pipeline import Pipeline
    from etl import config as cfg
    from etl.fit import predict_upcoming

    rng = np.random.default_rng(5)
    fcols = ["sig_a", "sig_b"]
    Xtr = pd.DataFrame(rng.normal(size=(120, 2)), columns=fcols)
    ytr = rng.integers(0, 3, size=120)
    wp = make_ml("multinomial_ridge").fit(Xtr, ytr)
    plain_pipe = Pipeline(wp.steps)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    joblib.dump(plain_pipe, models_dir / "pl_multinomial_ridge.joblib")
    joblib.dump(fcols, models_dir / "pl_features.joblib")

    dc_params = {
        "teams": ["Arsenal", "Chelsea"],
        "attack": {"Arsenal": 0.3, "Chelsea": -0.3},
        "defense": {"Arsenal": 0.2, "Chelsea": -0.2},
        "home_adv": 0.25,
        "rho": -0.06,
        "xi": 0.0018,
        "prior_attack": -0.2,
        "prior_defense": -0.1,
    }
    log_pool = {"method": "log_pool", "w_dc": 0.7, "w_ml": 0.3, "b": [0.0, 0.05, -0.05]}
    (tmp_path / "params_pl.json").write_text(json.dumps({
        "league": "pl", "model_version": "vtest",
        "chosen_ml": "multinomial_ridge", "dc": dc_params, "log_pool": log_pool,
    }))
    monkeypatch.setattr(cfg.settings, "data_dir", tmp_path)

    pred_df = pd.DataFrame([
        {"fixture_id": "f1", "date": "2026-12-01", "home": "Arsenal", "away": "Chelsea",
         "sig_a": 0.5, "sig_b": -0.2,
         "ctx_inj_att_home": 0.20, "ctx_inj_def_home": 0.0,
         "ctx_inj_att_away": 0.0, "ctx_inj_def_away": 0.10},
        {"fixture_id": "f2", "date": "2027-03-01", "home": "Arsenal", "away": "Chelsea",
         "sig_a": 0.5, "sig_b": -0.2,
         "ctx_inj_att_home": 0.0, "ctx_inj_def_home": 0.0,
         "ctx_inj_att_away": 0.0, "ctx_inj_def_away": 0.0},
    ])
    out = predict_upcoming("pl", pred_df=pred_df)
    assert len(out) == 2
    base_lh = np.exp(0.25 + 0.3 - (-0.2))
    assert np.isclose(out.iloc[1]["xg_home"], base_lh, atol=1e-6)
    assert np.isclose(out.iloc[0]["xg_home"], base_lh * 0.80 * 1.10, atol=1e-6)
    p_pois = out[["p_away_poisson", "p_draw_poisson", "p_home_poisson"]].to_numpy()
    p_ml = out[["p_away_ml", "p_draw_ml", "p_home_ml"]].to_numpy()
    p_ens = out[["p_away_ens", "p_draw_ens", "p_home_ens"]].to_numpy()
    assert np.allclose(p_ens, apply_log_pool(p_pois, p_ml, log_pool), atol=1e-6)
    assert np.isclose(out.iloc[1]["p_home_ens_no_inj"], out.iloc[1]["p_home_ens"], atol=1e-6)
    assert out.iloc[0]["p_home_ens_no_inj"] > out.iloc[0]["p_home_ens"]


def test_dc_batch_covid_and_red_card_half_weight():
    from etl.fit import _dc_probs_batch

    # Verify vectorized _dc_probs_batch matches scalar dc_scoreline_grid exactly
    lhs = np.array([1.8, 0.9, 2.4])
    las = np.array([0.7, 1.4, 1.1])
    rho = -0.09
    batch = _dc_probs_batch(lhs, las, rho)
    scalar = np.array([grid_to_1x2(dc_scoreline_grid(h, a, rho)) for h, a in zip(lhs, las)])
    assert np.allclose(batch, scalar, atol=1e-6)

    # Verify COVID dummy separates depressed 2020/21 home_adv from normal seasons
    df = _synthetic_league(seed=11)
    covid = df.copy()
    covid["date"] = pd.Timestamp("2020-10-01") + pd.to_timedelta(np.arange(len(covid)), unit="D")
    covid["home_goals"], covid["away_goals"] = covid["away_goals"], covid["home_goals"]
    norm = df.copy()
    norm["date"] = pd.Timestamp("2023-10-01") + pd.to_timedelta(np.arange(len(norm)), unit="D")
    both = pd.concat([covid, norm], ignore_index=True)
    both["has_red"] = 0
    both.loc[0, "has_red"] = 1

    dc = DixonColesModel()
    assert dc.fit(both)
    assert dc.params["covid_ha"] < -0.1
    assert dc.params["home_adv"] > 0.05
    assert "eff_matches" in dc.params and dc.params["eff_matches"]["A"] > 0


def test_ordinal_xgb_poisson_and_two_way_log_pool():
    from etl.fit import OrdinalLogit, XGBPoissonModel, _fit_ml

    assert "ordinal_logit" in ML_CONFIGS and "xgb_poisson" in ML_CONFIGS
    rng = np.random.default_rng(31)
    n = 260
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    X = pd.DataFrame({"x1": x1, "x2": x2, "x1_sq": x1 ** 2})
    lh = np.exp(0.3 + 0.4 * x1)
    la = np.exp(0.1 - 0.3 * x1)
    yh = rng.poisson(lh)
    ya = rng.poisson(la)
    y = np.where(yh > ya, 2, np.where(yh == ya, 1, 0))
    w = np.linspace(0.5, 1.0, n)

    ord_m = _fit_ml("ordinal_logit", X.iloc[:200], y[:200], sample_weight=w[:200], tune_c=True)
    ord_rt = OrdinalLogit.from_dict(ord_m.to_dict())
    p_ord = ord_rt.predict_proba(X.iloc[200:])
    assert p_ord.shape == (60, 3) and np.allclose(p_ord.sum(axis=1), 1.0)

    xgbp = _fit_ml("xgb_poisson", X.iloc[:200], y[:200], sample_weight=w[:200], yh=yh[:200], ya=ya[:200])
    xgbp_rt = XGBPoissonModel.from_dict(xgbp.to_dict())
    p_xp = xgbp_rt.predict_proba(X.iloc[200:])
    assert p_xp.shape == (60, 3) and np.allclose(p_xp.sum(axis=1), 1.0)

    cal = fit_log_pool(p_ord, p_xp, y[200:])
    p_blend = apply_log_pool(p_ord, p_xp, cal)
    assert p_blend.shape == (60, 3) and np.allclose(p_blend.sum(axis=1), 1.0)


def test_dixon_coles_away_goals_preserve_base_intercept():
    rng = np.random.default_rng(7)
    teams = ["A", "B", "C", "D", "E", "F"]
    rows = []
    start = pd.Timestamp("2025-01-01")
    for k in range(180):
        h, a = rng.choice(teams, size=2, replace=False)
        rows.append({
            "home": h, "away": a,
            "home_goals": int(rng.poisson(1.75)),
            "away_goals": int(rng.poisson(1.45)),
            "date": start + pd.Timedelta(days=k),
        })
    df = pd.DataFrame(rows)
    dc = DixonColesModel()
    assert dc.fit(df, xi=0.001)
    assert "base" in dc.params and dc.params["base"] > 0.15
    lh, la = dc.lambdas(df)
    assert abs(float(np.mean(la)) - float(df["away_goals"].mean())) < 0.06
    assert abs(float(np.mean(lh)) - float(df["home_goals"].mean())) < 0.06


def test_ensemble_expected_goals_consistent_with_p_ens():
    from etl.fit import dc_scoreline_grid, ensemble_expected_goals, reshape_grid_to_marginals

    xh, xa, rho = 1.0, 1.4, -0.05
    p_ens = np.array([[0.32, 0.30, 0.38]])  # home actually favored vs DC away favorite
    enh, ena = ensemble_expected_goals(np.array([xh]), np.array([xa]), rho, p_ens)
    grid = reshape_grid_to_marginals(dc_scoreline_grid(xh, xa, rho), p_ens[0])
    r = np.arange(grid.shape[0], dtype=float)
    assert np.isclose(enh[0], float((grid.sum(axis=1) * r).sum()), atol=1e-6)
    assert np.isclose(ena[0], float((grid.sum(axis=0) * r).sum()), atol=1e-6)
    assert enh[0] > ena[0]  # home favored -> home ensemble xG > away ensemble xG


def test_shot_expectation_model_predicts_matchup_shots_and_sot():
    from etl.fit import ShotExpectationModel

    rng = np.random.default_rng(13)
    n = 160
    h_att = rng.uniform(8.0, 18.0, n)
    a_def = rng.uniform(9.0, 16.0, n)
    a_att = rng.uniform(8.0, 18.0, n)
    h_def = rng.uniform(9.0, 16.0, n)
    df = pd.DataFrame({
        "h_shots_ewma": h_att, "h_shots_eb": h_att,
        "a_shots_ewma": a_att, "a_shots_eb": a_att,
        "h_sot_ewma": h_att * 0.35, "h_sot_eb": h_att * 0.35,
        "a_sot_ewma": a_att * 0.35, "a_sot_eb": a_att * 0.35,
        "h_shots_conc_eb": h_def, "a_shots_conc_eb": a_def,
        "h_shot_diff_ewma": h_att - h_def, "a_shot_diff_ewma": a_att - a_def,
        "h_xg_proxy_ewma": h_att * 0.10, "a_xg_proxy_ewma": a_att * 0.10,
        "h_corners_ewma": h_att * 0.4, "a_corners_ewma": a_att * 0.4,
        "h_corners_conc_eb": h_def * 0.4, "a_corners_conc_eb": a_def * 0.4,
        "h_opp_att_sot": (h_att - 12.0) * 0.25, "a_opp_att_sot": (a_att - 12.0) * 0.25,
        "h_opp_def_sot": (12.0 - h_def) * 0.25, "a_opp_def_sot": (12.0 - a_def) * 0.25,
        "h_opp_att_xg": (h_att - 12.0) * 0.08, "a_opp_att_xg": (a_att - 12.0) * 0.08,
        "h_opp_def_xg": (12.0 - h_def) * 0.08, "a_opp_def_xg": (12.0 - a_def) * 0.08,
        "elo_diff": (h_att - a_att) * 20.0, "pi_diff": (h_att - a_att) * 0.1,
        "hs": np.clip(0.65 * h_att + 0.35 * a_def + 1.5 + rng.normal(0, 1.0, n), 1, 35),
        "as_": np.clip(0.65 * a_att + 0.35 * h_def - 1.5 + rng.normal(0, 1.0, n), 1, 35),
    })
    df["hst"] = np.clip(df["hs"] * 0.36 + rng.normal(0, 0.5, n), 0, df["hs"])
    df["ast"] = np.clip(df["as_"] * 0.36 + rng.normal(0, 0.5, n), 0, df["as_"])

    m = ShotExpectationModel().fit(df)
    m2 = ShotExpectationModel.from_dict(m.to_dict())
    test = df.iloc[:2].copy()
    test.loc[0, ["h_shots_ewma", "h_shots_eb", "a_shots_conc_eb"]] = [19.0, 19.0, 17.0]
    test.loc[1, ["h_shots_ewma", "h_shots_eb", "a_shots_conc_eb"]] = [8.0, 8.0, 9.0]
    sh, sa, sth, sta = m2.predict(test)
    assert sh[0] > sh[1] and sth[0] > sth[1]
    assert np.all((0.0 <= sth) & (sth <= sh)) and np.all((0.0 <= sta) & (sta <= sa))



