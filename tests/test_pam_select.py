"""Tests for etl.pam_select: group mapping, decoy logic, pi threshold."""
from __future__ import annotations

import numpy as np
import pandas as pd

from etl.pam_select import (
    GROUP_ORDER,
    assign_group,
    decoy_copy,
    feature_groups,
    group_beats_decoys,
    jaccard,
    run_pam,
    select_groups,
    selection_frequencies,
)


def _expected_new_feature_cols() -> list[str]:
    """Exact 136 odds-free features emitted by etl.features."""
    sided = [
        # form (9 * 2 = 18)
        "w5", "d5", "l5", "ppg_l5", "gf5", "ga5", "gf_pg_l5", "ga_pg_l5", "momentum",
        # season_ewma (13 * 2 = 26)
        "ppg_eb", "gf_eb", "ga_eb", "cs_rate_eb", "fts_rate_eb",
        "gf_ewma", "ga_ewma", "xg_proxy_eb", "xg_proxy_ewma",
        "xga_proxy_eb", "xga_proxy_ewma", "fin_resid_ewma", "def_resid_ewma",
        # opp_adjusted (6 * 2 = 12)
        "opp_att_goals", "opp_def_goals", "opp_att_sot", "opp_def_sot",
        "opp_att_xg", "opp_def_xg",
        # shots_corners_gap (14 * 2 = 28)
        "shots_eb", "shots_conc_eb", "sot_eb", "shot_diff_eb",
        "corners_eb", "corners_conc_eb", "corner_diff_eb",
        "shots_ewma", "sot_ewma", "corners_ewma",
        "shot_diff_ewma", "corner_diff_ewma",
        "gap_att_corners", "gap_def_corners",
        # elo_pi sided (2)
        "elo",
        # venue (6 * 2 = 12)
        "home_ppg_eb", "away_ppg_eb", "home_gf_eb", "home_ga_eb", "away_gf_eb", "away_ga_eb",
        # discipline (2 * 2 = 4)
        "fouls_eb", "cards_eb",
        # rest_travel sided (2 * 2 = 4)
        "rest_days", "travel_km",
        # european (7 * 2 = 14)
        "euro_days_since", "euro_midweek", "euro_recency",
        "next_euro_days", "next_euro_soon", "euro_ppg", "euro_gd",
        # squad (2 * 2 = 4)
        "squad_top3_ga_l5", "squad_avail",
        # stakes sided (1 * 2 = 2)
        "stakes",
    ]
    exact = [
        "elo_diff", "pi_home", "pi_away", "pi_diff",
        "h2h_edge", "h2h_recent_edge", "h2h_venue_edge", "h2h_meetings",
        "rest_diff", "stakes_diff",
    ]
    return [f"{p}{c}" for c in sided for p in ("h_", "a_")] + exact


def test_assign_group_covers_every_real_feature():
    cols = _expected_new_feature_cols()
    assert len(cols) == 136
    groups = feature_groups(cols)
    assert set(groups) == set(GROUP_ORDER)
    flat = [c for cs in groups.values() for c in cs]
    assert sorted(flat) == sorted(cols)  # no column dropped or doubled

    # Verify against live build_features output schema (even when disk CSV is older)
    from etl.features import build_features, feature_columns
    df_live, _ = build_features("pl", mode="train")
    live_cols = feature_columns(df_live)
    live_groups = feature_groups(live_cols)
    assert sorted(c for cs in live_groups.values() for c in cs) == sorted(live_cols)


def test_assign_group_spot_checks():
    assert assign_group("h_w5") == "form"
    assert assign_group("a_momentum") == "form"
    assert assign_group("h_gf_pg_l5") == "form"
    assert assign_group("a_ppg_eb") == "season_ewma"
    assert assign_group("h_xg_proxy_ewma") == "season_ewma"
    assert assign_group("h_opp_att_goals") == "opp_adjusted"
    assert assign_group("a_opp_def_sot") == "opp_adjusted"
    assert assign_group("h_home_ppg_eb") == "venue"
    assert assign_group("a_away_ga_eb") == "venue"
    assert assign_group("a_shot_diff_eb") == "shots_corners_gap"
    assert assign_group("h_corners_ewma") == "shots_corners_gap"
    assert assign_group("h_gap_att_corners") == "shots_corners_gap"
    assert assign_group("h_cards_eb") == "discipline"
    assert assign_group("h2h_edge") == "h2h"
    assert assign_group("a_travel_km") == "rest_travel"
    assert assign_group("rest_diff") == "rest_travel"
    assert assign_group("h_euro_midweek") == "european"
    assert assign_group("a_euro_recency") == "european"
    assert assign_group("h_squad_top3_ga_l5") == "squad"
    assert assign_group("a_squad_avail") == "squad"
    assert assign_group("h_elo") == "elo_pi"
    assert assign_group("elo_diff") == "elo_pi"
    assert assign_group("pi_home") == "elo_pi"
    assert assign_group("pi_away") == "elo_pi"
    assert assign_group("pi_diff") == "elo_pi"
    assert assign_group("h_opp_att_xg") == "opp_adjusted"
    assert assign_group("a_fin_resid_ewma") == "season_ewma"
    assert assign_group("h_next_euro_days") == "european"
    assert assign_group("h_stakes") == "stakes"
    assert assign_group("stakes_diff") == "stakes"


def test_decoy_is_row_permutation():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4))
    D = decoy_copy(X, rng)
    assert D.shape == X.shape
    for j in range(X.shape[1]):
        assert sorted(D[:, j]) == sorted(X[:, j])  # same values
    assert not np.array_equal(D, X)  # overwhelmingly likely reordered


def test_group_beats_decoys_strict():
    # Mean gain per feature: (3.0 + 1.0) / 2 = 2.0 beats decoys with mean 1.5
    gains = {"g_a": 3.0, "g_b": 1.0, "d1": 1.5, "d2": 1.5}
    assert group_beats_decoys(gains, ["g_a", "g_b"], [["d1"], ["d2"]])
    # Equal mean tie goes to the decoy (eliminates cardinality bias: 2.0 == 2.0 -> False)
    assert not group_beats_decoys({"g_a": 3.0, "g_b": 1.0, "d1": 2.0}, ["g_a", "g_b"], [["d1"]])
    assert not group_beats_decoys({"g": 2.0, "d": 2.0}, ["g"], [["d"]])
    assert not group_beats_decoys({"g": 1.0, "d": 2.0}, ["g"], [["d"]])


def test_select_groups_pi_threshold():
    freqs = {"elo_pi": 0.9, "season_ewma": 0.6, "form": 0.59, "venue": 0.0}
    sel = select_groups(freqs, pi=0.6)
    assert "elo_pi" in sel and "season_ewma" in sel
    assert "form" not in sel and "venue" not in sel


def test_jaccard():
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3
    assert jaccard(set(), set()) == 1.0
    assert jaccard({"a"}, set()) == 0.0
    assert jaccard(["a", "b"], ["a", "b"]) == 1.0


def _synthetic_pam_df(seed: int = 3) -> tuple[pd.DataFrame, list[str]]:
    """One informative group (elo_pi) plus noise; 3-class outcome."""
    rng = np.random.default_rng(seed)
    n = 400
    cols = ["h_elo", "a_elo", "elo_diff",
            "h_w5", "a_w5", "h_shots_eb", "a_shots_eb"]
    X = rng.normal(size=(n, len(cols)))
    edge = (X[:, 0] - X[:, 1]) * 2.0
    logits = np.stack([-edge, np.zeros(n), edge], axis=1)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=p) for p in probs])
    df = pd.DataFrame(X, columns=cols)
    df["result"] = y
    return df, cols


def test_selection_frequencies_finds_signal_group():
    df, cols = _synthetic_pam_df()
    groups = feature_groups(cols)
    assert set(groups) == {"elo_pi", "form", "shots_corners_gap"}
    freqs = selection_frequencies(df, cols, groups, K=2, B=6, seed=11)
    assert freqs["elo_pi"] >= 0.6  # real signal beats noise decoys
    sel = select_groups(freqs, pi=0.6)
    assert "elo_pi" in sel


def test_run_pam_output_shape():
    df, cols = _synthetic_pam_df()
    res = run_pam(df, cols, K=2, B=4, pi=0.6, seed=11, stability=False)
    assert res["jaccard_stability"] is None
    assert set(res["selection_frequency"]) == {"elo_pi", "form", "shots_corners_gap"}
    assert all(0.0 <= f <= 1.0 for f in res["selection_frequency"].values())
    assert set(res["selected_features"]) <= set(cols)
    for g in res["selected_groups"]:
        assert res["selection_frequency"][g] >= 0.6


def test_run_pam_stability_halves():
    df, cols = _synthetic_pam_df()
    res = run_pam(df, cols, K=2, B=4, pi=0.6, seed=11, stability=True)
    assert res["jaccard_stability"] is not None
    assert 0.0 <= res["jaccard_stability"] <= 1.0
    assert set(res["stability_halves"]) == {"first", "second"}


def test_run_pam_stability_halves_rescaled_weights():
    """Severe recency decay must not starve the chronological first half."""
    df, cols = _synthetic_pam_df(seed=9)
    n = len(df)
    # First half gets total weight ~0.04 (< min_child_weight=20 if unnormalized).
    df["sample_weight"] = np.concatenate([
        np.full(n // 2, 1e-4),
        np.linspace(0.05, 1.0, n - n // 2),
    ])
    res = run_pam(df, cols, K=2, B=5, pi=0.6, seed=11, stability=True)
    assert "elo_pi" in res["stability_halves"]["first"]
    assert "elo_pi" in res["stability_halves"]["second"]
    assert res["jaccard_stability"] > 0.0


def test_selection_frequencies_multinomial_ridge():
    df, cols = _synthetic_pam_df(seed=5)
    groups = feature_groups(cols)
    freqs = selection_frequencies(df, cols, groups, K=2, B=4, seed=7,
                                  importance_model="multinomial_ridge")
    assert freqs["elo_pi"] >= 0.75
