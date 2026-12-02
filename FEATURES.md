# Feature documentation

How every column in `data/features_{league}.csv` is built, what it means,
and how missing values are handled. One strictly causal code path builds
features for training and prediction (`etl.features.build_features`).

Global rule: every feature is lagged (`shift(1)`). A fixture's row only uses
matches played **before** its date (chronologically updated histories,
ratings, and pre-kickoff context). A fixture never sees its own result.

Versioning: `feature_logic_version()` is the sha1 of `etl/features.py`
(first 12 chars). The 8-char prefix names the versioned Parquet snapshot
`data/lake/features/{league}/features_v{VERSION}.parquet`. `etl.fit`
refuses to train on a features CSV built by a different version.

Feature logic: `etl/features.py` (`TeamHistory`, `PiRatings`,
`OnlineOpponentAdjustedRatings`, `build_features`).
Model column selection: `etl.features.feature_columns`.

## Row-level, context, and benchmark columns (excluded from `feature_columns()`)

| Column | Meaning | Mode |
|---|---|---|
| `fixture_id` | Stable id for the fixture | Both |
| `date` | Kickoff date (ISO) | Both |
| `season` | Season the fixture belongs to, e.g. `"2025"` | Both |
| `home`, `away` | Canonical team names | Both |
| `home_goals`, `away_goals` | Final score | Train only |
| `result` | 2 = home win, 1 = draw, 0 = away win | Train only |
| `ctx_games14_home`, `ctx_games14_away` | Matches played in past 14 days (domestic + UCL/UEL/UECL/major domestic cups) | Both |
| `ctx_gk_save_home`, `ctx_gk_save_away` | Lagged GK save % over last 5 lined-up matches | Both |
| `ctx_inj_att_home`, `ctx_inj_def_home`, `ctx_inj_att_away`, `ctx_inj_def_away` | Live attacking/defensive injury drag factors used to scale Dixon-Coles expected goals (`0.0` in train; horizon-gated in predict: `1.0` within 7d, linear taper `(22-h)/15` over 8-21d, `0.0` beyond 21d, excluding players with `expected_return < kickoff`) | Both |
| `ctx_key_abs_home`, `ctx_key_abs_away` | Regular-starter out count (horizon-gated `<= 21` days and `expected_return >= kickoff`) | Both |
| `ctx_real_xg_home`, `ctx_real_xg_away` | Raw bookmaker/provider expected goals (`HxG`/`AxG`) logged for diagnostics only (never mixed into `xg_proxy` EWMA) | Train only |
| `has_red` | Binary indicator (`1` if either side received a red card) used to weight Dixon-Coles fitting (`0.5x` down-weight) | Train only |
| `bench_odds_p_home`, `bench_odds_p_draw`, `bench_odds_p_away` | Shin de-vigged sharp closing odds (`BFECH -> PSCH -> AvgCH -> B365CH -> B365H`, per Štrumbelj 2014) for external walk-forward benchmarking only, never fed to ML | Both (`1/3` when unavailable) |
| `bench_odds_available` | `1` when closing/opening benchmark odds were matched (`+-1d` UTC fallback), else `0` | Both |

## Model features (`feature_columns(df)`, 136 features in 12 PAM groups)

### 1. Short form (`form`, per team `h_` / `a_`)

Isolated 5-match recent form so `pam_select` can prune noisy short streaks
independently of structural strength.

| Feature | Definition | Cold start (MD1) |
|---|---|---|
| `w5`, `d5`, `l5` | Wins, draws, losses over last 5 matches | `0.0` |
| `gf5`, `ga5` | Goals for / against over last 5 matches | `0.0` |
| `ppg_l5` | Points per game over last 5 matches | Causal league PPG prior |
| `gf_pg_l5`, `ga_pg_l5` | Goals for / against per game over last 5 matches | Causal league GF/GA prior |
| `momentum` | `ppg_l5 - ppg_eb` | `0.0` |

### 2. Season Empirical-Bayes & Cross-Season EWMA (`season_ewma`, per team `h_` / `a_`)

Replaces unbounded multi-year averages with season-bounded Empirical-Bayes
shrunk rates (`(K * prior + season_sum) / (K + n_season)` with `K = 6` toward
the team's shrunk prior-season mean or causal league mean) plus cross-season
EWMA (`half-life = 15` matches, `alpha = 1 - 0.5^(1/15)`).

| Feature | Definition |
|---|---|
| `ppg_eb` | EB-shrunk season-to-date points per game |
| `gf_eb`, `ga_eb` | EB-shrunk season-to-date goals for / against per game |
| `cs_rate_eb`, `fts_rate_eb` | EB-shrunk clean-sheet and failed-to-score rates |
| `gf_ewma`, `ga_ewma` | Cross-season EWMA goals for / against (`HL=15`) |
| `xg_proxy_eb`, `xg_proxy_ewma`, `xga_proxy_eb`, `xga_proxy_ewma` | EB-shrunk season and cross-season EWMA of causal `xg_proxy` / `xga_proxy` (`CausalXGCalibrator` online Ridge predicting goals from `[1, sot, off_target_shots, corners, is_home]`, keeping scale consistent across 2015-2026) |
| `fin_resid_ewma`, `def_resid_ewma` | Cross-season EWMA (`HL=15`) of finishing residual (`gf - xg_proxy`) and defensive residual (`xga_proxy - ga`) |

### 3. Opponent-adjusted attack & defense (`opp_adjusted`, per team `h_` / `a_`)

Strictly causal `shift(1)` online residual ratings (`OnlineOpponentAdjustedRatings`)
updated after each finished match relative to causal venue-specific league
baselines, with `0.75` inter-season persistence (`0.5x` update weight on red-card
matches). Higher `opp_def_*` indicates stronger defense (fewer goals / SoT / xG
conceded than expected).

| Feature | Definition |
|---|---|
| `opp_att_goals`, `opp_def_goals` | Online opponent-adjusted goal attack and defense (`lr=0.06`) |
| `opp_att_sot`, `opp_def_sot` | Online opponent-adjusted SoT attack and defense (`lr=0.08`) |
| `opp_att_xg`, `opp_def_xg` | Online opponent-adjusted causal xG-proxy attack and defense (`lr=0.08`) |

### 4. Shots, corners & Wheatcroft GAP (`shots_corners_gap`, per team `h_` / `a_`)

Corner counts (`hc`/`ac`) and real xG (`hxg`/`axg`) are loaded from
`fixtures_{league}.csv` with automatic fallback to raw `data/raw/csv_{league}_{season}.csv`
(`HC`/`AC`/`HxG`/`AxG`).

| Feature | Definition |
|---|---|
| `shots_eb`, `shots_conc_eb`, `sot_eb`, `shot_diff_eb` | EB-shrunk season-to-date shots, shots conceded, SoT, and shot diff (`K=6`) |
| `corners_eb`, `corners_conc_eb`, `corner_diff_eb` | EB-shrunk season-to-date corners, corners conceded, and corner diff (`K=6`) |
| `shots_ewma`, `sot_ewma`, `corners_ewma`, `shot_diff_ewma`, `corner_diff_ewma` | Cross-season EWMA (`HL=15`) for shots, SoT, corners, shot diff, and corner diff |
| `gap_att_corners`, `gap_def_corners` | Wheatcroft (2020/2021) online GAP corner attack and defense ratings (`lr=0.08`) |

### 5. Elo & Pi-ratings (`elo_pi`)

| Feature | Definition |
|---|---|
| `h_elo`, `a_elo`, `elo_diff` | ClubElo-style rating (`k=20`, `+100` home bonus, `sqrt(margin)` weighting). Season 1 starts at `1500.0`; at each new season returning clubs mean-revert (`0.75 * elo + 0.25 * 1500.0`) and newly promoted clubs start at `1400.0`. |
| `pi_home`, `pi_away`, `pi_diff` | Constantinou & Fenton (2013) dynamic Pi-ratings (`c=3.0`, `lambda=0.035`, `gamma=0.70`, `0.5x` weight on red-card matches): home team's home Pi-rating, away team's away Pi-rating, and `pi_home - pi_away`. |

### 6. Venue splits (`venue`, per team `h_` / `a_`)

| Feature | Definition |
|---|---|
| `home_ppg_eb`, `away_ppg_eb` | EB-shrunk (`K=6`) season-to-date home and away PPG |
| `home_gf_eb`, `home_ga_eb`, `away_gf_eb`, `away_ga_eb` | EB-shrunk (`K=6`) season-to-date home/away goals for & against |

### 7. Discipline (`discipline`, per team `h_` / `a_`)

| Feature | Definition |
|---|---|
| `fouls_eb`, `cards_eb` | EB-shrunk (`K=6`) season-to-date fouls and cards (`yellow + 2*red`) per game |

### 8. Head-to-head (`h2h`)

Includes finished domestic fixtures (2015/16+) plus finished UCL/UEL meetings
between domestic rivals strictly before `date`.

| Feature | Definition | Null handling |
|---|---|---|
| `h2h_edge` | Home team's all-time points share `(W + 0.5*D) / N` | `0.5` |
| `h2h_recent_edge` | Points share over last 5 meetings | `0.5` |
| `h2h_venue_edge` | Points share at this home venue | Falls back to `h2h_edge` / `0.5` |
| `h2h_meetings` | Prior meetings count (capped at 20) | `0.0` |

### 9. Travel and rest (`rest_travel`)

| Feature | Definition | Null handling |
|---|---|---|
| `h_travel_km`, `a_travel_km` | `0.0` for home; Haversine km between `CITY_COORDS` for away | `0.0` |
| `h_rest_days`, `a_rest_days` | Days since prior domestic, UCL/UEL/UECL, or major domestic cup match (`>30d -> 14d`, capped at 21) | `7` |
| `rest_diff` | `h_rest_days - a_rest_days` | `0` |

### 10. European congestion & strength (`european`, per team `h_` / `a_`)

| Feature | Definition | Null handling |
|---|---|---|
| `euro_days_since` | Days since last UCL/UEL fixture, capped at `90` | `90` |
| `euro_recency` | Bounded recency `exp(-raw_gap / 7)` (`0.0` if `raw_gap > 90` or none) | `0.0` |
| `euro_midweek` | `1` when last UCL/UEL fixture was within 4 days, else `0` | `0` |
| `next_euro_days`, `next_euro_soon` | Days to next upcoming UCL/UEL match (capped at `14`) and `<= 4d` flag capturing pre-midweek rotation risk | `14` / `0` |
| `euro_ppg` | Points per game in UCL/UEL this season (from July 1) | `1.0` |
| `euro_gd` | Goal difference in UCL/UEL this season | `0` |

### 11. Squad form (`squad`, per team `h_` / `a_`)

| Feature | Definition | Null handling |
|---|---|---|
| `squad_top3_ga_l5` | Goals + assists of each club's top-3 contributors over the last 5 lined-up matches (`lineups_{league}.parquet`, 2023+) | Causal expanding mean in train / observed mean in predict, falling back to `6.5` (prevents pre-2023 era proxy) |
| `squad_avail` | Binary indicator (`1` if prior lineup history was available, else `0`) | `0` |

### 12. Late-season stakes (`stakes`)

| Feature | Definition | Null handling |
|---|---|---|
| `h_stakes`, `a_stakes`, `stakes_diff` | Chronological late-season proximity to 1st, 4th, or relegation zone after `>= 20` GP: `(gp / total_rounds) * max(0, 1 - min_dist / 9)`, plus `h_stakes - a_stakes` | `0.0` |

## Global cold-start & null handling

Because `OnlineLeagueStats` initializes Empirical-Bayes rates, cross-season
EWMA states, and Matchday-1 short-form rates directly from the same causal
league priors in both `train` and `predict` modes, cold-start teams on Matchday 1
receive matching neutral league-average priors without `0.0` train/serve
discontinuity or future lookahead. Any remaining `NaN` in `squad_top3_ga_l5`
uses a causal expanding mean (train) or finished-history observed mean (predict)
with a `6.5` domain fallback.
