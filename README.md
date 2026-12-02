# Goal Difference

Every matchday I rebuild a matchday analysis site for Europe's top 5 leagues:
Premier League, LaLiga, Bundesliga, Serie A, Ligue 1. Title odds, fixture
previews, team dashboards, player form. Two models per league (Dixon-Coles Poisson and
ordinal logistic regression), a 10,000-run Monte Carlo season simulation, and a
track record page that keeps me honest by scoring every model against a
naive baseline and implied odds.

**Live site:** https://nepalanurag.github.io/goal-difference/

## Key results

Walk-forward scores (lower is better for log-loss and Brier), calibration v2026-12-02, refit 2026-12-02:

| League | Ensemble log-loss | Ensemble Brier | Ensemble acc. | ML log-loss | Poisson log-loss | Naive baseline log-loss | Implied odds log-loss |
|---|---|---|---|---|---|---|---|
| Premier League | 0.9720 | 0.578 | 53.7% | 0.9730 | 0.9919 | 1.0675 | 0.9539 |
| LaLiga | 0.9880 | 0.589 | 52.5% | 0.9869 | 0.9995 | 1.0695 | 0.9675 |
| Bundesliga | 0.9967 | 0.595 | 51.4% | 1.0002 | 1.0138 | 1.0734 | 0.9764 |
| Serie A | 0.9709 | 0.577 | 54.4% | 0.9664 | 0.9908 | 1.0809 | 0.9477 |
| Ligue 1 | 0.9996 | 0.597 | 51.2% | 1.0009 | 1.0156 | 1.0742 | 0.9795 |

The ensemble beats the naive baseline in all five leagues on all three metrics (log-loss, Brier, accuracy). The ML model is ordinal logistic regression, which won the per-league walk-forward comparison in all five leagues. Honest note: implied odds still beat the ensemble in all five leagues on all three metrics — the market is still ahead of the model, and the track record page shows that instead of hiding it. Full per-model numbers live in `data/params_*.json` (`walkforward`).

Every prediction goes into a per-league ledger and gets scored as results
come in. The ledger is still young, so the long-run scored numbers are
still accumulating on the live track record page (log-loss trends,
calibration, and a model-decay watch).

## How to run

```bash
python3 -m venv .venv && .venv/bin/pip install -r etl/requirements.txt
.venv/bin/python -m etl.extract      # pull fixtures (api-football key or CSVs)
.venv/bin/python -m etl.validate    # contract checks, quarantines bad rows
.venv/bin/python -m etl.features    # build lagged features
.venv/bin/python -m etl.fit         # fit Poisson + ML per league
.venv/bin/python -m etl.simulate    # season simulations
.venv/bin/python -m etl.build_site  # render docs/ (GitHub Pages)
.venv/bin/python -m pytest tests/ -q  # test suite
```

Or `dvc repro` for the extract -> validate -> features stages. Every CLI has
`--help` and fails loudly with a clear error. Logs are structured JSON on
stdout.

A GitHub Action refreshes daily at 06:00 America/Los_Angeles. The refresh is
hash-gated on finished fixtures, so it effectively runs once per matchday.
CI needs one repo secret: `API_FOOTBALL_KEY` (European fixture accumulation,
~9 requests/day). Everything else is keyless.

## How the models work

- Dixon-Coles Poisson goal regressions on shift(1)-lagged team features (no
  leakage), converted to 1X2 through a scoreline matrix.
- Ordinal logistic regression on the same features; it won the per-league
  walk-forward log-loss comparison in all five leagues under calibration
  v2026-12-02 (XGBoost / LightGBM variants are evaluated too — see
  `walkforward` in `data/params_*.json`).
- The headline probability is a log-pool of the Poisson and ML models, with
  weights fit per league.
- Features (logic `8c5ab17517f1`): Elo and PI ratings, opponent-adjusted
  attack/defence, and shots/corners form, all shift(1)-lagged.
- Calibration v2026-12-02; top-scorer probabilities in
  `data/scorer_probs.csv`.
- Every refresh refits on the full history with exponential recency weighting
  (half-life 180 days).

AI is the extra layer only: the weekly performance memo and feature ideas.
It never makes the predictions.

## Data sources (all free)

| League | 2023/24-2024/25 | 2025/26 | Live 2026/27 |
|---|---|---|---|
| Premier League | api-football | CSV | FPL API |
| LaLiga | api-football | CSV | CSV |
| Bundesliga | api-football | CSV | CSV |
| Serie A | api-football | CSV | CSV |
| Ligue 1 | api-football | CSV | CSV |

- **api-football** (free tier, 100 req/day): historical fixtures + 2024/25
  topscorers. Key via `API_FOOTBALL_KEY` env var. Never hardcoded, never logged.
- **football-data.co.uk CSVs**: fallback for history, only source for
  2025/26, live source for all leagues (updated ~a day after matches).
- **FPL API** (fantasy.premierleague.com/api/, no key): live PL fixtures,
  player form, injuries, suspensions. Unofficial, no SLA, stable for years.
- **Official league JSON backends** (no key, the leagues' own website feeds):
  LaLiga (apim.laliga.com), Bundesliga (public Firebase), Serie A
  (api-sdp.legaseriea.it), Ligue 1 (ma-api.ligue1.fr). Validated, cached raw,
  never hard-fail; each league degrades to the labeled topscorers fallback.
- **European congestion**: api-football fixtures for leagues 2, 3, 848
  accumulated into `data/european_fixtures.jsonl`.

football-data.org is not used (no free tier). Nothing paid anywhere.

## Honest limits

- Probabilities are model outputs, not betting advice.
- CSV live data lags ~a day; FPL (PL) is same-day.
- FPL and the league backends are unofficial feeds.
- Team news outside the PL is absence detection from lineups, labeled
  "reason unconfirmed" — never called an injury.
- Shot stats are shot-based, never true xG.

## Layout

```
etl/            pipeline modules + requirements.txt (data contracts inside)
tests/          pytest suite (real assertions, fixtures)
data/           generated artifacts (fixtures, features, params, odds, ledgers)
docs/           generated static site (GitHub Pages)
.github/workflows/  ci.yml (tests) + refresh.yml (daily)
dvc.yaml        extract -> validate -> features stages
Dockerfile      pinned Python 3.12 runtime
```
