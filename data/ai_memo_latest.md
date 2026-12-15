# Weekly AI forecast memo (2026-12-15)

> AI-generated. All numbers below come from the fitted models and
> real fixture results; nothing here was invented by the AI.

## 1. Walk-forward log-loss (fitted models)

| league | model version | poisson | ML (chosen) | ensemble | baseline |
| --- | --- | --- | --- | --- | --- |
| pl | v2026-12-15 | 0.9882 | 0.9730 (ordinal_logit) | 0.9723 | 1.0679 |
| laliga | v2026-12-15 | 1.0013 | 0.9883 (ordinal_logit) | 0.9885 | 1.0694 |
| bundesliga | v2026-12-15 | 1.0058 | 1.0016 (ordinal_logit) | 0.9964 | 1.0733 |
| seriea | v2026-12-15 | 0.9833 | 0.9665 (ordinal_logit) | 0.9678 | 1.0807 |
| ligue1 | v2026-12-15 | 1.0135 | 1.0022 (ordinal_logit) | 1.0006 | 1.0743 |

## 2. Ledger scoring this run

| league | newly scored | logloss poisson | logloss ML | logloss ensemble |
| --- | --- | --- | --- | --- |
| pl | 1 | 0.7225 | 1.4565 | 1.1590 |
| laliga | 1 | 1.2501 | 1.2032 | 1.2173 |
| bundesliga | 0 | n/a | n/a | n/a |
| seriea | 2 | 1.2374 | 1.5454 | 1.4646 |
| ligue1 | 0 | n/a | n/a | n/a |

## 3. Calibration (all scored fixtures)

### pl
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 26 | 0.371 | 0.385 |
| 0.4-0.5 | 31 | 0.449 | 0.548 |
| 0.5-0.6 | 24 | 0.558 | 0.458 |
| 0.6-0.7 | 11 | 0.652 | 0.364 |
| 0.7-0.8 | 6 | 0.749 | 0.500 |
| 0.8-0.9 | 2 | 0.824 | 0.500 |

### laliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 15 | 0.381 | 0.133 |
| 0.4-0.5 | 35 | 0.453 | 0.457 |
| 0.5-0.6 | 15 | 0.543 | 0.600 |
| 0.6-0.7 | 14 | 0.634 | 0.571 |
| 0.7-0.8 | 8 | 0.766 | 0.625 |
| 0.8-0.9 | 6 | 0.849 | 0.833 |

### bundesliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 11 | 0.386 | 0.182 |
| 0.4-0.5 | 33 | 0.453 | 0.394 |
| 0.5-0.6 | 17 | 0.545 | 0.471 |
| 0.6-0.7 | 14 | 0.636 | 0.500 |
| 0.7-0.8 | 4 | 0.738 | 0.750 |
| 0.8-0.9 | 2 | 0.821 | 0.500 |

### seriea
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 14 | 0.382 | 0.357 |
| 0.4-0.5 | 29 | 0.449 | 0.414 |
| 0.5-0.6 | 26 | 0.559 | 0.615 |
| 0.6-0.7 | 17 | 0.629 | 0.765 |
| 0.7-0.8 | 13 | 0.734 | 0.769 |
| 0.8-0.9 | 1 | 0.842 | 0.000 |

### ligue1
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 9 | 0.376 | 0.222 |
| 0.4-0.5 | 25 | 0.452 | 0.520 |
| 0.5-0.6 | 21 | 0.550 | 0.333 |
| 0.6-0.7 | 17 | 0.657 | 0.765 |
| 0.7-0.8 | 9 | 0.727 | 0.889 |

## 4. Model-decay watch (cohort-isolated & market-relative)

Evaluates the active model_version cohort (or rolling last 50 matches) against walk-forward ensemble log-loss and closing Shin market odds. Flagged when delta > +0.05 without market explanation.

- pl [rolling_last_50, n=50]: ledger 1.0908 vs walk-forward 0.9723 (delta +0.1185, vs market -0.0156 (n=50)) : ok.
- laliga [rolling_last_50, n=50]: ledger 1.0067 vs walk-forward 0.9885 (delta +0.0182, vs market +0.0509 (n=49)) : DECAY FLAG.
- bundesliga [rolling_last_50, n=50]: ledger 1.0600 vs walk-forward 0.9964 (delta +0.0636, vs market +0.1100 (n=50)) : DECAY FLAG.
- seriea [rolling_last_50, n=50]: ledger 1.0116 vs walk-forward 0.9678 (delta +0.0438, vs market +0.0270 (n=50)) : ok.
- ligue1 [rolling_last_50, n=50]: ledger 1.0239 vs walk-forward 1.0006 (delta +0.0233, vs market +0.0338 (n=50)) : ok.

One or more leagues are flagged. The weekly memo should investigate before the next refresh: check for distribution shift (new season, promoted teams) or stale features.

---
_Produced by etl.ai_forecaster: AI as the extra layer over the fitted statistical and ML models._