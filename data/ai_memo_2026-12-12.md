# Weekly AI forecast memo (2026-12-12)

> AI-generated. All numbers below come from the fitted models and
> real fixture results; nothing here was invented by the AI.

## 1. Walk-forward log-loss (fitted models)

| league | model version | poisson | ML (chosen) | ensemble | baseline |
| --- | --- | --- | --- | --- | --- |
| pl | v2026-12-12 | 0.9882 | 0.9730 (ordinal_logit) | 0.9723 | 1.0679 |
| laliga | v2026-12-12 | 1.0013 | 0.9883 (ordinal_logit) | 0.9885 | 1.0694 |
| bundesliga | v2026-12-12 | 1.0058 | 1.0016 (ordinal_logit) | 0.9964 | 1.0733 |
| seriea | v2026-12-12 | 0.9833 | 0.9665 (ordinal_logit) | 0.9678 | 1.0807 |
| ligue1 | v2026-12-12 | 1.0135 | 1.0022 (ordinal_logit) | 1.0006 | 1.0743 |

## 2. Ledger scoring this run

| league | newly scored | logloss poisson | logloss ML | logloss ensemble |
| --- | --- | --- | --- | --- |
| pl | 0 | n/a | n/a | n/a |
| laliga | 2 | 1.1425 | 1.2493 | 1.2050 |
| bundesliga | 1 | 1.5305 | 1.5159 | 1.5076 |
| seriea | 1 | 0.8199 | 1.1668 | 1.0318 |
| ligue1 | 1 | 1.2545 | 1.3604 | 1.3239 |

## 3. Calibration (all scored fixtures)

### pl
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 23 | 0.371 | 0.435 |
| 0.4-0.5 | 28 | 0.448 | 0.536 |
| 0.5-0.6 | 20 | 0.560 | 0.450 |
| 0.6-0.7 | 11 | 0.652 | 0.364 |
| 0.7-0.8 | 6 | 0.749 | 0.500 |
| 0.8-0.9 | 2 | 0.824 | 0.500 |

### laliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 13 | 0.380 | 0.154 |
| 0.4-0.5 | 34 | 0.454 | 0.471 |
| 0.5-0.6 | 13 | 0.541 | 0.538 |
| 0.6-0.7 | 12 | 0.631 | 0.667 |
| 0.7-0.8 | 7 | 0.762 | 0.571 |
| 0.8-0.9 | 5 | 0.849 | 0.800 |

### bundesliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 10 | 0.386 | 0.200 |
| 0.4-0.5 | 29 | 0.454 | 0.414 |
| 0.5-0.6 | 16 | 0.543 | 0.500 |
| 0.6-0.7 | 12 | 0.638 | 0.417 |
| 0.7-0.8 | 4 | 0.738 | 0.750 |
| 0.8-0.9 | 2 | 0.821 | 0.500 |

### seriea
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 13 | 0.381 | 0.385 |
| 0.4-0.5 | 25 | 0.450 | 0.480 |
| 0.5-0.6 | 24 | 0.557 | 0.583 |
| 0.6-0.7 | 17 | 0.629 | 0.765 |
| 0.7-0.8 | 12 | 0.732 | 0.833 |

### ligue1
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 7 | 0.375 | 0.143 |
| 0.4-0.5 | 21 | 0.453 | 0.571 |
| 0.5-0.6 | 20 | 0.551 | 0.350 |
| 0.6-0.7 | 16 | 0.656 | 0.750 |
| 0.7-0.8 | 9 | 0.727 | 0.889 |

## 4. Model-decay watch (cohort-isolated & market-relative)

Evaluates the active model_version cohort (or rolling last 50 matches) against walk-forward ensemble log-loss and closing Shin market odds. Flagged when delta > +0.05 without market explanation.

- pl [rolling_last_50, n=50]: ledger 1.0938 vs walk-forward 0.9723 (delta +0.1215, vs market +0.0063 (n=50)) : ok.
- laliga [rolling_last_50, n=50]: ledger 1.0438 vs walk-forward 0.9885 (delta +0.0553, vs market +0.0804 (n=48)) : DECAY FLAG.
- bundesliga [rolling_last_50, n=50]: ledger 1.0581 vs walk-forward 0.9964 (delta +0.0617, vs market +0.1230 (n=49)) : DECAY FLAG.
- seriea [rolling_last_50, n=50]: ledger 0.9420 vs walk-forward 0.9678 (delta -0.0257, vs market +0.0288 (n=49)) : ok.
- ligue1 [rolling_last_50, n=50]: ledger 0.9865 vs walk-forward 1.0006 (delta -0.0140, vs market +0.0279 (n=49)) : ok.

One or more leagues are flagged. The weekly memo should investigate before the next refresh: check for distribution shift (new season, promoted teams) or stale features.

---
_Produced by etl.ai_forecaster: AI as the extra layer over the fitted statistical and ML models._