# Weekly AI forecast memo (2026-12-13)

> AI-generated. All numbers below come from the fitted models and
> real fixture results; nothing here was invented by the AI.

## 1. Walk-forward log-loss (fitted models)

| league | model version | poisson | ML (chosen) | ensemble | baseline |
| --- | --- | --- | --- | --- | --- |
| pl | v2026-12-13 | 0.9882 | 0.9730 (ordinal_logit) | 0.9723 | 1.0679 |
| laliga | v2026-12-13 | 1.0013 | 0.9883 (ordinal_logit) | 0.9885 | 1.0694 |
| bundesliga | v2026-12-13 | 1.0058 | 1.0016 (ordinal_logit) | 0.9964 | 1.0733 |
| seriea | v2026-12-13 | 0.9833 | 0.9665 (ordinal_logit) | 0.9678 | 1.0807 |
| ligue1 | v2026-12-13 | 1.0135 | 1.0022 (ordinal_logit) | 1.0006 | 1.0743 |

## 2. Ledger scoring this run

| league | newly scored | logloss poisson | logloss ML | logloss ensemble |
| --- | --- | --- | --- | --- |
| pl | 4 | 1.1102 | 1.1599 | 1.1349 |
| laliga | 4 | 0.9680 | 0.8572 | 0.8891 |
| bundesliga | 5 | 1.0111 | 0.9179 | 0.9597 |
| seriea | 3 | 0.9318 | 1.0708 | 1.0145 |
| ligue1 | 5 | 1.1496 | 0.9603 | 1.0286 |

## 3. Calibration (all scored fixtures)

### pl
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 24 | 0.370 | 0.417 |
| 0.4-0.5 | 29 | 0.449 | 0.552 |
| 0.5-0.6 | 22 | 0.560 | 0.409 |
| 0.6-0.7 | 11 | 0.652 | 0.364 |
| 0.7-0.8 | 6 | 0.749 | 0.500 |
| 0.8-0.9 | 2 | 0.824 | 0.500 |

### laliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 14 | 0.381 | 0.143 |
| 0.4-0.5 | 34 | 0.454 | 0.471 |
| 0.5-0.6 | 14 | 0.542 | 0.571 |
| 0.6-0.7 | 13 | 0.631 | 0.615 |
| 0.7-0.8 | 7 | 0.762 | 0.571 |
| 0.8-0.9 | 6 | 0.849 | 0.833 |

### bundesliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 11 | 0.386 | 0.182 |
| 0.4-0.5 | 31 | 0.453 | 0.387 |
| 0.5-0.6 | 16 | 0.543 | 0.500 |
| 0.6-0.7 | 14 | 0.636 | 0.500 |
| 0.7-0.8 | 4 | 0.738 | 0.750 |
| 0.8-0.9 | 2 | 0.821 | 0.500 |

### seriea
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 13 | 0.381 | 0.385 |
| 0.4-0.5 | 27 | 0.448 | 0.444 |
| 0.5-0.6 | 25 | 0.558 | 0.600 |
| 0.6-0.7 | 17 | 0.629 | 0.765 |
| 0.7-0.8 | 12 | 0.732 | 0.833 |

### ligue1
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 9 | 0.376 | 0.222 |
| 0.4-0.5 | 22 | 0.453 | 0.545 |
| 0.5-0.6 | 21 | 0.550 | 0.333 |
| 0.6-0.7 | 17 | 0.657 | 0.765 |
| 0.7-0.8 | 9 | 0.727 | 0.889 |

## 4. Model-decay watch (cohort-isolated & market-relative)

Evaluates the active model_version cohort (or rolling last 50 matches) against walk-forward ensemble log-loss and closing Shin market odds. Flagged when delta > +0.05 without market explanation.

- pl [rolling_last_50, n=50]: ledger 1.0949 vs walk-forward 0.9723 (delta +0.1226, vs market -0.0217 (n=46)) : ok.
- laliga [rolling_last_50, n=50]: ledger 1.0206 vs walk-forward 0.9885 (delta +0.0321, vs market +0.0661 (n=44)) : DECAY FLAG.
- bundesliga [rolling_last_50, n=50]: ledger 1.0710 vs walk-forward 0.9964 (delta +0.0747, vs market +0.1288 (n=44)) : DECAY FLAG.
- seriea [rolling_last_50, n=50]: ledger 0.9670 vs walk-forward 0.9678 (delta -0.0008, vs market +0.0407 (n=46)) : ok.
- ligue1 [rolling_last_50, n=50]: ledger 1.0100 vs walk-forward 1.0006 (delta +0.0094, vs market +0.0450 (n=44)) : ok.

One or more leagues are flagged. The weekly memo should investigate before the next refresh: check for distribution shift (new season, promoted teams) or stale features.

---
_Produced by etl.ai_forecaster: AI as the extra layer over the fitted statistical and ML models._