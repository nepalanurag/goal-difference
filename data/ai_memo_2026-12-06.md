# Weekly AI forecast memo (2026-12-06)

> AI-generated. All numbers below come from the fitted models and
> real fixture results; nothing here was invented by the AI.

## 1. Walk-forward log-loss (fitted models)

| league | model version | poisson | ML (chosen) | ensemble | baseline |
| --- | --- | --- | --- | --- | --- |
| pl | v2026-12-06 | 0.9919 | 0.9730 (ordinal_logit) | 0.9720 | 1.0675 |
| laliga | v2026-12-06 | 0.9995 | 0.9869 (ordinal_logit) | 0.9880 | 1.0695 |
| bundesliga | v2026-12-06 | 1.0138 | 1.0002 (ordinal_logit) | 0.9967 | 1.0734 |
| seriea | v2026-12-06 | 0.9908 | 0.9664 (ordinal_logit) | 0.9709 | 1.0809 |
| ligue1 | v2026-12-06 | 1.0156 | 1.0009 (ordinal_logit) | 0.9996 | 1.0742 |

## 2. Ledger scoring this run

| league | newly scored | logloss poisson | logloss ML | logloss ensemble |
| --- | --- | --- | --- | --- |
| pl | 0 | n/a | n/a | n/a |
| laliga | 4 | 0.8903 | 0.9024 | 0.8932 |
| bundesliga | 2 | 0.7856 | 0.7683 | 0.7864 |
| seriea | 4 | 0.8547 | 0.8727 | 0.8614 |
| ligue1 | 2 | 0.6406 | 0.7082 | 0.6833 |

## 3. Calibration (all scored fixtures)

### pl
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 20 | 0.369 | 0.500 |
| 0.4-0.5 | 26 | 0.450 | 0.577 |
| 0.5-0.6 | 17 | 0.561 | 0.471 |
| 0.6-0.7 | 9 | 0.651 | 0.333 |
| 0.7-0.8 | 6 | 0.749 | 0.500 |
| 0.8-0.9 | 2 | 0.824 | 0.500 |

### laliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 11 | 0.379 | 0.182 |
| 0.4-0.5 | 34 | 0.454 | 0.471 |
| 0.5-0.6 | 12 | 0.537 | 0.500 |
| 0.6-0.7 | 11 | 0.634 | 0.727 |
| 0.7-0.8 | 7 | 0.762 | 0.571 |
| 0.8-0.9 | 5 | 0.849 | 0.800 |

### bundesliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 10 | 0.386 | 0.200 |
| 0.4-0.5 | 29 | 0.454 | 0.414 |
| 0.5-0.6 | 15 | 0.546 | 0.533 |
| 0.6-0.7 | 12 | 0.638 | 0.417 |
| 0.7-0.8 | 4 | 0.738 | 0.750 |
| 0.8-0.9 | 2 | 0.821 | 0.500 |

### seriea
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 11 | 0.383 | 0.364 |
| 0.4-0.5 | 25 | 0.450 | 0.480 |
| 0.5-0.6 | 23 | 0.558 | 0.565 |
| 0.6-0.7 | 17 | 0.629 | 0.765 |
| 0.7-0.8 | 12 | 0.732 | 0.833 |

### ligue1
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 6 | 0.373 | 0.167 |
| 0.4-0.5 | 21 | 0.453 | 0.571 |
| 0.5-0.6 | 19 | 0.550 | 0.316 |
| 0.6-0.7 | 16 | 0.656 | 0.750 |
| 0.7-0.8 | 9 | 0.727 | 0.889 |

## 4. Model-decay watch (cohort-isolated & market-relative)

Evaluates the active model_version cohort (or rolling last 50 matches) against walk-forward ensemble log-loss and closing Shin market odds. Flagged when delta > +0.05 without market explanation.

- pl [rolling_last_50, n=50]: ledger 1.1118 vs walk-forward 0.9720 (delta +0.1398, vs market +0.0718 (n=50)) : DECAY FLAG.
- laliga [rolling_last_50, n=50]: ledger 1.0234 vs walk-forward 0.9880 (delta +0.0355, vs market +0.0978 (n=42)) : DECAY FLAG.
- bundesliga [rolling_last_50, n=50]: ledger 1.0499 vs walk-forward 0.9967 (delta +0.0532, vs market +0.1435 (n=41)) : DECAY FLAG.
- seriea [rolling_last_50, n=50]: ledger 0.9332 vs walk-forward 0.9709 (delta -0.0377, vs market +0.0268 (n=42)) : ok.
- ligue1 [rolling_last_50, n=50]: ledger 0.9663 vs walk-forward 0.9996 (delta -0.0333, vs market +0.0334 (n=42)) : ok.

One or more leagues are flagged. The weekly memo should investigate before the next refresh: check for distribution shift (new season, promoted teams) or stale features.

---
_Produced by etl.ai_forecaster: AI as the extra layer over the fitted statistical and ML models._