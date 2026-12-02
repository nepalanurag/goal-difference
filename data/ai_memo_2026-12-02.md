# Weekly AI forecast memo (2026-12-02)

> AI-generated. All numbers below come from the fitted models and
> real fixture results; nothing here was invented by the AI.

## 1. Walk-forward log-loss (fitted models)

| league | model version | poisson | ML (chosen) | ensemble | baseline |
| --- | --- | --- | --- | --- | --- |
| pl | v2026-12-02 | 0.9919 | 0.9730 (ordinal_logit) | 0.9720 | 1.0675 |
| laliga | v2026-12-02 | 0.9995 | 0.9869 (ordinal_logit) | 0.9880 | 1.0695 |
| bundesliga | v2026-12-02 | 1.0138 | 1.0002 (ordinal_logit) | 0.9967 | 1.0734 |
| seriea | v2026-12-02 | 0.9908 | 0.9664 (ordinal_logit) | 0.9709 | 1.0809 |
| ligue1 | v2026-12-02 | 1.0156 | 1.0009 (ordinal_logit) | 0.9996 | 1.0742 |

## 2. Ledger scoring this run

| league | newly scored | logloss poisson | logloss ML | logloss ensemble |
| --- | --- | --- | --- | --- |
| pl | 1 | 0.6917 | 0.7332 | 0.7163 |
| laliga | 0 | n/a | n/a | n/a |
| bundesliga | 0 | n/a | n/a | n/a |
| seriea | 0 | n/a | n/a | n/a |
| ligue1 | 0 | n/a | n/a | n/a |

## 3. Calibration (all scored fixtures)

### pl
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 19 | 0.370 | 0.526 |
| 0.4-0.5 | 21 | 0.448 | 0.619 |
| 0.5-0.6 | 15 | 0.560 | 0.400 |
| 0.6-0.7 | 8 | 0.650 | 0.250 |
| 0.7-0.8 | 6 | 0.749 | 0.500 |
| 0.8-0.9 | 2 | 0.824 | 0.500 |

### laliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 10 | 0.378 | 0.200 |
| 0.4-0.5 | 30 | 0.452 | 0.433 |
| 0.5-0.6 | 9 | 0.535 | 0.556 |
| 0.6-0.7 | 10 | 0.636 | 0.700 |
| 0.7-0.8 | 7 | 0.762 | 0.571 |
| 0.8-0.9 | 4 | 0.850 | 0.750 |

### bundesliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 9 | 0.387 | 0.222 |
| 0.4-0.5 | 27 | 0.451 | 0.407 |
| 0.5-0.6 | 12 | 0.547 | 0.500 |
| 0.6-0.7 | 11 | 0.638 | 0.455 |
| 0.7-0.8 | 3 | 0.750 | 0.667 |
| 0.8-0.9 | 1 | 0.827 | 0.000 |

### seriea
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 10 | 0.382 | 0.400 |
| 0.4-0.5 | 23 | 0.448 | 0.522 |
| 0.5-0.6 | 22 | 0.557 | 0.591 |
| 0.6-0.7 | 16 | 0.627 | 0.812 |
| 0.7-0.8 | 9 | 0.732 | 0.889 |

### ligue1
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 6 | 0.373 | 0.167 |
| 0.4-0.5 | 20 | 0.451 | 0.550 |
| 0.5-0.6 | 15 | 0.552 | 0.267 |
| 0.6-0.7 | 13 | 0.656 | 0.846 |
| 0.7-0.8 | 9 | 0.727 | 0.889 |

## 4. Model-decay watch (cohort-isolated & market-relative)

Evaluates the active model_version cohort (or rolling last 50 matches) against walk-forward ensemble log-loss and closing Shin market odds. Flagged when delta > +0.05 without market explanation.

- pl [rolling_last_50, n=50]: ledger 1.1200 vs walk-forward 0.9720 (delta +0.1480, vs market +0.0534 (n=49)) : DECAY FLAG.
- laliga [rolling_last_50, n=50]: ledger 1.0439 vs walk-forward 0.9880 (delta +0.0560, vs market +0.0889 (n=50)) : DECAY FLAG.
- bundesliga [rolling_last_50, n=50]: ledger 1.0939 vs walk-forward 0.9967 (delta +0.0972, vs market +0.0878 (n=50)) : DECAY FLAG.
- seriea [rolling_last_50, n=50]: ledger 0.8762 vs walk-forward 0.9709 (delta -0.0947, vs market +0.0325 (n=50)) : ok.
- ligue1 [rolling_last_50, n=50]: ledger 0.9421 vs walk-forward 0.9996 (delta -0.0576, vs market +0.0215 (n=50)) : ok.

One or more leagues are flagged. The weekly memo should investigate before the next refresh: check for distribution shift (new season, promoted teams) or stale features.

---
_Produced by etl.ai_forecaster: AI as the extra layer over the fitted statistical and ML models._