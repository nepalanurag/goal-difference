# Weekly AI forecast memo (2026-12-05)

> AI-generated. All numbers below come from the fitted models and
> real fixture results; nothing here was invented by the AI.

## 1. Walk-forward log-loss (fitted models)

| league | model version | poisson | ML (chosen) | ensemble | baseline |
| --- | --- | --- | --- | --- | --- |
| pl | v2026-12-05 | 0.9919 | 0.9730 (ordinal_logit) | 0.9720 | 1.0675 |
| laliga | v2026-12-05 | 0.9995 | 0.9869 (ordinal_logit) | 0.9880 | 1.0695 |
| bundesliga | v2026-12-05 | 1.0138 | 1.0002 (ordinal_logit) | 0.9967 | 1.0734 |
| seriea | v2026-12-05 | 0.9908 | 0.9664 (ordinal_logit) | 0.9709 | 1.0809 |
| ligue1 | v2026-12-05 | 1.0156 | 1.0009 (ordinal_logit) | 0.9996 | 1.0742 |

## 2. Ledger scoring this run

| league | newly scored | logloss poisson | logloss ML | logloss ensemble |
| --- | --- | --- | --- | --- |
| pl | 6 | 1.0224 | 1.1717 | 1.1205 |
| laliga | 4 | 0.9398 | 1.0900 | 1.0286 |
| bundesliga | 6 | 1.1215 | 1.0498 | 1.0698 |
| seriea | 3 | 1.9101 | 1.8956 | 1.9428 |
| ligue1 | 5 | 1.4554 | 1.3541 | 1.3838 |

## 3. Calibration (all scored fixtures)

### pl
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 21 | 0.369 | 0.476 |
| 0.4-0.5 | 27 | 0.449 | 0.556 |
| 0.5-0.6 | 19 | 0.561 | 0.474 |
| 0.6-0.7 | 11 | 0.652 | 0.364 |
| 0.7-0.8 | 6 | 0.749 | 0.500 |
| 0.8-0.9 | 2 | 0.824 | 0.500 |

### laliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 10 | 0.378 | 0.200 |
| 0.4-0.5 | 33 | 0.454 | 0.455 |
| 0.5-0.6 | 11 | 0.536 | 0.545 |
| 0.6-0.7 | 11 | 0.634 | 0.727 |
| 0.7-0.8 | 7 | 0.762 | 0.571 |
| 0.8-0.9 | 4 | 0.850 | 0.750 |

### bundesliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 9 | 0.387 | 0.222 |
| 0.4-0.5 | 29 | 0.454 | 0.414 |
| 0.5-0.6 | 14 | 0.543 | 0.500 |
| 0.6-0.7 | 12 | 0.638 | 0.417 |
| 0.7-0.8 | 4 | 0.738 | 0.750 |
| 0.8-0.9 | 2 | 0.821 | 0.500 |

### seriea
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 10 | 0.382 | 0.400 |
| 0.4-0.5 | 25 | 0.450 | 0.480 |
| 0.5-0.6 | 22 | 0.557 | 0.591 |
| 0.6-0.7 | 17 | 0.629 | 0.765 |
| 0.7-0.8 | 10 | 0.735 | 0.800 |

### ligue1
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 6 | 0.373 | 0.167 |
| 0.4-0.5 | 20 | 0.451 | 0.550 |
| 0.5-0.6 | 18 | 0.552 | 0.278 |
| 0.6-0.7 | 16 | 0.656 | 0.750 |
| 0.7-0.8 | 9 | 0.727 | 0.889 |

## 4. Model-decay watch (cohort-isolated & market-relative)

Evaluates the active model_version cohort (or rolling last 50 matches) against walk-forward ensemble log-loss and closing Shin market odds. Flagged when delta > +0.05 without market explanation.

- pl [rolling_last_50, n=50]: ledger 1.0911 vs walk-forward 0.9720 (delta +0.1192, vs market +0.0459 (n=44)) : ok.
- laliga [rolling_last_50, n=50]: ledger 1.0115 vs walk-forward 0.9880 (delta +0.0236, vs market +0.0923 (n=46)) : DECAY FLAG.
- bundesliga [rolling_last_50, n=50]: ledger 1.0536 vs walk-forward 0.9967 (delta +0.0569, vs market +0.1075 (n=43)) : DECAY FLAG.
- seriea [rolling_last_50, n=50]: ledger 0.9581 vs walk-forward 0.9709 (delta -0.0128, vs market +0.0290 (n=46)) : ok.
- ligue1 [rolling_last_50, n=50]: ledger 0.9803 vs walk-forward 0.9996 (delta -0.0193, vs market +0.0286 (n=44)) : ok.

One or more leagues are flagged. The weekly memo should investigate before the next refresh: check for distribution shift (new season, promoted teams) or stale features.

---
_Produced by etl.ai_forecaster: AI as the extra layer over the fitted statistical and ML models._