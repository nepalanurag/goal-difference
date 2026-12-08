# Weekly AI forecast memo (2026-12-08)

> AI-generated. All numbers below come from the fitted models and
> real fixture results; nothing here was invented by the AI.

## 1. Walk-forward log-loss (fitted models)

| league | model version | poisson | ML (chosen) | ensemble | baseline |
| --- | --- | --- | --- | --- | --- |
| pl | v2026-12-08 | 0.9882 | 0.9730 (ordinal_logit) | 0.9716 | 1.0679 |
| laliga | v2026-12-08 | 1.0009 | 0.9880 (ordinal_logit) | 0.9876 | 1.0694 |
| bundesliga | v2026-12-08 | 1.0054 | 1.0009 (ordinal_logit) | 0.9964 | 1.0732 |
| seriea | v2026-12-08 | 0.9832 | 0.9675 (ordinal_logit) | 0.9705 | 1.0810 |
| ligue1 | v2026-12-08 | 1.0125 | 1.0002 (ordinal_logit) | 0.9988 | 1.0742 |

## 2. Ledger scoring this run

| league | newly scored | logloss poisson | logloss ML | logloss ensemble |
| --- | --- | --- | --- | --- |
| pl | 0 | n/a | n/a | n/a |
| laliga | 1 | 0.4924 | 0.5844 | 0.5473 |
| bundesliga | 0 | n/a | n/a | n/a |
| seriea | 2 | 0.9247 | 0.7730 | 0.8149 |
| ligue1 | 0 | n/a | n/a | n/a |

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
| 0.3-0.4 | 11 | 0.379 | 0.182 |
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
| 0.5-0.6 | 15 | 0.546 | 0.533 |
| 0.6-0.7 | 12 | 0.638 | 0.417 |
| 0.7-0.8 | 4 | 0.738 | 0.750 |
| 0.8-0.9 | 2 | 0.821 | 0.500 |

### seriea
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 12 | 0.381 | 0.417 |
| 0.4-0.5 | 25 | 0.450 | 0.480 |
| 0.5-0.6 | 24 | 0.557 | 0.583 |
| 0.6-0.7 | 17 | 0.629 | 0.765 |
| 0.7-0.8 | 12 | 0.732 | 0.833 |

### ligue1
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 6 | 0.373 | 0.167 |
| 0.4-0.5 | 21 | 0.453 | 0.571 |
| 0.5-0.6 | 20 | 0.551 | 0.350 |
| 0.6-0.7 | 16 | 0.656 | 0.750 |
| 0.7-0.8 | 9 | 0.727 | 0.889 |

## 4. Model-decay watch (cohort-isolated & market-relative)

Evaluates the active model_version cohort (or rolling last 50 matches) against walk-forward ensemble log-loss and closing Shin market odds. Flagged when delta > +0.05 without market explanation.

- pl [rolling_last_50, n=50]: ledger 1.0938 vs walk-forward 0.9716 (delta +0.1222, vs market +0.0063 (n=50)) : ok.
- laliga [rolling_last_50, n=50]: ledger 1.0115 vs walk-forward 0.9876 (delta +0.0239, vs market +0.0827 (n=50)) : DECAY FLAG.
- bundesliga [rolling_last_50, n=50]: ledger 1.0499 vs walk-forward 0.9964 (delta +0.0536, vs market +0.1264 (n=50)) : DECAY FLAG.
- seriea [rolling_last_50, n=50]: ledger 0.9325 vs walk-forward 0.9705 (delta -0.0380, vs market +0.0284 (n=50)) : ok.
- ligue1 [rolling_last_50, n=50]: ledger 0.9659 vs walk-forward 0.9988 (delta -0.0330, vs market +0.0252 (n=50)) : ok.

One or more leagues are flagged. The weekly memo should investigate before the next refresh: check for distribution shift (new season, promoted teams) or stale features.

---
_Produced by etl.ai_forecaster: AI as the extra layer over the fitted statistical and ML models._