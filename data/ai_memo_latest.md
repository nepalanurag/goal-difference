# Weekly AI forecast memo (2027-01-02)

> AI-generated. All numbers below come from the fitted models and
> real fixture results; nothing here was invented by the AI.

## 1. Walk-forward log-loss (fitted models)

| league | model version | poisson | ML (chosen) | ensemble | baseline |
| --- | --- | --- | --- | --- | --- |
| pl | v2027-01-02 | 0.9896 | 0.9737 (ordinal_logit) | 0.9743 | 1.0682 |
| laliga | v2027-01-02 | 0.9989 | 0.9868 (ordinal_logit) | 0.9869 | 1.0695 |
| bundesliga | v2027-01-02 | 1.0060 | 1.0016 (ordinal_logit) | 0.9968 | 1.0729 |
| seriea | v2027-01-02 | 0.9834 | 0.9700 (ordinal_logit) | 0.9699 | 1.0810 |
| ligue1 | v2027-01-02 | 1.0129 | 1.0006 (ordinal_logit) | 0.9995 | 1.0739 |

## 2. Ledger scoring this run

| league | newly scored | logloss poisson | logloss ML | logloss ensemble |
| --- | --- | --- | --- | --- |
| pl | 7 | 0.7510 | 0.7617 | 0.7479 |
| laliga | 2 | 1.0236 | 1.0074 | 1.0112 |
| bundesliga | 0 | n/a | n/a | n/a |
| seriea | 4 | 0.8186 | 0.8340 | 0.8194 |
| ligue1 | 1 | 1.3173 | 0.9393 | 1.0726 |

## 3. Calibration (all scored fixtures)

### pl
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 30 | 0.371 | 0.400 |
| 0.4-0.5 | 48 | 0.449 | 0.583 |
| 0.5-0.6 | 33 | 0.555 | 0.515 |
| 0.6-0.7 | 15 | 0.653 | 0.400 |
| 0.7-0.8 | 8 | 0.745 | 0.625 |
| 0.8-0.9 | 3 | 0.820 | 0.667 |

### laliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 16 | 0.381 | 0.188 |
| 0.4-0.5 | 41 | 0.453 | 0.488 |
| 0.5-0.6 | 18 | 0.545 | 0.667 |
| 0.6-0.7 | 14 | 0.634 | 0.571 |
| 0.7-0.8 | 10 | 0.759 | 0.700 |
| 0.8-0.9 | 6 | 0.849 | 0.833 |

### bundesliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 12 | 0.385 | 0.167 |
| 0.4-0.5 | 37 | 0.452 | 0.432 |
| 0.5-0.6 | 18 | 0.544 | 0.500 |
| 0.6-0.7 | 16 | 0.634 | 0.500 |
| 0.7-0.8 | 5 | 0.749 | 0.800 |
| 0.8-0.9 | 2 | 0.821 | 0.500 |

### seriea
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 18 | 0.379 | 0.278 |
| 0.4-0.5 | 35 | 0.449 | 0.400 |
| 0.5-0.6 | 28 | 0.558 | 0.607 |
| 0.6-0.7 | 18 | 0.632 | 0.778 |
| 0.7-0.8 | 14 | 0.734 | 0.786 |
| 0.8-0.9 | 1 | 0.842 | 0.000 |

### ligue1
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 9 | 0.376 | 0.222 |
| 0.4-0.5 | 26 | 0.450 | 0.500 |
| 0.5-0.6 | 21 | 0.550 | 0.333 |
| 0.6-0.7 | 17 | 0.657 | 0.765 |
| 0.7-0.8 | 9 | 0.727 | 0.889 |

## 4. Model-decay watch (cohort-isolated & market-relative)

Evaluates the active model_version cohort (or rolling last 50 matches) against walk-forward ensemble log-loss and closing Shin market odds. Flagged when delta > +0.05 without market explanation.

- pl [rolling_last_50, n=50]: ledger 0.9511 vs walk-forward 0.9743 (delta -0.0232, vs market +0.0098 (n=43)) : ok.
- laliga [rolling_last_50, n=50]: ledger 0.9579 vs walk-forward 0.9869 (delta -0.0290, vs market +0.0581 (n=47)) : DECAY FLAG.
- bundesliga [rolling_last_50, n=50]: ledger 1.0242 vs walk-forward 0.9968 (delta +0.0274, vs market +0.0981 (n=50)) : DECAY FLAG.
- seriea [rolling_last_50, n=50]: ledger 1.0668 vs walk-forward 0.9699 (delta +0.0969, vs market +0.0232 (n=46)) : ok.
- ligue1 [rolling_last_50, n=50]: ledger 1.0363 vs walk-forward 0.9995 (delta +0.0368, vs market +0.0388 (n=49)) : ok.

One or more leagues are flagged. The weekly memo should investigate before the next refresh: check for distribution shift (new season, promoted teams) or stale features.

---
_Produced by etl.ai_forecaster: AI as the extra layer over the fitted statistical and ML models._