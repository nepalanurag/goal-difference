# Weekly AI forecast memo (2026-12-21)

> AI-generated. All numbers below come from the fitted models and
> real fixture results; nothing here was invented by the AI.

## 1. Walk-forward log-loss (fitted models)

| league | model version | poisson | ML (chosen) | ensemble | baseline |
| --- | --- | --- | --- | --- | --- |
| pl | v2026-12-21 | 0.9882 | 0.9755 (ordinal_logit) | 0.9740 | 1.0678 |
| laliga | v2026-12-21 | 1.0012 | 0.9888 (ordinal_logit) | 0.9883 | 1.0697 |
| bundesliga | v2026-12-21 | 1.0058 | 1.0008 (ordinal_logit) | 0.9960 | 1.0731 |
| seriea | v2026-12-21 | 0.9841 | 0.9690 (ordinal_logit) | 0.9697 | 1.0810 |
| ligue1 | v2026-12-21 | 1.0134 | 1.0015 (ordinal_logit) | 1.0003 | 1.0742 |

## 2. Ledger scoring this run

| league | newly scored | logloss poisson | logloss ML | logloss ensemble |
| --- | --- | --- | --- | --- |
| pl | 1 | 0.3701 | 0.3859 | 0.3658 |
| laliga | 3 | 0.7023 | 0.6961 | 0.6978 |
| bundesliga | 2 | 1.1035 | 0.8725 | 0.9756 |
| seriea | 2 | 1.2877 | 1.3021 | 1.3064 |
| ligue1 | 0 | n/a | n/a | n/a |

## 3. Calibration (all scored fixtures)

### pl
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 26 | 0.371 | 0.385 |
| 0.4-0.5 | 35 | 0.447 | 0.543 |
| 0.5-0.6 | 25 | 0.557 | 0.480 |
| 0.6-0.7 | 14 | 0.653 | 0.429 |
| 0.7-0.8 | 7 | 0.744 | 0.571 |
| 0.8-0.9 | 2 | 0.824 | 0.500 |

### laliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 16 | 0.381 | 0.188 |
| 0.4-0.5 | 38 | 0.454 | 0.474 |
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
| 0.3-0.4 | 17 | 0.380 | 0.294 |
| 0.4-0.5 | 34 | 0.449 | 0.412 |
| 0.5-0.6 | 27 | 0.559 | 0.593 |
| 0.6-0.7 | 18 | 0.632 | 0.778 |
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

- pl [rolling_last_50, n=50]: ledger 1.0405 vs walk-forward 0.9740 (delta +0.0664, vs market +0.0057 (n=41)) : ok.
- laliga [rolling_last_50, n=50]: ledger 0.9633 vs walk-forward 0.9883 (delta -0.0250, vs market +0.0541 (n=40)) : DECAY FLAG.
- bundesliga [rolling_last_50, n=50]: ledger 1.0242 vs walk-forward 0.9960 (delta +0.0282, vs market +0.0970 (n=41)) : DECAY FLAG.
- seriea [rolling_last_50, n=50]: ledger 1.0432 vs walk-forward 0.9697 (delta +0.0735, vs market +0.0356 (n=40)) : ok.
- ligue1 [rolling_last_50, n=50]: ledger 1.0239 vs walk-forward 1.0003 (delta +0.0236, vs market +0.0338 (n=50)) : ok.

One or more leagues are flagged. The weekly memo should investigate before the next refresh: check for distribution shift (new season, promoted teams) or stale features.

---
_Produced by etl.ai_forecaster: AI as the extra layer over the fitted statistical and ML models._