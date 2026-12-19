# Weekly AI forecast memo (2026-12-19)

> AI-generated. All numbers below come from the fitted models and
> real fixture results; nothing here was invented by the AI.

## 1. Walk-forward log-loss (fitted models)

| league | model version | poisson | ML (chosen) | ensemble | baseline |
| --- | --- | --- | --- | --- | --- |
| pl | v2026-12-19 | 0.9882 | 0.9755 (ordinal_logit) | 0.9740 | 1.0678 |
| laliga | v2026-12-19 | 1.0012 | 0.9888 (ordinal_logit) | 0.9883 | 1.0697 |
| bundesliga | v2026-12-19 | 1.0058 | 1.0008 (ordinal_logit) | 0.9960 | 1.0731 |
| seriea | v2026-12-19 | 0.9841 | 0.9690 (ordinal_logit) | 0.9697 | 1.0810 |
| ligue1 | v2026-12-19 | 1.0134 | 1.0015 (ordinal_logit) | 1.0003 | 1.0742 |

## 2. Ledger scoring this run

| league | newly scored | logloss poisson | logloss ML | logloss ensemble |
| --- | --- | --- | --- | --- |
| pl | 4 | 1.0846 | 0.9468 | 0.9914 |
| laliga | 2 | 0.9527 | 0.9627 | 0.9511 |
| bundesliga | 5 | 0.8975 | 0.8009 | 0.8441 |
| seriea | 3 | 0.6789 | 0.8756 | 0.7915 |
| ligue1 | 0 | n/a | n/a | n/a |

## 3. Calibration (all scored fixtures)

### pl
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 26 | 0.371 | 0.385 |
| 0.4-0.5 | 33 | 0.448 | 0.545 |
| 0.5-0.6 | 24 | 0.558 | 0.458 |
| 0.6-0.7 | 13 | 0.650 | 0.385 |
| 0.7-0.8 | 6 | 0.749 | 0.500 |
| 0.8-0.9 | 2 | 0.824 | 0.500 |

### laliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 15 | 0.381 | 0.133 |
| 0.4-0.5 | 36 | 0.452 | 0.444 |
| 0.5-0.6 | 16 | 0.543 | 0.625 |
| 0.6-0.7 | 14 | 0.634 | 0.571 |
| 0.7-0.8 | 8 | 0.766 | 0.625 |
| 0.8-0.9 | 6 | 0.849 | 0.833 |

### bundesliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 11 | 0.386 | 0.182 |
| 0.4-0.5 | 34 | 0.453 | 0.382 |
| 0.5-0.6 | 18 | 0.544 | 0.500 |
| 0.6-0.7 | 16 | 0.634 | 0.500 |
| 0.7-0.8 | 5 | 0.749 | 0.800 |
| 0.8-0.9 | 2 | 0.821 | 0.500 |

### seriea
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 14 | 0.382 | 0.357 |
| 0.4-0.5 | 31 | 0.448 | 0.419 |
| 0.5-0.6 | 26 | 0.559 | 0.615 |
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

- pl [rolling_last_50, n=50]: ledger 1.0837 vs walk-forward 0.9740 (delta +0.1096, vs market -0.0194 (n=46)) : ok.
- laliga [rolling_last_50, n=50]: ledger 1.0129 vs walk-forward 0.9883 (delta +0.0246, vs market +0.0490 (n=47)) : ok.
- bundesliga [rolling_last_50, n=50]: ledger 1.0193 vs walk-forward 0.9960 (delta +0.0233, vs market +0.1143 (n=45)) : DECAY FLAG.
- seriea [rolling_last_50, n=50]: ledger 0.9983 vs walk-forward 0.9697 (delta +0.0286, vs market +0.0009 (n=47)) : ok.
- ligue1 [rolling_last_50, n=50]: ledger 1.0239 vs walk-forward 1.0003 (delta +0.0236, vs market +0.0338 (n=50)) : ok.

One or more leagues are flagged. The weekly memo should investigate before the next refresh: check for distribution shift (new season, promoted teams) or stale features.

---
_Produced by etl.ai_forecaster: AI as the extra layer over the fitted statistical and ML models._