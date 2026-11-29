# Weekly AI forecast memo — 2026-11-29

> AI-generated. All numbers below come from the fitted models and
> real fixture results; nothing here was invented by the AI.

## 1. Walk-forward log-loss (fitted models)

| league | model version | poisson | ML (chosen) | ensemble | baseline |
| --- | --- | --- | --- | --- | --- |
| pl | v2026-11-29 | 0.9950 | 1.0120 (xgb_tiny) | 0.9739 | 1.0674 |
| laliga | v2026-11-29 | 1.0041 | 1.0238 (xgb_tiny) | 0.9956 | 1.0687 |
| bundesliga | v2026-11-29 | 1.0149 | 1.0273 (xgb_tiny) | 1.0018 | 1.0733 |
| seriea | v2026-11-29 | 1.0008 | 1.0081 (xgb_tiny) | 0.9774 | 1.0810 |
| ligue1 | v2026-11-29 | 1.0147 | 1.0534 (xgb_tiny) | 1.0114 | 1.0745 |

## 2. Ledger scoring this run

| league | newly scored | logloss poisson | logloss ML | logloss ensemble |
| --- | --- | --- | --- | --- |
| pl | 6 | 1.3418 | 1.3658 | 1.3433 |
| laliga | 4 | 1.4224 | 1.6811 | 1.5295 |
| bundesliga | 3 | 1.4108 | 1.3306 | 1.3548 |
| seriea | 5 | 0.6949 | 0.9214 | 0.8222 |
| ligue1 | 5 | 0.7630 | 0.9137 | 0.8133 |

## 3. Calibration (all scored fixtures)

### pl
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 19 | 0.370 | 0.526 |
| 0.4-0.5 | 20 | 0.446 | 0.600 |
| 0.5-0.6 | 15 | 0.560 | 0.400 |
| 0.6-0.7 | 8 | 0.650 | 0.250 |
| 0.7-0.8 | 6 | 0.749 | 0.500 |
| 0.8-0.9 | 2 | 0.824 | 0.500 |

### laliga
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 9 | 0.379 | 0.222 |
| 0.4-0.5 | 29 | 0.451 | 0.448 |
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
| 0.3-0.4 | 9 | 0.382 | 0.444 |
| 0.4-0.5 | 23 | 0.448 | 0.522 |
| 0.5-0.6 | 21 | 0.556 | 0.571 |
| 0.6-0.7 | 16 | 0.627 | 0.812 |
| 0.7-0.8 | 9 | 0.732 | 0.889 |

### ligue1
| band | n | mean P(predicted outcome) | hit rate |
| --- | --- | --- | --- |
| 0.3-0.4 | 6 | 0.373 | 0.167 |
| 0.4-0.5 | 20 | 0.451 | 0.550 |
| 0.5-0.6 | 14 | 0.552 | 0.286 |
| 0.6-0.7 | 13 | 0.656 | 0.846 |
| 0.7-0.8 | 9 | 0.727 | 0.889 |

## 4. Model-decay watch

Compares the ledger's overall ensemble log-loss against the walk-forward ensemble log-loss. Flagged when the ledger is worse by more than 0.05.

- pl: ledger 1.1144 vs walk-forward 0.9739 (delta +0.1405, n=70) — DECAY FLAG.
- laliga: ledger 1.0200 vs walk-forward 0.9956 (delta +0.0244, n=68) — ok.
- bundesliga: ledger 1.0884 vs walk-forward 1.0018 (delta +0.0866, n=63) — DECAY FLAG.
- seriea: ledger 0.9054 vs walk-forward 0.9774 (delta -0.0720, n=78) — ok.
- ligue1: ledger 0.9145 vs walk-forward 1.0114 (delta -0.0969, n=62) — ok.

One or more leagues are flagged. The weekly memo should investigate before the next refresh: check for distribution shift (new season, promoted teams) or stale features.

---
_Produced by etl.ai_forecaster — AI as the extra layer over the fitted statistical and ML models._