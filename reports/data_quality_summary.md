# Data Quality Summary

> The labels are simulated. Scores describe detection of the injected patterns.

## Class distribution

| Split | Rows | Matches | Original | Injected | Injected % |
| --- | --- | --- | --- | --- | --- |
| train | 20123 | 223 | 18111 | 2012 | 9.999 |
| test | 4935 | 56 | 4441 | 494 | 10.010 |

![Class balance in training](figures/class_balance.png)

## Cheat types

| Cheat type | train | test |
| --- | --- | --- |
| aimbot | 796 | 188 |
| esp | 698 | 194 |
| none | 18111 | 4441 |
| speed | 518 | 112 |

## Median statistics by type in training

| cheat_type | kills | headshotKills | hs_rate | damageDealt | longestKill | killStreaks | walk_speed | weaponsAcquired | winPlacePerc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aimbot | 4.000 | 3.000 | 0.667 | 426.997 | 108.943 | 1.000 | 0.344 | 3.000 | 0.684 |
| esp | 3.000 | 1.000 | 0.333 | 314.991 | 29.602 | 1.000 | 0.320 | 3.000 | 0.691 |
| none | 0.000 | 0.000 | 0.000 | 74.700 | 0.000 | 0.000 | 0.315 | 3.000 | 0.479 |
| speed | 0.000 | 0.000 | 0.000 | 69.175 | 0.000 | 0.000 | 3.840 | 5.000 | 0.693 |

![Headshot share](figures/hist_hs_rate.png)
![Walking speed](figures/hist_walk_speed.png)
![Kills](figures/hist_kills.png)

The histograms group values above the 99.5th percentile in the last bin.

## Consistency violations

| Rule | train Original | train Injected | test Original | test Injected |
| --- | --- | --- | --- | --- |
| headshotKills > kills | 0 | 0 | 0 | 0 |
| killStreaks > kills | 0 | 0 | 0 | 0 |
| kills > numGroups - 1 | 0 | 0 | 0 | 0 |
| kills > 0 but longestKill = 0 | 71 | 0 | 8 | 0 |
| negative value | 0 | 0 | 0 | 0 |
| winPlacePerc outside 0-1 | 0 | 0 | 0 | 0 |
| killPlace < 1 | 0 | 0 | 0 | 0 |

Violations in original rows predate injection. The labeling step stops if an injected row fails a check.

## Leakage and duplicates

- Shared match IDs across splits: 0
- Shared player IDs across splits: 0
- Duplicate player IDs within train: 0
- Duplicate player IDs within test: 0

## Difficulty check

| Model | ROC-AUC | F1 (injected) |
| --- | --- | --- |
| Logistic regression | 0.937 | 0.729 |
| Random forest | 0.996 | 0.929 |

The baselines used 25 numeric features. High scores can indicate that the models learned the rules used to generate the labels.
