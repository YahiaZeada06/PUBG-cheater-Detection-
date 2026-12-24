# Results summary

**Task:** flag player-match rows whose statistics contain injected cheating patterns (aimbot, ESP, speed). Labels are synthetic (see `docs/labeling_policy.md`), so the scores measure detection of simulated patterns, not confirmed real cheaters.

**Protocol:** models, hyperparameters and thresholds were chosen with `GroupKFold(5)` cross-validation on the 223 training matches. The selected pipelines were then evaluated **once** on the untouched held-out test set (4,935 rows, 56 matches, 10.0% injected). Train and test share no match or player.

## Final model: XGBoost

Hyperparameters: `{'colsample_bytree': 1.0, 'learning_rate': 0.1, 'max_depth': 6, 'min_child_weight': 1, 'n_estimators': 400, 'subsample': 0.8}`  
Decision threshold: **0.65** (best out-of-fold F1 on training matches).

## Held-out test results

| model | accuracy | precision | recall | f1 | roc_auc | pr_auc | false_positive_rate | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost @ threshold 0.65 | 0.969 | 0.870 | 0.812 | 0.840 | 0.981 | 0.910 | 0.014 | 4,381 | 60 | 93 | 401 |
| XGBoost @ threshold 0.50 | 0.967 | 0.831 | 0.838 | 0.835 | 0.981 | 0.910 | 0.019 | 4,357 | 84 | 80 | 414 |
| Random Forest @ threshold 0.51 | 0.959 | 0.805 | 0.775 | 0.790 | 0.974 | 0.877 | 0.021 | 4,348 | 93 | 111 | 383 |
| Random Forest @ threshold 0.50 | 0.959 | 0.804 | 0.779 | 0.791 | 0.974 | 0.877 | 0.021 | 4,347 | 94 | 109 | 385 |

![Test confusion matrix](figures/evaluation/test/test_confusion_matrix.png)

![Test ROC](figures/evaluation/test/test_roc_curve.png) ![Test PR](figures/evaluation/test/test_pr_curve.png)

Cross-validated F1 of the same pipeline on training matches: 0.849 ± 0.012 (threshold 0.5), 0.852 out-of-fold at the chosen threshold.

## Recall by cheat type and severity (test, chosen threshold)

| model | aimbot | esp | speed |
|---|---:|---:|---:|
| XGBoost | 0.856 | 0.686 | 0.955 |
| Random Forest | 0.851 | 0.593 | 0.964 |

| model | low (0.25-0.5] | medium (0.5-0.75] | high (0.75-1.0] |
|---|---:|---:|---:|
| XGBoost | 0.625 | 0.841 | 0.951 |
| Random Forest | 0.531 | 0.815 | 0.956 |

## False positives (test)

60 legitimate rows were flagged by the final model. Their gameplay values are listed in `reports/evaluation/test/test_false_positives.csv`; medians per outcome are in `reports/evaluation/test/test_false_positive_profile.csv`.

| feature | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| kills | 0.00 | 4.00 | 2.00 | 3.00 |
| headshotKills | 0.00 | 1.00 | 0.00 | 1.00 |
| killStreaks | 0.00 | 1.00 | 1.00 | 1.00 |
| damageDealt | 68.04 | 358.05 | 281.63 | 339.46 |
| longestKill | 0.00 | 60.22 | 44.21 | 48.40 |
| walkDistance | 466.10 | 1263.00 | 1366.00 | 1136.00 |
| weaponsAcquired | 3.00 | 4.50 | 5.00 | 4.00 |
| matchDuration | 1453.00 | 1476.00 | 1476.00 | 1460.00 |
| winPlacePerc | 0.47 | 0.79 | 0.80 | 0.67 |
| headshot_share | 0.00 | 0.40 | 0.00 | 0.33 |
| kills_per_minute | 0.00 | 0.13 | 0.09 | 0.12 |
| damage_per_minute | 2.55 | 13.82 | 10.27 | 12.22 |
| walk_m_per_second | 0.29 | 0.87 | 0.78 | 0.68 |
| rows | 4381.00 | 60.00 | 93.00 | 401.00 |

## Model files

`python -m src.models.tune` writes `models/final_model.joblib`, `models/best_course_model.joblib` and `models/final_metadata.json` (inputs, threshold, parameters, scores, library versions). The pipelines take the nine raw inputs listed in the metadata and need `src/` on the Python path.
