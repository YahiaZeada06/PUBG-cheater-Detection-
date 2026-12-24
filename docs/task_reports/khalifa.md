# Task report: Mohamed Khalifa

## Assignment

From the team workflow: **evaluation, hyperparameter tuning and model selection** (and co-building the GUI with Youssef).

- `feature/evaluation`: evaluate the trained models with the right metrics (Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix) and review false positives.
- `feature/hyperparameter-tuning`: GridSearchCV with cross-validation, select the final pipeline, evaluate it once on the held-out labeled test matches and export it for the app.

## Part 1: Evaluation (`feature/evaluation`)

### Starting point

`dev` holds only the initial commit, so I merged the three finished branches into `feature/evaluation` first:
`feature/data-cleaning` (Rakha), `feature/preprocessing` (Mohtady, Yahia) and `feature/model-training` (Youssef).

### What I implemented

| File | Purpose |
|---|---|
| `src/evaluation/metrics.py` | All metrics from probabilities at an explicit threshold: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, balanced accuracy, false-positive rate, TN/FP/FN/TP; threshold sweep and best-F1 threshold (with optional false-positive-rate cap); recall per cheat type and severity; false-positive profile |
| `src/evaluation/evaluate.py` | `cross_validate_oof` (GroupKFold by `matchId`, fresh fit per fold), `evaluate_baselines` (full CV report for the 8 models) and `evaluate_on_test` (the single final test evaluation, used in Part 2). CLI: `python -m src.evaluation.evaluate` |
| `src/evaluation/plots.py` | F1 bars, ROC and precision-recall curves, confusion-matrix grid, threshold curves, recall by cheat type |
| `src/models/balanced.py` | `BalancedClassifier`: recomputes balanced sample weights from the labels of each training set inside `fit`, so GridSearchCV and `cross_val_predict` use the same per-fold weighting as notebook 03 |
| `src/models/baselines.py` | The 8 pipelines of notebook 03 (same classifiers, seed and preprocessing) as importable code |
| `src/features/build.py`, `src/preprocessing.py` | Restored from notebook 02's `reusable` cells (see "Note on restored modules" below) |
| `notebooks/04_evaluation.ipynb` | Runs the evaluation and shows tables and figures |
| `reports/evaluation/*.csv`, `reports/evaluation/baseline_evaluation.md` | Generated results |
| `reports/figures/evaluation/*.png` | Generated figures |
| `tests/test_evaluation.py`, `tests/test_pipeline_contract.py` | Tests (see below) |

**Note on restored modules.** The preprocessing branch contains only the compiled `src/preprocessing.pyc` and `src/features/build.pyc`; the `.py` files were not committed. Saved pipelines and the GUI need `build_features` to be importable (Youssef's report raises the same point). I copied the code **unchanged** from the notebook's `reusable` cells into those two modules. `tests/test_pipeline_contract.py` checks that the modules and the notebook give identical outputs, so the notebook stays the source of truth. Mohtady and Yahia: please replace them with your originals if they differ.

### Evaluation protocol

- **Training matches only.** Out-of-fold predictions from `GroupKFold(n_splits=5)` grouped by `matchId`. A match is never in the fitting and the scoring fold at the same time, and the code asserts this.
- **No leakage.** Preprocessing (imputer, scaler) and class weights are fitted inside each fold as part of the pipeline.
- **Test matches untouched.** They are used once, in Part 2, for the final selected model.
- **Thresholds are explicit.** The baseline comparison uses 0.5. Any tuned threshold is chosen on out-of-fold training predictions, never on the test set.
- **Cheat-type and severity columns are for analysis only.** `cheat_type` and `cheat_severity` are only read to analyse the errors; they never reach a model.

### Results (cross-validation, 20,123 rows from 223 training matches, 10% injected)

The re-computed scores match Youssef's `reports/baseline_cv_results.csv` **exactly** (max difference 0.0000 for all 8 models). This confirms that the importable pipelines are the same as the notebook's.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FP rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.965 | 0.792 | 0.886 | **0.836** | **0.989** | **0.928** | 0.026 |
| Random Forest | 0.964 | 0.795 | 0.855 | 0.824 | 0.985 | 0.907 | **0.024** |
| Decision Tree (Entropy) | 0.951 | 0.760 | 0.739 | 0.750 | 0.857 | 0.588 | 0.026 |
| Decision Tree (Gini) | 0.949 | 0.751 | 0.729 | 0.740 | 0.851 | 0.575 | 0.027 |
| Logistic Regression | 0.850 | 0.386 | 0.845 | 0.530 | 0.922 | 0.531 | 0.149 |
| Gaussian NB | 0.850 | 0.379 | 0.783 | 0.510 | 0.913 | 0.476 | 0.143 |
| Multinomial NB | 0.803 | 0.300 | 0.725 | 0.424 | 0.844 | 0.392 | 0.188 |
| Bernoulli NB | 0.605 | 0.182 | 0.844 | 0.299 | 0.795 | 0.235 | 0.422 |

Means over 5 folds at threshold 0.5; standard deviations are in `reports/evaluation/baseline_evaluation.md`.

### Findings

1. **Accuracy is not a useful metric here on its own.** A model that calls everyone legitimate already scores 0.90. I compare models by F1, ROC-AUC and PR-AUC. PR-AUC is the most informative of these at a 10% positive rate.
2. **The ensembles are clearly best.** XGBoost has the highest F1, ROC-AUC and PR-AUC. Random Forest is a close second and has the lowest false-positive rate. Among course models, Random Forest is best.
3. **Unpruned single trees give near-hard probabilities.** Their ROC curve is almost one straight segment (ROC-AUC about 0.85, PR-AUC about 0.58), so moving the threshold cannot help them. Depth, leaf-size and pruning (`ccp_alpha`) limits are the obvious tuning targets.
4. **Logistic Regression and Gaussian NB rank players well but flag too many at 0.5.** Their ROC-AUC is 0.91–0.92, but about 15% of legitimate players are flagged. The best-F1 threshold (0.72 for LR) halves their false-positive rate, but F1 stays below 0.57. The classes are not linearly separable, and the independence assumption of Naive Bayes is violated (kills, damage and headshots are strongly correlated).
5. **Thresholds matter after class re-weighting.** Balanced weights push probabilities up. For XGBoost, the out-of-fold best-F1 threshold is 0.77: F1 rises from 0.837 to 0.847, and the false-positive rate falls from 2.6% to 1.2% (469 to about 220 legitimate players flagged). In anti-cheat, false positives are the costliest error, so tuning keeps this step.
6. **Hardest cases are ESP and low-severity injections.** XGBoost recall is 0.78 for ESP, compared with 0.92 for aimbot and 0.99 for speed. For the lowest severity band it is 0.77. ESP keeps a normal headshot share, so it looks like a strong legitimate player. Multinomial and Bernoulli NB miss most speed hacks (recall about 0.4).
7. **False positives are strong legitimate players.** Their medians look like caught cheaters, not like typical legitimate rows: 3 kills, about 330 damage, headshot share 0.33–0.40, placement 0.74–0.79. Typical legitimate rows have 0 kills, 70 damage and placement 0.47. This matches the labeling policy: high skill alone is never labeled a cheat, so these players are the hard negatives. This is why the app must present a score as a risk signal, not proof.

### How I tested it

- `python -m pytest -q` runs all tests: 36 including the teammates' suites, and the new evaluation and contract tests. They cover:
  - metrics on a hand-computed example;
  - threshold selection, including the false-positive-rate cap;
  - TN/FP/FN/TP labelling and group recall;
  - equal class-weight totals on every fit;
  - folds that keep matches together and cover every row;
  - all 8 baseline pipelines fitting and predicting;
  - chance-level ROC-AUC for a dummy model;
  - the restored modules being identical to notebook 02.
- `notebooks/04_evaluation.ipynb` runs top to bottom (about 40 s) and reproduces notebook 03 exactly.

### Limitations

- The labels mark synthetic injections (see `docs/labeling_policy.md`). The scores measure detection of simulated cheating patterns, not real-world cheating accuracy.
- The best-F1 thresholds in this part are chosen on the same out-of-fold predictions they are scored on, so `f1_at_best` is slightly optimistic. The final threshold is fixed during tuning and then checked once on the test matches.
- Any real cheaters among the "original" rows would show up as false positives (label noise).

## Part 2: Hyperparameter tuning and model selection (`feature/hyperparameter-tuning`)

This branch starts from `feature/evaluation`, so it includes Part 1.

### What I implemented

| File | Purpose |
|---|---|
| `configs/tuning.yaml` | Grids, CV settings, scoring, refit metric and threshold rule |
| `src/models/tune.py` | Runs GridSearchCV for all 8 pipelines, selects the models, sets the threshold, runs the one-time test evaluation, exports the model and writes the reports. CLI: `python -m src.models.tune` (`--from-cache` rebuilds the reports without refitting) |
| `notebooks/05_hyperparameter_tuning.ipynb` | Shows the tuning results, validation curves, selection, test results and an app-style prediction |
| `reports/tuning/` | Full grid per model (`grid_<model>.csv`), `tuning_summary.csv`, `best_params.json`, `final_model_card.json`, `tuning_report.md` |
| `reports/results_summary.md` | Final held-out test results |
| `reports/evaluation/test/`, `reports/figures/{tuning,evaluation/test}/` | Test metrics, recall by cheat type and severity, false positives, figures |
| `tests/test_tuning.py` | Tests (see below) |
| `models/final_model.joblib`, `models/best_course_model.joblib`, `models/final_metadata.json` | Exported pipelines for the GUI. Ignored by Git; regenerate with the command above |

### Method

- **GridSearchCV** for every model. That is 634 candidates × 5 folds = 3,170 fits, in about 13 minutes on 12 cores.
- **Same folds as the baselines.** `GroupKFold(5)` grouped by `matchId`.
- **No leakage.** Preprocessing and balanced weights are refitted inside each fold (`BalancedClassifier`).
- **Scoring:** F1, ROC-AUC, PR-AUC, precision, recall, accuracy and false-positive rate. Refit on mean CV **F1**.
- **Grids cover the lecture hyperparameters:**
  - C and L1/L2 regularisation for Logistic Regression;
  - smoothing (`var_smoothing`, `alpha`) and Bernoulli's `binarize` cut-off for Naive Bayes;
  - depth, minimum leaf size and cost-complexity pruning (`ccp_alpha`) for the trees;
  - number of trees, depth and `max_features` for Random Forest;
  - number of trees, depth, learning rate, subsampling and `min_child_weight` for XGBoost.
- **Grid widening.** I widened grids once wherever the best CV value fell on the edge of the grid; this was decided from CV results only. The selected final model, its parameters and its threshold did not change.
- **Selection rule.** The final model is the highest tuned CV F1. The best *course* model is exported as a fallback in case the TA does not accept XGBoost for the bonus.
- **Threshold.** Best F1 on out-of-fold training predictions of the tuned pipeline.
- **Test set.** The held-out test set is used once, after every choice above is fixed.

### Tuning results (mean CV over 5 folds, threshold 0.5)

| Model | Tuned F1 | Baseline F1 | Gain | ROC-AUC | PR-AUC | Selected parameters |
|---|---:|---:|---:|---:|---:|---|
| **XGBoost** | **0.849 ± 0.012** | 0.837 | +0.013 | 0.989 | 0.932 | `n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=1.0, min_child_weight=1` |
| Random Forest | 0.830 ± 0.019 | 0.824 | +0.006 | 0.985 | 0.911 | `n_estimators=800, max_depth=None, max_features=sqrt, min_samples_leaf=1` |
| Decision Tree (Entropy) | 0.750 ± 0.012 | 0.750 | 0.000 | 0.857 | 0.588 | `max_depth=None, min_samples_leaf=1, ccp_alpha=0` |
| Decision Tree (Gini) | 0.747 ± 0.019 | 0.740 | +0.007 | 0.890 | 0.689 | `max_depth=None, min_samples_leaf=1, ccp_alpha=0.0001` |
| Bernoulli NB | 0.534 ± 0.024 | 0.299 | **+0.235** | 0.844 | 0.458 | `binarize=2.0, alpha=0.0001` |
| Logistic Regression | 0.531 ± 0.019 | 0.530 | +0.002 | 0.923 | 0.532 | `C=0.1, L1` |
| Gaussian NB | 0.522 ± 0.021 | 0.510 | +0.012 | 0.914 | 0.469 | `var_smoothing=0.03` |
| Multinomial NB | 0.425 ± 0.023 | 0.424 | +0.001 | 0.844 | 0.391 | `alpha=10, fit_prior=True` |

What tuning showed:

- **Bernoulli NB gains the most.** Binarizing at the training median (`binarize=0`) marks half of all players as "high", so 42% of legitimate players were flagged. A cut-off two IQRs above the median keeps only unusual values. F1 rises to the level of Logistic Regression (0.534 vs 0.531), and the false-positive rate falls from 42% to 8%.
- **Deeper, unpruned trees win in validation, despite overfitting.** Training F1 is 1.0 against validation F1 of 0.75 (see `validation_decision_tree_entropy_max_depth.png`). Limiting depth or leaf size lowers validation F1, because the injected patterns need fine splits. Light pruning (Gini, `ccp_alpha=0.0001`) improves ranking (ROC-AUC 0.851 to 0.890) without losing F1. Averaging many deep trees (Random Forest) is what removes the variance.
- **Logistic Regression and the other NB variants are limited by the model, not the settings.** C, L1/L2 and smoothing move F1 by at most 0.012. These classes are not linearly separable in these features, and the NB independence assumption does not hold.
- **XGBoost stays best and Random Forest stays the best course model.** The gap (0.849 vs 0.830) is about one standard deviation, but XGBoost also leads on ROC-AUC, PR-AUC and recall.

### Final selection and held-out test results

- **Final model:** tuned XGBoost, decision threshold **0.65** (out-of-fold best F1: precision 0.866, recall 0.837, F1 0.852, false-positive rate 1.4%).
- **Fallback course model:** tuned Random Forest, threshold 0.51.

Test set: 4,935 rows from 56 unseen matches, 10.0% injected, evaluated once.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FP rate | FP / FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost @ 0.65** | **0.969** | **0.870** | 0.812 | **0.840** | **0.981** | **0.910** | **1.4%** | 60 / 93 |
| XGBoost @ 0.50 (reference) | 0.967 | 0.831 | 0.838 | 0.835 | 0.981 | 0.910 | 1.9% | 84 / 80 |
| Random Forest @ 0.51 | 0.959 | 0.805 | 0.775 | 0.790 | 0.974 | 0.877 | 2.1% | 93 / 111 |

- **CV scores carry over to unseen matches.** Test F1 is 0.840, against 0.852 out of fold. The small drop is expected after selecting on CV.
- **The tuned threshold holds on test.** Compared with 0.5, it flags 24 fewer legitimate players (60 vs 84) for 13 more missed injections, and F1 is slightly higher. Because false positives are the costliest error, I keep 0.65.
- **XGBoost beats the course model on unseen matches as well.** F1 is 0.840 vs 0.790, and it has fewer false positives.
- **Recall by cheat type (test):** aimbot 0.86, ESP 0.69, speed 0.96. Low-severity injections are the hardest (0.63). This repeats the CV finding that ESP and subtle injections look like skilled play. The per-type counts are small (112–194 rows), so these values are noisier than the overall scores.
- **False positives are skilled players.** The 60 legitimate players flagged have medians of 4 kills, 358 damage, headshot share 0.40 and placement 0.79, far above typical legitimate rows. They are listed in `reports/evaluation/test/test_false_positives.csv` for review.

### Hand-off to the GUI (Youssef and Khalifa)

- **Load the model.** `models/final_metadata.json` gives the 9 raw `inputs` in order, the model file, the `threshold` (0.65), the parameters, the CV and test scores, and the library versions.
- **Make `src/` importable.** The pipeline uses `src.features.build.build_features` and `src.models.balanced.BalancedClassifier`, so the app must run from the repository root.
- **Score a row.** `model.predict_proba(row[meta["inputs"]])[:, 1] >= threshold` means "flag for review". Show it as a risk score, not proof (see the last cell of notebook 05).
- **Fallback.** If XGBoost is not accepted, use `best_course_model.joblib` (Random Forest) and its own threshold from the same metadata file.

### How I tested Part 2

- **Tests pass.** `python -m pytest -q` runs 41 tests. `tests/test_tuning.py` covers:
  - every grid uses valid parameter names, and the first and last values of each grid actually fit;
  - the CV settings match the baseline protocol;
  - the false-positive-rate scorer;
  - a grouped GridSearchCV returns a usable pipeline and a tidy result table;
  - the validation curve handles `None` values;
  - the selection rule.
- **Runs are reproducible.** `python -m src.models.tune` ran twice with identical results (fixed seeds, deterministic folds).
- **Notebook 05 runs top to bottom.** It reloads the exported model and scores an app-style row.

### Limitations

- **Synthetic labels.** The scores measure how well the model detects the simulated aimbot, ESP and speed patterns. Real cheating could look different, and real cheaters among the "original" rows would appear as false positives.
- **XGBoost bonus is unconfirmed.** The TA has not yet confirmed XGBoost; Random Forest is the course-model fallback.
- **Selection uses one set of folds.** The threshold is chosen on out-of-fold predictions from the same folds used to choose the hyperparameters, which is slightly optimistic. The test result (0.840) confirms the effect is small.
- **The Random Forest file is large.** `best_course_model.joblib` is about 90 MB (800 trees). It is not committed; regenerate it with the tuning command.

## Notes for the team

- **Vendored packages in the preprocessing branch.** `feature/preprocessing` commits `.pipeline-deps/` (about 340 MB of vendored packages) and `__pycache__/`. Both are excluded by our own `.gitignore`, but they are already tracked. I left them untouched; Mohtady or Yahia should remove them from the index (`git rm -r --cached .pipeline-deps`) before merging into `dev`.
- **Merge order.** My branches include the merged data-cleaning, preprocessing and model-training branches. Once those PRs are merged into `dev`, my PR diff shrinks to my own files.
