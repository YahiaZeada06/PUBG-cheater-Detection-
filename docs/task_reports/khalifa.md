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
