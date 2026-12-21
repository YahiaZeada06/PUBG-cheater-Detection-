# Task report: Youssef Mohamed

## Assignment
- **Step 07 – Model training:** train every applicable course classifier on the shared features.
- **Step 09 – Advanced model (bonus +3):** train XGBoost and compare it fairly with the course models.
- **Step 11 – Prediction GUI (bonus +2, with Khalifa):** Streamlit app connected to the saved pipeline.

## What I implemented
| File | Purpose |
|---|---|
| `notebooks/03_model_comparison.ipynb` | Trains 8 pipelines, cross-validates them, compares metrics, saves fitted models |
| `app/streamlit_app.py` | Prediction GUI: inputs, validation, risk score and threshold |
| `app/inputs.py` | Input ranges and validation rules (separate so they can be tested) |
| `tests/test_app_input.py` | Tests for input validation and that a saved model accepts an app row |

Models: Logistic Regression, Gaussian NB, Bernoulli NB, Multinomial NB, Decision Tree (Gini), Decision Tree (Entropy), Random Forest, XGBoost. All use default settings (tuning is Khalifa's step).

## Inputs / sources
- `X_train`, `y_train`, `train_groups`, `make_preprocessor()`, `training_weights()` from `notebooks/02_preprocessing_checks.ipynb` (Mohtady / Yahia).
- Label: `is_cheater` (0 = original row, 1 = injected row).
- The held-out test set was **not** used.

## Method
- Every model is a `Pipeline(prep → classifier)`, so preprocessing is fitted inside each fold (no leakage).
- `GroupKFold(n_splits=5)` grouped by `matchId`: a match never appears in both the training and validation fold.
- Imbalance: balanced sample weights computed on each training fold, identical for every model.
- Multinomial NB uses `make_preprocessor(nonnegative=True)` (min-max scaling) because it needs non-negative values. Bernoulli NB binarizes at 0, i.e. above/below the training median after robust scaling.
- Threshold 0.5 for the baseline comparison.

## Results (cross-validation on training matches)
Data: 20,123 training rows from 223 complete solo matches (10.0% injected). 5-fold GroupKFold, threshold 0.5, mean ± std over folds.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.850 ± 0.004 | 0.386 ± 0.015 | 0.845 ± 0.031 | 0.530 ± 0.018 | 0.922 ± 0.006 |
| Gaussian NB | 0.850 ± 0.007 | 0.379 ± 0.024 | 0.783 ± 0.023 | 0.510 ± 0.024 | 0.913 ± 0.004 |
| Bernoulli NB | 0.605 ± 0.007 | 0.182 ± 0.009 | 0.844 ± 0.015 | 0.299 ± 0.013 | 0.795 ± 0.011 |
| Multinomial NB | 0.803 ± 0.011 | 0.300 ± 0.021 | 0.725 ± 0.051 | 0.424 ± 0.025 | 0.844 ± 0.010 |
| Decision Tree (Gini) | 0.949 ± 0.003 | 0.751 ± 0.018 | 0.729 ± 0.033 | 0.740 ± 0.024 | 0.851 ± 0.017 |
| Decision Tree (Entropy) | 0.951 ± 0.001 | 0.760 ± 0.010 | 0.740 ± 0.022 | 0.750 ± 0.014 | 0.857 ± 0.010 |
| Random Forest | 0.964 ± 0.003 | 0.795 ± 0.022 | 0.855 ± 0.020 | 0.824 ± 0.021 | 0.985 ± 0.003 |
| XGBoost | 0.965 ± 0.003 | 0.792 ± 0.017 | 0.886 ± 0.017 | 0.837 ± 0.013 | 0.989 ± 0.002 |

False positives (legitimate rows flagged, out-of-fold): Random Forest 443 (2.4%), XGBoost 469 (2.6%), Decision Trees ≈ 2.6–2.7%, Logistic Regression 2,703 (14.9%), Naive Bayes 14–42%. Full counts: `reports/baseline_confusion_counts.csv`.

Recall by cheat type (`reports/baseline_recall_by_cheat_type.csv`):

| Model | aimbot | esp | speed |
|---|---|---|---|
| XGBoost | 0.917 | 0.778 | 0.986 |
| Random Forest | 0.893 | 0.713 | 0.990 |

ESP (wallhack) is the hardest type: it raises kills but keeps a normal headshot share, so it looks closest to a strong legitimate player. Speed hacks are easy for the tree models because walking speed per second separates them clearly; Multinomial and Bernoulli NB miss most of them.

**Best untuned course model: Random Forest** (F1 0.824, ROC-AUC 0.985). It has the best F1 and ROC-AUC among the lecture models and the lowest false-positive rate (2.4%). Averaging many trees reduces the overfitting of a single Decision Tree (F1 0.74–0.75, ROC-AUC ≈ 0.85). Linear and Naive Bayes models rank well (ROC-AUC 0.91–0.92 for LR / Gaussian NB) but at threshold 0.5 they flag far too many legitimate players; the classes are not linearly separable in these features and NB's independence assumption does not hold (e.g. kills, damage and headshots are strongly related).

**XGBoost vs Random Forest:** XGBoost is slightly better (F1 0.837 vs 0.824, ROC-AUC 0.989 vs 0.985, recall 0.886 vs 0.855) with a similar false-positive rate. The gap is small and within about one standard deviation, so tuning (Khalifa) decides the final choice.

## Outputs handed off
- `models/*.joblib` (one fitted pipeline per model, not committed) and `models/metadata.json` → Khalifa.
- `reports/baseline_cv_results.csv`, `reports/baseline_confusion_counts.csv`, `reports/baseline_recall_by_cheat_type.csv`.

## How I tested it
- Notebook runs top to bottom; a saved pipeline is reloaded and predicts valid probabilities.
- `pytest tests/test_app_input.py` (input rules, fields match model inputs, saved model accepts an app row).
- Ran the app with `streamlit run app/streamlit_app.py` and checked a normal row, a suspicious row and invalid inputs.

## Limitations
- Scores are untuned baselines; the final model and test-set results come from Khalifa's step.
- Labels mark **injected** rows, not confirmed real cheaters, so scores show how well the model separates injected behaviour, not real-world cheating accuracy.
- A prediction is a risk signal, not proof of cheating.
- Saved pipelines need `build_features` to be importable (`src/features/build.py`) to load outside notebook 02.
