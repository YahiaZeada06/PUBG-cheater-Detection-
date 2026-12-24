"""Classification metrics, threshold analysis and false-positive review.

Every function takes true labels and *probabilities* of class 1 (injected /
cheater). Hard predictions are always made explicitly with ``threshold`` so the
reported scores state which decision threshold they used.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)

from src.features.build import build_features

# Metrics reported as mean ± std in the comparison tables (the five required ones first).
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc",
           "pr_auc", "balanced_accuracy", "false_positive_rate"]


def predict_at(y_prob, threshold=0.5):
    """Hard labels from probabilities: 1 when probability >= threshold."""
    return (np.asarray(y_prob) >= threshold).astype(int)


def confusion_counts(y_true, y_pred):
    """Return TN, FP, FN, TP as plain ints (label order 0, 1)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def classification_metrics(y_true, y_prob, threshold=0.5):
    """All evaluation metrics for one set of predictions.

    * accuracy, precision, recall, F1 depend on ``threshold``;
    * ROC-AUC and PR-AUC (average precision) use the probabilities only;
    * false_positive_rate = FP / (FP + TN): share of legitimate rows flagged.
    """
    y_true = np.asarray(y_true)
    y_pred = predict_at(y_prob, threshold)
    counts = confusion_counts(y_true, y_pred)
    negatives = counts["TN"] + counts["FP"]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "false_positive_rate": counts["FP"] / negatives if negatives else 0.0,
        **counts,
        "threshold": threshold,
    }


def summarize_folds(fold_scores, metrics=METRICS):
    """Mean and standard deviation of fold scores, one row per model.

    ``fold_scores`` maps model name -> DataFrame with one row per fold.
    """
    rows = {}
    for name, folds in fold_scores.items():
        rows[name] = {
            **{m: folds[m].mean() for m in metrics},
            **{f"{m}_std": folds[m].std() for m in metrics},
        }
    return pd.DataFrame(rows).T.sort_values(["f1", "roc_auc"], ascending=False)


def threshold_sweep(y_true, y_prob, thresholds=None):
    """Precision, recall, F1 and false-positive rate at many thresholds."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    rows = []
    for t in thresholds:
        m = classification_metrics(y_true, y_prob, t)
        rows.append({k: m[k] for k in ("threshold", "precision", "recall", "f1",
                                       "false_positive_rate", "FP", "FN")})
    return pd.DataFrame(rows)


def best_f1_threshold(y_true, y_prob, max_false_positive_rate=None):
    """Threshold (step 0.01) that maximises F1, optionally under an FPR ceiling.

    Use **out-of-fold training predictions** here, never the held-out test set,
    otherwise the threshold is tuned on the data used to report the final score.
    Ties are broken towards the higher threshold (fewer players flagged).
    """
    sweep = threshold_sweep(y_true, y_prob, np.round(np.arange(0.01, 1.0, 0.01), 2))
    if max_false_positive_rate is not None:
        allowed = sweep[sweep["false_positive_rate"] <= max_false_positive_rate]
        sweep = allowed if not allowed.empty else sweep
    best = sweep.sort_values(["f1", "threshold"], ascending=[False, False]).iloc[0]
    return float(best["threshold"])


def recall_by_group(y_true, y_prob, group, threshold=0.5):
    """Recall (share of injected rows caught) for each value of ``group``.

    ``group`` is analysis-only metadata such as ``cheat_type``; it is never a
    model input. Only positive rows are used.
    """
    y_true = np.asarray(y_true)
    positive = y_true == 1
    caught = pd.Series(predict_at(y_prob, threshold)[positive])
    labels = pd.Series(np.asarray(group)[positive])
    return caught.groupby(labels.to_numpy()).agg(["mean", "size"]).rename(
        columns={"mean": "recall", "size": "injected_rows"})


def severity_bins(severity):
    """Bucket injection severity (0.25-1.0) into three readable bands."""
    return pd.cut(np.asarray(severity, dtype=float), [0.0, 0.5, 0.75, 1.0],
                  labels=["low (0.25-0.5]", "medium (0.5-0.75]", "high (0.75-1.0]"],
                  include_lowest=True).astype(str)


def outcome_labels(y_true, y_prob, threshold=0.5):
    """Name each row TN / FP / FN / TP."""
    y_true = np.asarray(y_true)
    y_pred = predict_at(y_prob, threshold)
    names = np.array(["TN", "FP", "FN", "TP"])
    return names[2 * y_true + y_pred]


def false_positive_profile(X_raw, y_true, y_prob, threshold=0.5):
    """Median engineered gameplay values per outcome (TN, FP, FN, TP).

    Comparing FP with TN and TP shows *why* legitimate players were flagged:
    if FP medians sit close to TP they look like injected rows (strong players);
    the table is the basis of the false-positive discussion in the report.
    """
    features = build_features(X_raw).reset_index(drop=True)
    outcome = outcome_labels(y_true, y_prob, threshold)
    table = features.groupby(outcome).median().T
    table = table.reindex(columns=[c for c in ("TN", "FP", "FN", "TP") if c in table.columns])
    counts = pd.Series(outcome).value_counts()
    table.loc["rows"] = [counts.get(c, 0) for c in table.columns]
    table.index.name = "feature"
    return table
