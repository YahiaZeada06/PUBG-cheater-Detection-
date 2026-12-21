"""Tests for the evaluation step (Khalifa)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier

from src.evaluation.evaluate import cross_validate_oof, markdown_table
from src.evaluation.metrics import (best_f1_threshold, classification_metrics,
                                    false_positive_profile, outcome_labels, recall_by_group,
                                    severity_bins, threshold_sweep)
from src.models.balanced import BalancedClassifier
from src.models.baselines import MODEL_INFO, make_baseline_models, make_pipeline
from tests.fake_data import make_fake_train_v2


def fake_labeled(n_matches=30, seed=1):
    rows = make_fake_train_v2(n_matches=n_matches, seed=seed)
    rng = np.random.default_rng(seed)
    y = (rng.random(len(rows)) < 0.15).astype(int)
    rows.loc[y == 1, "kills"] += 6           # give positives a learnable signal
    rows.loc[y == 1, "headshotKills"] = rows.loc[y == 1, "kills"]
    rows.loc[y == 1, "damageDealt"] += 600
    return rows, pd.Series(y, name="is_cheater"), rows["matchId"]


def test_metrics_on_known_example():
    y = np.array([0, 0, 0, 0, 1, 1])
    prob = np.array([0.1, 0.2, 0.6, 0.3, 0.8, 0.4])
    m = classification_metrics(y, prob, 0.5)
    assert (m["TN"], m["FP"], m["FN"], m["TP"]) == (3, 1, 1, 1)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)
    assert m["false_positive_rate"] == pytest.approx(0.25)
    assert m["roc_auc"] == pytest.approx(7 / 8)
    # A lower threshold catches the second positive and adds no new false positive.
    assert classification_metrics(y, prob, 0.35)["recall"] == 1.0


def test_outcomes_and_group_recall():
    y = np.array([0, 0, 1, 1, 1])
    prob = np.array([0.1, 0.9, 0.9, 0.2, 0.7])
    assert outcome_labels(y, prob).tolist() == ["TN", "FP", "TP", "FN", "TP"]
    table = recall_by_group(y, prob, ["none", "none", "aimbot", "aimbot", "speed"])
    assert table.loc["aimbot", "recall"] == 0.5 and table.loc["speed", "recall"] == 1.0
    assert "none" not in table.index            # negatives are ignored
    assert severity_bins([0.25, 0.6, 1.0]).tolist() == [
        "low (0.25-0.5]", "medium (0.5-0.75]", "high (0.75-1.0]"]


def test_threshold_selection_prefers_best_f1_and_respects_fpr_cap():
    y = np.array([0] * 8 + [1] * 2)
    prob = np.array([0.05, 0.1, 0.1, 0.2, 0.2, 0.3, 0.45, 0.62, 0.6, 0.9])
    best = best_f1_threshold(y, prob)
    assert classification_metrics(y, prob, best)["f1"] == threshold_sweep(
        y, prob, np.round(np.arange(0.01, 1.0, 0.01), 2))["f1"].max()
    capped = best_f1_threshold(y, prob, max_false_positive_rate=0.0)
    assert classification_metrics(y, prob, capped)["false_positive_rate"] == 0.0


class _RecordWeights(ClassifierMixin, BaseEstimator):
    def fit(self, X, y, sample_weight=None):
        self.weights_ = sample_weight
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


def test_balanced_classifier_gives_equal_class_totals_on_each_fit():
    y = np.array([0] * 9 + [1] * 3)
    model = BalancedClassifier(_RecordWeights()).fit(np.zeros((12, 1)), y)
    w = model.estimator_.weights_
    assert w[y == 0].sum() == pytest.approx(w[y == 1].sum())
    assert model.estimator is not model.estimator_      # the template is never fitted


def test_cross_validation_keeps_matches_together_and_covers_every_row():
    X, y, groups = fake_labeled()
    pipeline = make_pipeline("Decision Tree (Gini)")
    folds, oof = cross_validate_oof(pipeline, X, y, groups, n_splits=3)
    assert len(folds) == 3 and oof.shape == (len(y),)
    assert ((oof >= 0) & (oof <= 1)).all()
    assert folds["f1"].mean() > 0.5               # the injected signal is learnable


def test_baseline_registry_matches_notebook_03():
    models = make_baseline_models()
    assert list(models) == list(MODEL_INFO)
    assert len(models) == 8
    nb = models["Multinomial NB"].named_steps["prep"].named_steps["scale"]
    assert type(nb).__name__ == "MinMaxScaler"
    X, y, _ = fake_labeled(n_matches=12)
    for name, model in models.items():
        prob = model.fit(X, y).predict_proba(X.head(3))[:, 1]
        assert prob.shape == (3,), name


def test_false_positive_profile_columns():
    X, y, _ = fake_labeled(n_matches=8)
    prob = np.where(y == 1, 0.9, 0.1)
    prob[0] = 0.95 if y.iloc[0] == 0 else prob[0]
    table = false_positive_profile(X, y, prob)
    assert "headshot_share" in table.index and "rows" in table.index
    assert set(table.columns) <= {"TN", "FP", "FN", "TP"}


def test_dummy_classifier_has_chance_auc():
    X, y, groups = fake_labeled()
    from sklearn.pipeline import Pipeline
    from src.preprocessing import make_preprocessor
    dummy = Pipeline([("prep", make_preprocessor()),
                      ("classifier", DummyClassifier(strategy="prior"))])
    folds, _ = cross_validate_oof(dummy, X, y, groups, n_splits=3)
    assert folds["roc_auc"].mean() == pytest.approx(0.5)
    assert folds["recall"].mean() == 0.0


def test_markdown_table():
    text = markdown_table(pd.DataFrame({"f1": [0.81234]}, index=["RF"]))
    assert "| RF | 0.812 |" in text
