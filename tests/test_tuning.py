"""Tests for hyperparameter tuning and model selection (Khalifa)."""

import numpy as np
import pandas as pd
import pytest

from src.models.baselines import COURSE_MODELS, MODEL_INFO, make_pipeline
from src.models.tune import (PREFIX, best_row, clean_params, false_positive_rate,
                             grid_size, load_tuning_config, param_grid, plot_validation_curve,
                             select_models,
                             tidy_results, tune_model)
from tests.test_evaluation import fake_labeled


@pytest.fixture(scope="module")
def cfg():
    return load_tuning_config()


def test_every_model_has_a_valid_grid(cfg):
    X, y, _ = fake_labeled(n_matches=6)
    assert set(cfg["grids"]) == set(MODEL_INFO)
    for name in MODEL_INFO:
        grid = param_grid(name, cfg)
        assert grid_size(grid) >= 2, name
        valid = make_pipeline(name).get_params()
        for sub in grid:
            for key in sub:
                assert key.startswith(PREFIX) and key in valid, (name, key)
            for end in (0, -1):          # sklearn validates values at fit time
                params = {key: values[end] for key, values in sub.items()}
                make_pipeline(name).set_params(**params).fit(X, y)


def test_cv_settings_match_the_baseline_protocol(cfg):
    assert cfg["cv"] == {"splitter": "GroupKFold", "n_splits": 5}
    assert cfg["refit_metric"] in cfg["scoring"]


def test_false_positive_rate_scorer():
    class Fixed:
        def predict(self, X):
            return np.array([1, 0, 0, 1, 1])
    y = np.array([0, 0, 0, 1, 1])
    assert false_positive_rate(Fixed(), None, y) == pytest.approx(1 / 3)


def test_grid_search_runs_with_groups_and_returns_a_usable_pipeline(tmp_path):
    X, y, groups = fake_labeled(n_matches=20)
    cfg = {"cv": {"n_splits": 3}, "scoring": ["f1", "roc_auc", "average_precision"],
           "refit_metric": "f1",
           "grids": {"Decision Tree (Gini)": {"max_depth": [2, None], "min_samples_leaf": [1, 5]}}}
    search = tune_model("Decision Tree (Gini)", X, y, groups, cfg, n_jobs=1)
    assert len(search.cv_results_["params"]) == 4
    row = best_row(search)
    assert {"f1", "f1_std", "roc_auc", "pr_auc", "false_positive_rate", "train_f1"} <= set(row)
    assert 0 <= row["false_positive_rate"] <= 1
    prob = search.best_estimator_.predict_proba(X.head(4))[:, 1]
    assert prob.shape == (4,)
    params = clean_params(search.best_params_)
    assert set(params) == {"max_depth", "min_samples_leaf"}
    table = tidy_results(search)
    assert table["rank_test_f1"].iloc[0] == 1 and "max_depth" in table
    # Validation curve copes with None among numeric values (max_depth=None).
    assert plot_validation_curve(search, "max_depth", tmp_path / "v.png", "DT").exists()


def test_selection_rule():
    summary = pd.DataFrame({"f1": [0.86, 0.85, 0.80]},
                           index=["XGBoost", "Random Forest", "Decision Tree (Gini)"])
    assert select_models(summary) == ("XGBoost", "Random Forest")
    summary = summary.drop(index="XGBoost")
    assert select_models(summary) == ("Random Forest", "Random Forest")
    assert "XGBoost" not in COURSE_MODELS
