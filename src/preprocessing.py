"""Load the existing match split and prepare inputs inside each training fold.

Restored from the ``reusable`` cells of ``notebooks/02_preprocessing_checks.ipynb``
(preprocessing by Mohtady). The functions are unchanged; only ``ROOT`` is derived
from this file instead of the notebook's working directory.
"""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, RobustScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.config import load_config
from src.data.prepare import ID_DTYPES
from src.features.build import INPUTS, build_features

ROOT = Path(__file__).resolve().parents[1]


def load_splits(config="configs/experiments.yaml"):
    """Return (gameplay, labels, match groups) for train and test, in order."""
    cfg = load_config(ROOT / config)
    folder = ROOT / cfg["paths"]["processed_dir"]
    if set(INPUTS).intersection(cfg["features_excluded"]):
        raise ValueError("A gameplay input is excluded by the configuration")

    train, test = [
        pd.read_csv(folder / f"{part}_labeled.csv", dtype=ID_DTYPES)
        for part in ("train", "test")
    ]
    ids = pd.concat([train["Id"], test["Id"]])
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Missing or duplicate player row ID")
    if set(train["matchId"]).intersection(test["matchId"]):
        raise ValueError("Shared match between train and test")

    splits = []
    for part in (train, test):
        if part.empty or part["matchId"].isna().any():
            raise ValueError("Empty split or missing match ID")
        if not part["is_cheater"].isin([0, 1]).all():
            raise ValueError("Expected binary labels")
        splits.append((part[INPUTS], part["is_cheater"], part["matchId"]))
    return tuple(splits)


def make_preprocessor(nonnegative=False):
    """Fit only on training rows. Use nonnegative=True for MultinomialNB."""
    return Pipeline([
        ("features", FunctionTransformer(build_features)),
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", MinMaxScaler(clip=True) if nonnegative else RobustScaler()),
    ])


def training_weights(labels):
    """Give each class equal total weight within the current training set."""
    return compute_sample_weight("balanced", labels)


if __name__ == "__main__":
    (X_train, y_train, train_groups), (X_test, y_test, test_groups) = load_splits()
    for name, y, groups in [("Train:", y_train, train_groups), ("Test:", y_test, test_groups)]:
        print(name, f"{len(y):,} rows, {groups.nunique()} matches, {y.mean():.2%} injected")
