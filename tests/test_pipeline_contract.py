"""The restored modules must behave exactly like notebook 02 (the team's source)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import build
from src import preprocessing
from tests.fake_data import make_fake_train_v2

NOTEBOOK = Path(__file__).parents[1] / "notebooks/02_preprocessing_checks.ipynb"


def notebook_namespace():
    namespace = {}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if "reusable" in cell["metadata"].get("tags", []):
            exec("".join(cell["source"]), namespace)
    return namespace


def test_modules_match_notebook_02():
    nb = notebook_namespace()
    rows = make_fake_train_v2()
    rows.loc[0, ["kills", "matchDuration"]] = [0, 0]
    rows.loc[1, "damageDealt"] = np.inf
    assert build.INPUTS == nb["INPUTS"]
    pd.testing.assert_frame_equal(build.build_features(rows), nb["build_features"](rows))
    for nonnegative in (False, True):
        ours = preprocessing.make_preprocessor(nonnegative).fit(rows).transform(rows)
        theirs = nb["make_preprocessor"](nonnegative).fit(rows).transform(rows)
        np.testing.assert_array_equal(ours, theirs)
    labels = [0, 0, 0, 1]
    np.testing.assert_array_equal(preprocessing.training_weights(labels),
                                  nb["training_weights"](labels))
