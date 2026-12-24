"""Tests for the Streamlit app inputs. Run from the repository root: pytest tests/test_app_input.py"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

from inputs import FIELDS, validate  # noqa: E402
from src.features.build import INPUTS  # noqa: E402


def defaults():
    return {name: spec[4] for name, spec in FIELDS.items()}


def test_fields_match_model_inputs():
    assert list(FIELDS) == INPUTS


def test_defaults_are_valid():
    assert validate(defaults()) == []


@pytest.mark.parametrize("change, message", [
    ({"headshotKills": 5, "kills": 2}, "Headshot kills"),
    ({"killStreaks": 5, "kills": 2}, "Kill streaks"),
    ({"winPlacePerc": 1.5}, "Final placement"),
    ({"matchDuration": 0}, "Match length"),
    ({"kills": -1}, "Kills"),
    ({"kills": 2.5}, "whole number"),
])
def test_invalid_inputs_are_rejected(change, message):
    values = {**defaults(), **change}
    errors = validate(values)
    assert errors and any(message in e for e in errors)


def test_missing_field_is_reported():
    values = defaults()
    values.pop("kills")
    assert validate(values) == ["Missing input: kills"]


def test_saved_model_accepts_app_row():
    files = sorted((ROOT / "models").glob("*.joblib"))
    if not files:
        pytest.skip("No saved model yet")
    import __main__
    from src.features.build import build_features
    __main__.build_features = build_features
    model = joblib.load(files[0])
    probability = model.predict_proba(pd.DataFrame([defaults()])[INPUTS])[0, 1]
    assert 0 <= probability <= 1


@pytest.mark.parametrize("name", list(__import__("inputs").EXAMPLES))
def test_examples_are_valid(name):
    from inputs import EXAMPLES
    assert list(EXAMPLES[name]) == INPUTS
    assert validate(EXAMPLES[name]) == []
