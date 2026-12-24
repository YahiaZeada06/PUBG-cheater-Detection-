"""Verify preparation, split isolation and synthetic label quality."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.inject import consistency_violations, inject_cheats, reference_stats
from src.data.prepare import prepare, sample_whole_matches, split_by_match
from tests.fake_data import make_fake_train_v2


@pytest.fixture(scope="module")
def config():
    return load_config(Path(__file__).resolve().parents[1] / "configs/experiments.yaml")


@pytest.fixture(scope="module")
def raw():
    return make_fake_train_v2()


@pytest.fixture(scope="module")
def parts(raw, config):
    return prepare(raw, config)


@pytest.fixture(scope="module")
def labeled(parts, config):
    injection = config["injection"]
    return (
        inject_cheats(parts[0], injection, config["seed"]),
        inject_cheats(parts[1], injection, config["seed"] + injection["test_seed_offset"]),
    )


@pytest.mark.parametrize("missing_column", ["winPlacePerc", "matchType", "matchId"])
def test_prepare_drops_incomplete_matches_and_filters_modes(raw, config, missing_column):
    data = raw.copy()
    bad_row = data.index[0]
    bad_match = data.at[bad_row, "matchId"]
    duo_match = data["matchId"].iloc[-1]
    data.loc[data["matchId"].eq(duo_match), "matchType"] = "duo"
    data.at[bad_row, missing_column] = None
    combined = pd.concat(prepare(data, config))
    assert not combined.isna().any().any()
    assert duo_match not in set(combined["matchId"])
    if missing_column == "matchId":
        # A row with no match ID cannot be associated with its match.
        assert data.at[bad_row, "Id"] not in set(combined["Id"])
    else:
        assert bad_match not in set(combined["matchId"])


def test_sampling_keeps_whole_matches(raw):
    selected = sample_whole_matches(raw, target_rows=205, seed=42)
    assert len(selected) >= 205
    sizes = selected.groupby("matchId").size()
    pd.testing.assert_series_equal(sizes, raw.groupby("matchId").size().loc[sizes.index])


def test_split_is_reproducible_and_by_match(raw, parts, config):
    train, test = parts
    assert set(train["matchId"]).isdisjoint(test["matchId"])
    assert set(train["Id"]).isdisjoint(test["Id"])
    assert set(train["Id"]) | set(test["Id"]) == set(raw["Id"])
    assert test["matchId"].nunique() == round(raw["matchId"].nunique() * config["split"]["test"])
    for first, second in zip(parts, prepare(raw, config)):
        pd.testing.assert_frame_equal(first, second)


def test_split_requires_two_matches(raw):
    one_match = raw[raw["matchId"].eq(raw.at[0, "matchId"])]
    with pytest.raises(ValueError, match="two complete solo matches"):
        split_by_match(one_match, test_size=0.2, seed=42)


def test_no_shared_matches_after_injection(labeled):
    train, test = labeled
    assert set(train["matchId"]).isdisjoint(test["matchId"])


def test_injection_is_reproducible(parts, labeled, config):
    train = parts[0]
    injection = config["injection"]
    pd.testing.assert_frame_equal(labeled[0], inject_cheats(train, injection, config["seed"]))
    changed = inject_cheats(train, injection, config["seed"] + injection["test_seed_offset"])
    assert not labeled[0]["is_cheater"].equals(changed["is_cheater"])


@pytest.mark.parametrize("part", [0, 1])
def test_labels_count_and_metadata(parts, labeled, config, part):
    output = labeled[part]
    injection = config["injection"]
    positive = output["is_cheater"].eq(1)
    assert set(output["is_cheater"]) == {0, 1}
    assert positive.sum() == round(len(parts[part]) * injection["cheater_ratio"])
    assert output["source_id"].eq("injected").equals(positive)
    assert output["cheat_type"].ne("none").equals(positive)
    assert set(output.loc[positive, "cheat_type"]) == set(injection["type_mix"])
    severity = output.loc[positive, "cheat_severity"]
    assert severity.between(injection["severity"]["low"], injection["severity"]["high"]).all()
    assert severity.nunique() > 10
    assert output.loc[~positive, "cheat_severity"].eq(0).all()


@pytest.mark.parametrize("part", [0, 1])
def test_rows_and_match_metadata_are_preserved(parts, labeled, part):
    source, output = parts[part], labeled[part]
    original_rows = output["is_cheater"].eq(0)
    metadata = ["Id", "groupId", "matchId", "matchType", "matchDuration", "numGroups"]
    pd.testing.assert_frame_equal(output[metadata], source[metadata])
    pd.testing.assert_frame_equal(output.loc[original_rows, source.columns], source.loc[original_rows])
    assert output["Id"].is_unique


@pytest.mark.parametrize("part", [0, 1])
def test_consistency_and_finite_values(labeled, part):
    output = labeled[part]
    assert not output.isna().any().any()
    assert np.isfinite(output.select_dtypes("number").to_numpy()).all()
    assert not any(consistency_violations(output).values())
    combat = output[output["cheat_type"].isin(["aimbot", "esp"])]
    assert (combat["damageDealt"] >= 90 * combat["kills"]).all()


@pytest.mark.parametrize("part", [0, 1])
def test_performance_increases_and_speed_is_capped(parts, labeled, config, part):
    source, output = parts[part], labeled[part]
    adjusted = ["kills", "headshotKills", "damageDealt", "walkDistance", "longestKill",
                "weaponsAcquired", "winPlacePerc"]
    assert (output[adjusted] >= source[adjusted]).all().all()
    speeds = output["cheat_type"].eq("speed")
    injection = config["injection"]
    reference = reference_stats(source, injection["reference_quantile"])["speed_q"]
    cap = reference * injection["speed_cap_multiplier"] * source.loc[speeds, "matchDuration"]
    allowed = np.maximum(cap, source.loc[speeds, "walkDistance"])
    assert (output.loc[speeds, "walkDistance"] <= allowed + 1e-6).all()


def test_configured_speed_cap_preserves_existing_extremes(raw, config):
    injection = {
        **config["injection"],
        "cheater_ratio": 1,
        "type_mix": {"aimbot": 0, "esp": 0, "speed": 1},
        "speed_cap_multiplier": 1.1,
    }
    source = raw.copy()
    source.loc[0, "walkDistance"] = 100_000
    output = inject_cheats(source, injection, seed=42)
    assert output.loc[0, "walkDistance"] == source.loc[0, "walkDistance"]
    cap = reference_stats(source, injection["reference_quantile"])["speed_q"] * 1.1
    assert (output.loc[1:, "walkDistance"] / output.loc[1:, "matchDuration"] <= cap + 1e-6).all()


@pytest.mark.parametrize("overrides", [
    {"type_mix": {"aimbot": 0.5, "esp": 0.5, "speed": 0.5}},
    {"cheater_ratio": 2},
])
def test_invalid_injection_config_is_rejected(raw, config, overrides):
    with pytest.raises(ValueError):
        inject_cheats(raw, {**config["injection"], **overrides}, seed=42)


def test_missing_input_column_is_rejected(raw, config):
    with pytest.raises(ValueError, match="missing columns"):
        inject_cheats(raw.drop(columns="kills"), config["injection"], seed=42)


def test_zero_ratio_leaves_original_rows_unlabeled(raw, config):
    output = inject_cheats(raw, {**config["injection"], "cheater_ratio": 0}, seed=42)
    assert not output["is_cheater"].any()
    pd.testing.assert_frame_equal(output[raw.columns], raw)
