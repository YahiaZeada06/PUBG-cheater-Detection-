import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from tests.fake_data import make_fake_train_v2


# Load just the definitions so tests can run without the labeled CSVs.
notebook = Path(__file__).parents[1] / "notebooks/02_preprocessing_checks.ipynb"
for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
    if "reusable" in cell["metadata"].get("tags", []):
        exec("".join(cell["source"]), globals())


def test_gameplay_rates_and_metadata():
    rows = make_fake_train_v2().head(2)
    rows["is_cheater"] = [0, 1]
    rows["source_id"] = ["original", "injected"]
    rows["cheat_type"] = "none"
    rows["cheat_severity"] = 0
    rows.loc[0, ["kills", "headshotKills", "damageDealt", "walkDistance", "matchDuration"]] = [
        4, 3, 400, 360, 120
    ]
    rows.loc[1, ["kills", "headshotKills", "matchDuration"]] = 0
    x = build_features(rows)
    assert list(x) == INPUTS + [
        "headshot_share", "kills_per_minute", "damage_per_minute", "walk_m_per_second"
    ]
    assert x.iloc[0, -4:].tolist() == [0.75, 2, 200, 3]
    assert x.loc[1, "headshot_share"] == 0
    assert x.iloc[1, -3:].isna().all()


@pytest.mark.parametrize("nonnegative", [False, True])
def test_inference_uses_training_statistics(nonnegative):
    rows = make_fake_train_v2()
    prep = make_preprocessor(nonnegative)
    prep.fit(rows)
    test = rows.head(1).copy()
    test["damageDealt"] = np.inf
    test["matchDuration"] = 0
    test["walkDistance"] = 1e7
    test["kills"] = -1
    result = prep.transform(test)
    assert result.shape == (1, 13)
    assert np.isfinite(result).all()
    assert prep["impute"].statistics_[0] == rows["kills"].median()
    if nonnegative:
        assert result.min() >= 0 and result.max() <= 1
    else:
        assert result[0, 0] == 0


def test_balanced_training_weights():
    weights = training_weights([0, 0, 0, 1])
    assert weights[:3].sum() == pytest.approx(weights[3])


def test_split_checks(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "paths": {"processed_dir": str(tmp_path)}, "features_excluded": ["Id", "is_cheater"]
    }))
    rows = make_fake_train_v2(n_matches=2)
    rows["is_cheater"] = rows.index % 2
    train, test = [part.copy() for _, part in rows.groupby("matchId")]
    train.to_csv(tmp_path / "train_labeled.csv", index=False)
    path = tmp_path / "test_labeled.csv"
    test.to_csv(path, index=False)
    assert list(load_splits(config)[0][0]) == INPUTS
    for column, value, error in [
        ("matchId", train.iloc[0]["matchId"], "Shared match"),
        ("Id", train.iloc[0]["Id"], "duplicate"),
        ("is_cheater", 2, "binary"),
    ]:
        test.assign(**{column: value}).to_csv(path, index=False)
        with pytest.raises(ValueError, match=error):
            load_splits(config)
