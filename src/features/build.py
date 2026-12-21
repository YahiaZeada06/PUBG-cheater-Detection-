"""Gameplay inputs shared by training and single-row predictions.

Restored from the ``reusable`` cells of ``notebooks/02_preprocessing_checks.ipynb``
(feature engineering by Yahia). The code is unchanged; it lives in a module so that
saved pipelines can be loaded by the evaluation scripts and the Streamlit app
without running the notebook first. ``tests/test_pipeline_contract.py`` checks that
this module and the notebook stay identical in behaviour.
"""

import numpy as np
import pandas as pd

INPUTS = [
    "kills", "headshotKills", "killStreaks", "damageDealt", "longestKill",
    "walkDistance", "weaponsAcquired", "matchDuration", "winPlacePerc",
]


def build_features(rows):
    """Keep only gameplay values and calculate rates within each row."""
    x = rows[INPUTS].apply(pd.to_numeric, errors="coerce").astype(float)
    x = x.replace([np.inf, -np.inf], np.nan).mask(x < 0)
    x.loc[x["winPlacePerc"] > 1, "winPlacePerc"] = np.nan
    x.loc[x["matchDuration"] == 0, "matchDuration"] = np.nan
    for column in ("headshotKills", "killStreaks"):
        x.loc[x[column] > x["kills"], column] = np.nan

    kills = x["kills"]
    seconds = x["matchDuration"]
    x["headshot_share"] = (x["headshotKills"] / kills.where(kills > 0)).mask(kills == 0, 0)
    x["kills_per_minute"] = 60 * kills / seconds
    x["damage_per_minute"] = 60 * x["damageDealt"] / seconds
    x["walk_m_per_second"] = x["walkDistance"] / seconds
    return x
