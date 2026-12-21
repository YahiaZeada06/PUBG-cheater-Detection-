"""Small, deterministic player tables for tests only."""

import numpy as np
import pandas as pd


def make_fake_train_v2(n_matches=40, seed=5):
    rng = np.random.default_rng(seed)
    match_ids = np.repeat(np.arange(n_matches), rng.integers(16, 24, n_matches))
    n_rows = len(match_ids)
    groups = np.bincount(match_ids)[match_ids]
    kills = rng.poisson(1, n_rows)
    player_ids = [f"player-{i}" for i in range(n_rows)]
    return pd.DataFrame({
        "Id": player_ids,
        "groupId": player_ids,
        "matchId": [f"match-{i}" for i in match_ids],
        "matchType": np.where(match_ids % 2, "solo-fpp", "solo"),
        "kills": kills,
        "headshotKills": rng.binomial(kills, 0.2),
        "killStreaks": (kills > 0).astype(int),
        "damageDealt": 100.0 * kills + rng.uniform(0, 80, n_rows),
        "longestKill": np.where(kills > 0, rng.uniform(5, 90, n_rows), 0.0),
        "walkDistance": rng.uniform(300, 2600, n_rows),
        "weaponsAcquired": rng.integers(1, 6, n_rows),
        "killPlace": rng.integers(1, 16, n_rows),
        "winPlacePerc": rng.uniform(0, 1, n_rows),
        "matchDuration": rng.integers(1000, 1400, n_matches)[match_ids],
        "numGroups": groups,
    })
