# Yahia — feature engineering

[the shared notebook](../../notebooks/02_preprocessing_checks.ipynb) calculates four indicators for one player in one
completed match. Training and the app can pass the same nine fields to the
pipeline. Column order is set by `INPUTS`.

| Required field | Meaning |
| --- | --- |
| kills | Total kills |
| headshotKills | Kills by headshot |
| killStreaks | Largest short sequence of kills |
| damageDealt | Total damage |
| longestKill | Longest kill distance in metres |
| walkDistance | Distance on foot in metres |
| weaponsAcquired | Weapons collected |
| matchDuration | Match length in seconds |
| winPlacePerc | Final placement fraction from 0 to 1 |

The function keeps these fields and adds the following columns.

| Column | Calculation | Interpretation |
| --- | --- | --- |
| headshot_share | headshotKills / kills | Fraction of kills made by headshot, set to 0 for zero kills |
| kills_per_minute | 60 × kills / matchDuration | Kill frequency over the match |
| damage_per_minute | 60 × damageDealt / matchDuration | Damage relative to match length |
| walk_m_per_second | walkDistance / matchDuration | Distance on foot relative to match length |

For example, 4 kills including 3 headshots, 400 damage and 360 metres on foot
in 120 seconds give 0.75, 2, 200 and 3 respectively. The denominator is the
full match duration. It cannot tell us actual time alive or running speed.

## Edge cases

Nonnumeric, infinite and negative inputs become missing. The same applies to
placement above 1, headshots or streaks above kills, and zero duration.
Invalid duration leaves all three time rates missing for the training-fitted
imputer. I kept zero longest-kill distances even with positive kills because
the source does not explain those 71 training and 8 test records.

Only the listed gameplay fields enter the calculation. IDs, mode, labels,
source and injection details cannot become predictors. No feature needs
other players' records. A high rate alone does not prove cheating.

Run `python -m pytest -q tests/test_features.py` to check the worked example,
zero denominators, metadata exclusion, scaling, weighting and split validation.
