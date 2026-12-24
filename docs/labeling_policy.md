# Synthetic labeling policy

## What the label means

The source data records player statistics. The pipeline sets is_cheater to 1 for rows it modifies and to 0 for rows it leaves as provided. High skill alone never triggers injection, so strong original players stay as challenging negative examples. Any real cheating already present in the source can introduce label noise.

## Cheat types and affected columns

| Type | Affected columns | Rationale |
| --- | --- | --- |
| aimbot | kills, headshotKills, longestKill, damageDealt, killStreaks, killPlace, winPlacePerc | Aim assistance is modeled as more kills, a larger share of headshots, and longer kills. |
| ESP | kills, headshotKills, damageDealt, killStreaks, killPlace, winPlacePerc | Better awareness is modeled as more kills with roughly the original headshot share. |
| speed | walkDistance, weaponsAcquired, winPlacePerc | Faster movement is modeled as higher walking distance and slightly more loot. |

Aimbot, ESP, and speed account for approximately 40%, 35%, and 25% of injected rows by default. The sources in the task report motivate the categories and experimental design. The mix and numerical effects are assumptions for this experiment.

## Injection rate

The default marks 10% of rows in each split. This keeps the classes imbalanced while providing examples of each type. The rate is configurable in configs/experiments.yaml and does not estimate a real PUBG cheating rate.

## Severity

Each injected row draws its own severity uniformly between 0.25 and 1.0. Combat and movement changes use reference statistics computed from the clean split, chiefly the 99th percentile. Varying severity produces a range of changes, including subtler examples.

## Consistency rules

Headshots and kill streaks can never exceed kills. A solo player's kills are limited by the number of opponents, and a row with kills needs a positive longest kill distance. Combat changes use a damage floor of roughly 100 damage per kill. Win placement stays between 0 and 1, and kill placement stays at least 1. The speed adjustment caps increases at 2.5 times the clean reference speed while preserving original values already above that cap. The report separates preexisting source violations from injected rows. The labeling step stops if a modified row fails a game-rule check.

## Train and test isolation

Preparation drops incomplete solo matches, samples complete matches, and splits by matchId before injection. Each split calculates reference statistics independently and uses its own seed, 42 for training and 1042 for test by default. The labeling step checks for shared matches and duplicate player IDs.

## Evaluation and limits

Baseline models exclude identifiers, the label, and all injection metadata from their inputs. They can still learn the patterns used to generate the labels, so high scores describe detection of simulated changes. The experiment models one cheat type per row, does not recompute overall match rankings, and has no aim or movement time series. Real-world detection would require separately verified labels.

See the task report for the run results and references.
