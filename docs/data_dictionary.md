# Data dictionary

One row represents one player in one solo match from the PUBG Finish Placement Prediction dataset. Original columns follow the competition data description.

| Original column | Meaning |
| --- | --- |
| Id | Unique identifier for the player row |
| groupId | Team identifier within the match |
| matchId | Match identifier used for the train/test split |
| assists | Enemies this player damaged that teammates killed |
| boosts | Boost items used |
| damageDealt | Total damage dealt |
| DBNOs | Enemies knocked down |
| headshotKills | Kills by headshot |
| heals | Healing items used |
| killPlace | Placement by kills within the match |
| killPoints | External ranking based on kills |
| kills | Enemies killed |
| killStreaks | Most kills in a short time |
| longestKill | Distance of the longest kill in meters |
| matchDuration | Match duration in seconds |
| matchType | Game mode, such as solo or solo-fpp |
| maxPlace | Worst placement recorded in the match data |
| numGroups | Number of groups recorded in the match |
| rankPoints | External ranking points |
| revives | Teammates revived |
| rideDistance | Distance traveled in vehicles in meters |
| roadKills | Kills made from a vehicle |
| swimDistance | Distance swum in meters |
| teamKills | Teammates killed |
| vehicleDestroys | Vehicles destroyed |
| walkDistance | Distance traveled on foot in meters |
| weaponsAcquired | Weapons picked up |
| winPoints | External ranking based on wins |
| winPlacePerc | Fractional match placement, from 0 for last to 1 for first |

| Added column | Meaning | Model use |
| --- | --- | --- |
| is_cheater | Simulated label, 1 for injected and 0 for original | Target |
| source_id | original or injected | Excluded |
| cheat_type | none, aimbot, esp, or speed | Excluded |
| cheat_severity | 0 for original rows and the configured severity for injected rows | Excluded |

The report computes headshot share as headshot kills divided by kills among players with kills. It computes walking speed as distance on foot divided by match duration. These helpers appear only in the report.

Source: [PUBG Finish Placement Prediction data](https://www.kaggle.com/c/pubg-finish-placement-prediction/data).
