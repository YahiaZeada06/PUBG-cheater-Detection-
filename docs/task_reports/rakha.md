# Task report: synthetic labeling

The pipeline uses the repository's raw `train_V2.csv` from PUBG Finish Placement Prediction. It discards incomplete solo matches, samples whole matches, and creates the train and test splits by match ID. It then injects aimbot, ESP, and speed patterns independently in each split, using seeds 42 and 1042 and a default injection rate of 10%. The injection log records settings, reference statistics, and rule checks. See the [labeling policy](../labeling_policy.md) for the rationale.

## Results

| Split | Player rows | Matches | Injected rows | Aimbot | ESP | Speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 20,123 | 223 | 2,012 | 796 | 698 | 518 |
| Test | 4,935 | 56 | 494 | 188 | 194 | 112 |

The prepared CSVs contain no missing or non-finite values. The splits share zero match IDs and zero player IDs, and neither split has duplicate player IDs. All injected rows passed the game-rule checks. Among original rows, 71 in train and 8 in test had kills but no positive longest kill distance. The report records these source anomalies separately. See the [quality summary and figures](../../reports/data_quality_summary.md) for the breakdown.

## Verification

On December 8, 2026, all three pipeline commands ran against the supplied CSV and all 21 tests passed. Repeating the labeling step with the same seeds produced byte-identical CSVs and injection logs. A separate run using a 5% injection setting produced the expected 1,006 train positives and 247 test positives.

## Limitations

The random forest reached a ROC-AUC of 0.996 and an F1 score of 0.929. The model can learn the same statistical changes the pipeline applied to generate the labels, so these scores describe detection of our simulated patterns. The injection rate and effect sizes are experimental assumptions.

## References

- [PUBG Finish Placement Prediction data](https://www.kaggle.com/c/pubg-finish-placement-prediction/data)
- [Blackburn et al., Cheaters in the Steam Community Gaming Social Network](https://arxiv.org/abs/1112.4915)
- [Galli et al., A Cheating Detection Framework for Unreal Tournament III](https://doi.org/10.1109/cig.2011.6032016)
- [He and Garcia, Learning from Imbalanced Data](https://doi.org/10.1109/tkde.2008.239)
- [scikit-learn GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)
