# Mohtady — preprocessing

My assignment was to prepare the labeled solo matches for classification and
keep the held-out matches separate. I implemented the reusable pipeline in
[the shared notebook](../../notebooks/02_preprocessing_checks.ipynb). [Yahia's feature engineering notes](yahia.md) explain
the nine inputs and four calculated columns.

## Reproduce the check

Run these commands from the repository root. Skip the first two if the team
has already generated the labeled CSVs.

```sh
python -m src.data.prepare
python -m src.data.run_labeling
python -m pytest -q
```

The existing preparation step samples complete solo matches from
`data/raw/train_V2.csv` and splits by match before injection. I reused
`train_labeled.csv` and `test_labeled.csv` in `data/processed/`. The loader
rejects empty splits, missing or repeated row IDs, missing or shared match IDs,
and missing or nonbinary labels. A row ID cannot establish whether the same
person played in different matches.

## How to use it in training

From a notebook in the same folder, run `%run ./02_preprocessing_checks.ipynb` first.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


model = Pipeline([
    ("prep", make_preprocessor()),
    ("classifier", LogisticRegression(max_iter=1000)),
])
model.fit(X_train, y_train, classifier__sample_weight=weights)
```

Keep preprocessing inside the model pipeline during cross-validation. Use
grouped folds with `groups` as the match IDs. For classifiers that support
`class_weight="balanced"`, use that option alone to recalculate weights on
each fit. Otherwise call `training_weights` on each training fold's labels
and pass the result to a classifier that accepts sample weights. Leave
validation and test frequencies unchanged.

All selected fields are numeric. The configuration excludes the only game
mode field, so no categorical encoding is needed. The pipeline fills missing
values with training medians and scales by the median and interquartile
range. This reduces the influence of extremes on scaling while retaining
unusual gameplay. A completely missing training column is filled with zero.
For MultinomialNB, use `make_preprocessor(nonnegative=True)` for values
clipped to [0, 1]. These continuous rates are not event counts. BernoulliNB
requires binary indicators and can threshold the default scaled values at zero.

## Results and limits

The check produced 20,123 training rows from 223 matches and 4,935 test rows
from 56 matches, each with 13 columns. The 18,111 original and 2,012 injected
training rows received equal total weight of 10,061.5 per class. The check
keeps arrays in memory so later folds can fit their own preprocessing.
All 26 tests passed, including split validation and single-row inference.

The labels describe synthetic injection. Original rows have no verified
legitimacy status. These data support testing the simulation only.
