# PUBG cheater detection: synthetic labeling

Place the PUBG competition `train_V2.csv` at `data/raw/train_V2.csv`. Run these commands from the project root.

```sh
python -m pip install -r requirements.txt
python -m src.data.prepare
python -m src.data.run_labeling
python -m src.data.quality_report
python -m pytest tests -v
```

Settings and seeds are in `configs/experiments.yaml`. Preparation discards solo matches with missing values, samples whole matches, and assigns each match to one split. If you already have prepared files, put them at `data/interim/train_part.csv` and `data/interim/test_part.csv` and start with the labeling step.

The labeled CSVs and injection log are written to `data/processed`. The quality summary and plots are written to `reports`. The interim and labeled CSVs are generated locally and ignored by Git. See `docs/labeling_policy.md` for the assumptions behind the synthetic labels.

## Evaluation and hyperparameter tuning

After the labeled CSVs exist in `data/processed/` (see above):

```sh
python -m src.evaluation.evaluate   # cross-validated evaluation of the 8 baseline models (~40 s)
python -m src.models.tune           # GridSearchCV, model selection, one-time test evaluation, model export (~15 min)
```

Results: `reports/evaluation/baseline_evaluation.md`, `reports/tuning/tuning_report.md` and
`reports/results_summary.md`. Notebooks `04_evaluation.ipynb` and `05_hyperparameter_tuning.ipynb`
show the same results. The exported pipeline is `models/final_model.joblib` with
`models/final_metadata.json` (inputs, decision threshold, scores).
