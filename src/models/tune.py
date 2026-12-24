"""Hyperparameter tuning, model selection and final export (Khalifa).

Steps (run ``python -m src.models.tune`` from the repository root):

1. ``GridSearchCV`` for each of the eight pipelines of notebook 03, with the grids
   in ``configs/tuning.yaml``. Folds are ``GroupKFold(5)`` grouped by ``matchId``
   (the same folds as the baselines); preprocessing and balanced weights are
   refitted inside every fold. Refit metric: mean CV F1.
2. Select the final model (highest tuned CV F1) and the best course model
   (highest tuned CV F1 among lecture classifiers, a fallback in case XGBoost is
   not accepted for the bonus).
3. Choose the decision threshold from out-of-fold *training* predictions.
4. Evaluate the selected pipelines **once** on the held-out test matches.
5. Save ``models/final_model.joblib`` (+ metadata for the Streamlit app) and
   write the reports.
"""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
import matplotlib.pyplot as plt
import yaml
from sklearn.model_selection import GridSearchCV

from src.evaluation import plots
from src.evaluation.evaluate import (EVAL_DIR, FIG_DIR, cross_validate_oof, evaluate_on_test,
                                     group_folds, markdown_table)
from src.evaluation.metrics import (best_f1_threshold, classification_metrics,
                                    confusion_counts, threshold_sweep)
from src.features.build import INPUTS
from src.models.baselines import COURSE_MODELS, MODEL_INFO, make_pipeline, slug
from src.preprocessing import ROOT, load_splits

CONFIG = ROOT / "configs" / "tuning.yaml"
TUNING_DIR = ROOT / "reports" / "tuning"
TUNING_FIG_DIR = ROOT / "reports" / "figures" / "tuning"
MODELS_DIR = ROOT / "models"
PREFIX = "classifier__estimator__"
SCORER_NAMES = {"average_precision": "pr_auc"}   # sklearn scorer -> report name
ENGINEERED = ["headshot_share", "kills_per_minute", "damage_per_minute", "walk_m_per_second"]


def false_positive_rate(estimator, X, y):
    """Scorer: share of legitimate rows flagged at threshold 0.5 (lower is better)."""
    return confusion_counts(y, estimator.predict(X))["FP"] / max(int((np.asarray(y) == 0).sum()), 1)


def load_tuning_config(path=CONFIG):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def param_grid(name, cfg):
    """Grid for ``name`` with pipeline prefixes (a list of sub-grids)."""
    grids = cfg["grids"][name]
    grids = grids if isinstance(grids, list) else [grids]
    return [{PREFIX + k: list(v) for k, v in grid.items()} for grid in grids]


def grid_size(grid):
    return sum(int(np.prod([len(v) for v in g.values()])) for g in grid)


def tune_model(name, X, y, groups, cfg, n_jobs=-1):
    """Run GridSearchCV for one model and return the fitted search object."""
    scoring = {m: m for m in cfg["scoring"]}
    scoring["false_positive_rate"] = false_positive_rate
    search = GridSearchCV(
        make_pipeline(name, n_jobs=1),           # parallelise over candidates, not trees
        param_grid(name, cfg),
        scoring=scoring,
        refit=cfg["refit_metric"],
        cv=group_folds(cfg["cv"]["n_splits"]),
        n_jobs=n_jobs,
        return_train_score=True,
        error_score="raise",
    )
    return search.fit(X, y, groups=groups)


def best_row(search):
    """Mean and std of every scorer for the selected candidate."""
    i = search.best_index_
    res = search.cv_results_
    row = {}
    for scorer in search.scoring:
        out = SCORER_NAMES.get(scorer, scorer)
        row[out] = float(res[f"mean_test_{scorer}"][i])
        row[f"{out}_std"] = float(res[f"std_test_{scorer}"][i])
    row["train_f1"] = float(res["mean_train_f1"][i])
    return row


def tidy_results(search):
    """cv_results_ as a compact, readable table sorted by rank."""
    res = pd.DataFrame(search.cv_results_)
    params = res["params"].apply(lambda p: {k.removeprefix(PREFIX): v for k, v in p.items()})
    keep = [c for c in res.columns if c.startswith(("mean_test_", "std_test_", "mean_train_f1",
                                                    "rank_test_f1"))] + ["mean_fit_time"]
    table = pd.concat([pd.json_normalize(params), res[keep]], axis=1)
    return table.sort_values("rank_test_f1")


def clean_params(params):
    """Strip the pipeline prefix and make values JSON friendly."""
    def plain(v):
        return v.item() if isinstance(v, np.generic) else v
    return {k.removeprefix(PREFIX): plain(v) for k, v in params.items()}


# ----------------------------------------------------------------------- run
def run_tuning(names=None, n_jobs=-1, verbose=True):
    cfg = load_tuning_config()
    (X, y, groups), _ = load_splits()
    names = names or list(MODEL_INFO)
    searches, rows = {}, {}
    for name in names:
        grid = param_grid(name, cfg)
        start = time.time()
        searches[name] = tune_model(name, X, y, groups, cfg, n_jobs=n_jobs)
        rows[name] = {**best_row(searches[name]), "candidates": grid_size(grid),
                      "seconds": round(time.time() - start, 1),
                      "best_params": clean_params(searches[name].best_params_)}
        if verbose:
            r = rows[name]
            print(f"{name:<24} {r['candidates']:>4} candidates | F1 {r['f1']:.3f} ± {r['f1_std']:.3f} "
                  f"| ROC-AUC {r['roc_auc']:.3f} | {r['seconds']:.0f}s | {r['best_params']}")
    summary = pd.DataFrame(rows).T.sort_values(["f1", "roc_auc"], ascending=False)
    return cfg, (X, y, groups), searches, summary


def select_models(summary):
    """Final = best tuned CV F1 overall; course = best tuned CV F1 among lecture models."""
    final = summary.index[0]
    course = next(n for n in summary.index if n in COURSE_MODELS)
    return final, course


def oof_threshold(search, X, y, groups, cfg):
    """Out-of-fold probabilities of the tuned pipeline and the chosen threshold."""
    folds, oof = cross_validate_oof(search.best_estimator_, X, y, groups, cfg["cv"]["n_splits"])
    cap = cfg["threshold"].get("max_false_positive_rate")
    return oof, best_f1_threshold(y, oof, max_false_positive_rate=cap)


def save_outputs(cfg, data, searches, summary, final, course, oof, thresholds, test, verbose=True):
    X, y, groups = data
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    for name, search in searches.items():
        tidy_results(search).round(5).to_csv(TUNING_DIR / f"grid_{slug(name)}.csv", index=False)
    table = summary.drop(columns=["best_params"]).astype(float)
    baseline = pd.read_csv(EVAL_DIR / "cv_metrics.csv", index_col=0) \
        if (EVAL_DIR / "cv_metrics.csv").exists() else None
    if baseline is not None:
        table["baseline_f1"] = baseline["f1"].reindex(table.index)
        table["f1_gain"] = table["f1"] - table["baseline_f1"]
    table.round(4).to_csv(TUNING_DIR / "tuning_summary.csv")
    best_params = {n: summary.loc[n, "best_params"] for n in summary.index}
    (TUNING_DIR / "best_params.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")

    # Figures: tuned vs baseline F1, validation curves, threshold choice.
    if baseline is not None:
        plots.plot_metric_bars(table, "f1", TUNING_FIG_DIR / "tuned_vs_baseline_f1.png",
                               "Mean CV F1 after GridSearchCV vs untuned baseline",
                               compare=baseline)
    for name, param in [("Decision Tree (Entropy)", "max_depth"), ("Decision Tree (Gini)", "ccp_alpha"),
                        ("Logistic Regression", "C"), ("Random Forest", "min_samples_leaf"),
                        ("XGBoost", "n_estimators")]:
        if name in searches:
            plot_validation_curve(searches[name], param,
                                  TUNING_FIG_DIR / f"validation_{slug(name)}_{param}.png", name)
    for name in dict.fromkeys([final, course]):
        plots.plot_threshold_curve(threshold_sweep(y, oof[name]),
                                   TUNING_FIG_DIR / f"threshold_{slug(name)}.png",
                                   f"{name} (tuned): metrics vs threshold, out-of-fold",
                                   chosen=thresholds[name])

    # Model files for the app (ignored by Git).
    for role, name in [("final_model", final), ("best_course_model", course)]:
        joblib.dump(searches[name].best_estimator_, MODELS_DIR / f"{role}.joblib")
    metadata = {
        "final_model": final,
        "best_course_model": course,
        "inputs": INPUTS,
        "engineered_features": ENGINEERED,
        "label": "is_cheater (0 = original row, 1 = injected row)",
        "output": "probability that the row is an injected (cheating-pattern) row; a risk signal, not proof",
        "models": {
            role: {
                "name": name,
                "file": f"{role}.joblib",
                "threshold": thresholds[name],
                "best_params": summary.loc[name, "best_params"],
                "cv": {k: round(float(summary.loc[name, k]), 4)
                       for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")},
                "cv_out_of_fold_at_threshold": {
                    k: round(float(v), 4) for k, v in
                    classification_metrics(y, oof[name], thresholds[name]).items()},
                "test": {k: (round(float(v), 4)) for k, v in
                         test[name]["metrics"].iloc[0].items()},
            } for role, name in [("final_model", final), ("best_course_model", course)]
        },
        "cv": f"GridSearchCV, GroupKFold(n_splits={cfg['cv']['n_splits']}) by matchId, refit={cfg['refit_metric']}",
        "class_balance": "balanced sample weights recomputed on every fit (BalancedClassifier)",
        "threshold_rule": "best F1 on out-of-fold training predictions (test set not used)",
        "seed": cfg["seed"],
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    (MODELS_DIR / "final_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (TUNING_DIR / "final_model_card.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_reports(cfg, data, summary, table, final, course, thresholds, oof, test)
    if verbose:
        print(f"Saved models/final_model.joblib ({final}) and models/best_course_model.joblib ({course})")


def plot_validation_curve(search, param, path, name):
    """Mean train / validation F1 as one parameter varies, others at their best values."""
    res = search.cv_results_
    key = PREFIX + param
    best = search.best_params_
    rows = [i for i, p in enumerate(res["params"])
            if key in p and all(p.get(k) == v for k, v in best.items() if k != key)]
    if len(rows) < 2:
        return None
    values = [res["params"][i][key] for i in rows]
    order = sorted(range(len(rows)), key=lambda j: (values[j] is None, values[j] or 0))
    rows = [rows[j] for j in order]
    labels = [str(values[j]) for j in order]
    sub = pd.DataFrame({k: np.asarray(res[k])[rows]
                        for k in ("mean_train_f1", "mean_test_f1", "std_test_f1")})
    chosen = labels.index(str(best[key]))
    order = labels
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(order))
    ax.plot(x, sub["mean_train_f1"], marker="o", linewidth=2, color=plots.PALETTE[1], label="training folds")
    ax.plot(x, sub["mean_test_f1"], marker="o", linewidth=2, color=plots.PALETTE[0], label="validation folds")
    ax.fill_between(x, sub["mean_test_f1"] - sub["std_test_f1"], sub["mean_test_f1"] + sub["std_test_f1"],
                    color=plots.PALETTE[0], alpha=0.15, linewidth=0)
    ax.axvline(chosen, color=plots.MUTED, linestyle=":", linewidth=1.2)
    ax.set_xticks(x, order)
    plots._style(ax, f"{name}: F1 vs {param} (other parameters at their best)", param, "Mean F1")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)
    return plots._save(fig, path)


def write_reports(cfg, data, summary, table, final, course, thresholds, oof, test):
    X, y, groups = data
    show = table[["f1", "f1_std", "roc_auc", "pr_auc", "precision", "recall",
                  "false_positive_rate"] + (["baseline_f1", "f1_gain"] if "baseline_f1" in table else [])]
    params = pd.DataFrame({"candidates": summary["candidates"].astype(int),
                           "best parameters": summary["best_params"].map(
                               lambda p: ", ".join(f"{k}={v}" for k, v in p.items()))})
    fig = "../figures/tuning"
    lines = [
        "# Hyperparameter tuning (GridSearchCV)",
        "",
        f"Generated by `python -m src.models.tune`. {len(y):,} training rows from {groups.nunique()} matches; "
        f"`GroupKFold(n_splits={cfg['cv']['n_splits']})` by `matchId`; refit on mean CV **{cfg['refit_metric']}**; "
        "preprocessing and balanced weights refitted inside every fold. Grids: `configs/tuning.yaml`. "
        "The held-out test matches are not used for any choice in this file.",
        "",
        "## Best CV scores per model (threshold 0.5)",
        "",
        markdown_table(show),
        "",
        f"![Tuned vs baseline]({fig}/tuned_vs_baseline_f1.png)",
        "",
        "## Selected hyperparameters",
        "",
        markdown_table(params),
        "",
        "## Validation curves",
        "",
        "Training vs validation F1 when one parameter varies (the dotted line is the chosen value). "
        "A widening gap means overfitting.",
        "",
    ]
    for p in sorted(TUNING_FIG_DIR.glob("validation_*.png")):
        lines.append(f"![{p.stem}]({fig}/{p.name})")
    lines += ["", "## Selection", "",
              f"- **Final model:** {final} (highest tuned CV F1).",
              f"- **Best course model:** {course} (fallback if XGBoost is not accepted).",
              "", "Decision thresholds chosen on out-of-fold training predictions:", ""]
    thr = pd.DataFrame({n: {**{"threshold": thresholds[n]},
                            **{k: classification_metrics(y, oof[n], thresholds[n])[k]
                               for k in ("precision", "recall", "f1", "false_positive_rate")}}
                        for n in thresholds}).T
    lines += [markdown_table(thr), ""]
    (TUNING_DIR / "tuning_report.md").write_text("\n".join(lines), encoding="utf-8")
    write_results_summary(cfg, summary, final, course, thresholds, oof, y, test)


def write_results_summary(cfg, summary, final, course, thresholds, oof, y, test):
    """reports/results_summary.md - the project's final numbers."""
    def test_rows(name):
        t = test[name]["metrics"].copy()
        t.index = [f"{name} @ {i}" for i in t.index]
        return t[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
                  "false_positive_rate", "TN", "FP", "FN", "TP"]]
    test_table = pd.concat([test_rows(n) for n in dict.fromkeys([final, course])])
    for c in ("TN", "FP", "FN", "TP"):
        test_table[c] = test_table[c].astype(int)
    by_type = pd.DataFrame({n: test[n]["by_type"]["recall"] for n in dict.fromkeys([final, course])}).T
    by_sev = pd.DataFrame({n: test[n]["by_severity"]["recall"] for n in dict.fromkeys([final, course])}).T
    t = test[final]
    lines = [
        "# Results summary",
        "",
        "**Task:** flag player-match rows whose statistics contain injected cheating patterns "
        "(aimbot, ESP, speed). Labels are synthetic (see `docs/labeling_policy.md`), so the scores "
        "measure detection of simulated patterns, not confirmed real cheaters.",
        "",
        "**Protocol:** models, hyperparameters and thresholds were chosen with `GroupKFold(5)` "
        "cross-validation on the 223 training matches. The selected pipelines were then evaluated "
        f"**once** on the untouched held-out test set ({t['n_rows']:,} rows, {t['n_matches']} matches, "
        f"{t['positive_rate']:.1%} injected). Train and test share no match or player.",
        "",
        f"## Final model: {final}",
        "",
        f"Hyperparameters: `{summary.loc[final, 'best_params']}`  ",
        f"Decision threshold: **{thresholds[final]:.2f}** (best out-of-fold F1 on training matches).",
        "",
        "## Held-out test results",
        "",
        markdown_table(test_table),
        "",
        "![Test confusion matrix](figures/evaluation/test/test_confusion_matrix.png)",
        "",
        "![Test ROC](figures/evaluation/test/test_roc_curve.png) "
        "![Test PR](figures/evaluation/test/test_pr_curve.png)",
        "",
        "Cross-validated F1 of the same pipeline on training matches: "
        f"{summary.loc[final, 'f1']:.3f} ± {summary.loc[final, 'f1_std']:.3f} (threshold 0.5), "
        f"{classification_metrics(y, oof[final], thresholds[final])['f1']:.3f} out-of-fold at the chosen threshold.",
        "",
        "## Recall by cheat type and severity (test, chosen threshold)",
        "",
        markdown_table(by_type),
        "",
        markdown_table(by_sev),
        "",
        "## False positives (test)",
        "",
        f"{int(t['metrics'].iloc[0]['FP'])} legitimate rows were flagged by the final model. "
        "Their gameplay values are listed in `reports/evaluation/test/test_false_positives.csv`; "
        "medians per outcome are in `reports/evaluation/test/test_false_positive_profile.csv`.",
        "",
        markdown_table(t["profile"], floatfmt="{:.2f}"),
        "",
        "## Model files",
        "",
        "`python -m src.models.tune` writes `models/final_model.joblib`, `models/best_course_model.joblib` "
        "and `models/final_metadata.json` (inputs, threshold, parameters, scores, library versions). "
        "The pipelines take the nine raw inputs listed in the metadata and need `src/` on the Python path.",
        "",
    ]
    (ROOT / "reports" / "results_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="*", help="subset of model names (default: all)")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--from-cache", action="store_true",
                        help="reuse models/grid_searches.joblib instead of refitting the grids")
    args = parser.parse_args()

    cache = MODELS_DIR / "grid_searches.joblib"
    if args.from_cache:
        cfg, data, searches, summary = joblib.load(cache)
    else:
        cfg, data, searches, summary = run_tuning(args.models, n_jobs=args.n_jobs)
        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump((cfg, data, searches, summary), cache)
    X, y, groups = data
    final, course = select_models(summary)
    print(f"\nFinal model: {final} | best course model: {course}")

    oof, thresholds = {}, {}
    for name in dict.fromkeys([final, course]):
        oof[name], thresholds[name] = oof_threshold(searches[name], X, y, groups, cfg)
        print(f"{name}: out-of-fold best-F1 threshold {thresholds[name]:.2f}")

    # The only use of the held-out test matches: after every choice is fixed.
    test = {}
    for role, name in [("final", final), ("course", course)]:
        if name in test:
            continue
        test[name] = evaluate_on_test(
            searches[name].best_estimator_, thresholds[name], name=name,
            out_dir=EVAL_DIR / "test" / ("" if role == "final" else slug(name)),
            fig_dir=FIG_DIR / "test" / ("" if role == "final" else slug(name)))
        print(f"\nTest ({name}):\n{test[name]['metrics'][['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'false_positive_rate']].round(3).to_string()}")

    save_outputs(cfg, data, searches, summary, final, course, oof, thresholds, test)


if __name__ == "__main__":
    main()
