"""Evaluation of the team's classifiers (Khalifa).

Two entry points:

* ``evaluate_baselines`` - cross-validated evaluation of the eight untuned
  pipelines from notebook 03 on the **training matches only** (out-of-fold
  predictions, ``GroupKFold`` by ``matchId``). Produces the full metric table,
  confusion matrices, ROC / precision-recall curves, threshold analysis,
  false-positive review and recall per cheat type.
* ``evaluate_on_test`` - the single, final evaluation of a *selected* pipeline
  on the untouched held-out matches. It is called by the tuning step once the
  model and threshold have been chosen from training data.

Run ``python -m src.evaluation.evaluate`` from the repository root.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from src.data.prepare import ID_DTYPES
from src.evaluation import plots
from src.evaluation.metrics import (METRICS, best_f1_threshold, classification_metrics,
                                    false_positive_profile, recall_by_group, severity_bins,
                                    summarize_folds, threshold_sweep)
from src.models.baselines import make_baseline_models
from src.preprocessing import ROOT, load_splits

N_SPLITS = 5
SEVERITY_ORDER = ["low (0.25-0.5]", "medium (0.5-0.75]", "high (0.75-1.0]"]
REPORTS = ROOT / "reports"
EVAL_DIR = REPORTS / "evaluation"
FIG_DIR = REPORTS / "figures" / "evaluation"


# --------------------------------------------------------------------------- data
def load_analysis_columns(split="train", config="configs/experiments.yaml"):
    """``cheat_type`` and ``cheat_severity`` aligned with ``load_splits`` rows.

    These columns describe how a row was injected. They are read for error
    analysis only and are never passed to a model.
    """
    from src.config import load_config

    folder = ROOT / load_config(ROOT / config)["paths"]["processed_dir"]
    return pd.read_csv(folder / f"{split}_labeled.csv", dtype=ID_DTYPES,
                       usecols=["Id", "cheat_type", "cheat_severity"])


# ------------------------------------------------------------------ cross-validation
def group_folds(n_splits=N_SPLITS):
    """Same splitter as notebook 03: whole matches stay in one fold."""
    return GroupKFold(n_splits=n_splits)


def cross_validate_oof(pipeline, X, y, groups, n_splits=N_SPLITS, threshold=0.5):
    """Fit a fresh copy on each training fold and score the held-out fold.

    Preprocessing and balanced weights are fitted inside each fold (they are
    part of the pipeline). Returns (per-fold metrics, out-of-fold probabilities).
    """
    fold_scores, oof = [], np.zeros(len(y))
    for fold, (fit_idx, val_idx) in enumerate(group_folds(n_splits).split(X, y, groups)):
        if set(groups.iloc[fit_idx]).intersection(groups.iloc[val_idx]):
            raise AssertionError("A match appears in both training and validation folds")
        model = clone(pipeline).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        prob = model.predict_proba(X.iloc[val_idx])[:, 1]
        oof[val_idx] = prob
        fold_scores.append({"fold": fold, **classification_metrics(y.iloc[val_idx], prob, threshold)})
    return pd.DataFrame(fold_scores), oof


# ------------------------------------------------------------------------ reports
def markdown_table(df, floatfmt="{:.3f}", index=True):
    """Small dependency-free DataFrame -> Markdown table."""
    frame = df.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = [" ".join(map(str, c)).strip() for c in frame.columns]
    if index:
        frame = frame.rename_axis(df.index.name or "model").reset_index()

    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        if isinstance(v, (float, np.floating)):
            return floatfmt.format(v)
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return str(v)
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "|".join("---" if i == 0 else "---:" for i in range(frame.shape[1])) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *rows])


def mean_std_table(summary, metrics=("accuracy", "precision", "recall", "f1", "roc_auc",
                                     "pr_auc", "false_positive_rate")):
    return pd.DataFrame({
        m: summary[m].map("{:.3f}".format) + " ± " + summary[f"{m}_std"].map("{:.3f}".format)
        for m in metrics
    })


def check_against_notebook(summary, path=REPORTS / "baseline_cv_results.csv", tol=0.01):
    """Compare re-computed baselines with notebook 03's saved results."""
    if not path.exists():
        return None
    saved = pd.read_csv(path, index_col=0)
    shared = [m for m in ("accuracy", "precision", "recall", "f1", "roc_auc") if m in saved]
    diff = (summary.loc[saved.index, shared] - saved[shared]).abs()
    table = diff.max(axis=1).rename("max_abs_difference").to_frame()
    table["reproduced"] = table["max_abs_difference"] <= tol
    return table


# ------------------------------------------------------------------- baselines
def evaluate_baselines(n_splits=N_SPLITS, out_dir=EVAL_DIR, fig_dir=FIG_DIR, verbose=True):
    """Cross-validated evaluation of all untuned baseline pipelines."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (X, y, groups), _ = load_splits()
    meta = load_analysis_columns("train")
    if not meta["Id"].is_unique or len(meta) != len(y):
        raise ValueError("Analysis columns do not align with the training split")

    folds, oof = {}, {}
    for name, pipeline in make_baseline_models().items():
        start = time.time()
        folds[name], oof[name] = cross_validate_oof(pipeline, X, y, groups, n_splits)
        if verbose:
            print(f"{name:<24} F1 {folds[name]['f1'].mean():.3f} ± {folds[name]['f1'].std():.3f} "
                  f"| ROC-AUC {folds[name]['roc_auc'].mean():.3f} | {time.time() - start:.1f}s")

    summary = summarize_folds(folds)
    order = list(summary.index)
    summary.round(4).to_csv(out_dir / "cv_metrics.csv")
    pd.concat(folds, names=["model"]).round(4).to_csv(out_dir / "cv_fold_metrics.csv")

    # Pooled out-of-fold confusion counts at the default threshold 0.5.
    pooled = pd.DataFrame({n: classification_metrics(y, oof[n], 0.5) for n in order}).T
    confusion = pooled[["TN", "FP", "FN", "TP", "false_positive_rate"]]
    confusion.to_csv(out_dir / "cv_confusion_counts.csv")

    # Threshold analysis on out-of-fold probabilities (training data only).
    sweeps = pd.concat({n: threshold_sweep(y, oof[n]) for n in order}, names=["model"])
    sweeps.round(4).to_csv(out_dir / "cv_threshold_sweep.csv")
    best_t = {n: best_f1_threshold(y, oof[n]) for n in order}
    at_best = pd.DataFrame({n: classification_metrics(y, oof[n], best_t[n]) for n in order}).T
    threshold_table = pd.DataFrame({
        "f1_at_0.5": pooled["f1"], "best_threshold": pd.Series(best_t),
        "f1_at_best": at_best["f1"], "precision_at_best": at_best["precision"],
        "recall_at_best": at_best["recall"], "fpr_at_best": at_best["false_positive_rate"],
    }).loc[order]
    threshold_table.round(4).to_csv(out_dir / "cv_best_thresholds.csv")

    # Errors by cheat type and severity (analysis-only metadata).
    by_type = pd.DataFrame({n: recall_by_group(y, oof[n], meta["cheat_type"])["recall"]
                            for n in order}).T
    by_severity = pd.DataFrame({
        n: recall_by_group(y, oof[n], severity_bins(meta["cheat_severity"]))["recall"] for n in order
    }).T
    by_severity = by_severity[sorted(by_severity.columns, key=SEVERITY_ORDER.index)]
    by_type.round(4).to_csv(out_dir / "cv_recall_by_cheat_type.csv")
    by_severity.round(4).to_csv(out_dir / "cv_recall_by_severity.csv")

    # False-positive review for the two strongest models.
    top = order[:2]
    profiles = pd.concat({n: false_positive_profile(X, y, oof[n]) for n in top}, axis=1)
    profiles.round(4).to_csv(out_dir / "cv_false_positive_profile.csv")

    reproduction = check_against_notebook(summary)
    if reproduction is not None:
        reproduction.round(4).to_csv(out_dir / "cv_reproduction_check.csv")

    # Figures.
    probs = {n: oof[n] for n in order}
    plots.plot_metric_bars(summary, "f1", fig_dir / "cv_f1_by_model.png",
                           "Cross-validated F1 by model (mean ± 1 std, threshold 0.5)")
    plots.plot_roc_curves(y, probs, fig_dir / "cv_roc_curves.png",
                          "ROC curves - out-of-fold, training matches")
    plots.plot_pr_curves(y, probs, fig_dir / "cv_pr_curves.png",
                         "Precision-recall curves - out-of-fold, training matches")
    plots.plot_confusion_matrices(y, probs, fig_dir / "cv_confusion_matrices.png",
                                  title="Out-of-fold confusion matrices (threshold 0.5)")
    plots.plot_group_recall(by_type, fig_dir / "cv_recall_by_cheat_type.png",
                            "Recall by injected cheat type (out-of-fold, threshold 0.5)")
    for n in top:
        plots.plot_threshold_curve(sweeps.loc[n], fig_dir / f"cv_threshold_{n.lower().replace(' ', '_')}.png",
                                   f"{n}: metrics vs threshold (out-of-fold)", chosen=best_t[n])

    write_baseline_summary(summary, confusion, threshold_table, by_type, by_severity,
                           profiles, reproduction, len(y), groups.nunique(), n_splits, out_dir)
    return {"summary": summary, "oof": oof, "folds": folds, "confusion": confusion,
            "thresholds": threshold_table, "by_type": by_type, "by_severity": by_severity,
            "profiles": profiles, "reproduction": reproduction}


def write_baseline_summary(summary, confusion, thresholds, by_type, by_severity, profiles,
                           reproduction, n_rows, n_matches, n_splits, out_dir):
    fig = "../figures/evaluation"
    lines = [
        "# Baseline evaluation (cross-validation, training matches only)",
        "",
        "Generated by `python -m src.evaluation.evaluate`. "
        f"{n_rows:,} training rows from {n_matches} matches, `GroupKFold(n_splits={n_splits})` "
        "by `matchId`, preprocessing and balanced weights fitted inside each fold. "
        "The held-out test matches are **not** used here.",
        "",
        "## Metrics (mean ± std over folds, threshold 0.5)",
        "",
        markdown_table(mean_std_table(summary)),
        "",
        f"![F1 by model]({fig}/cv_f1_by_model.png)",
        "",
        "## Confusion counts (pooled out-of-fold predictions, threshold 0.5)",
        "",
        "FP = legitimate (original) rows flagged as cheaters.",
        "",
        markdown_table(confusion.astype({"TN": int, "FP": int, "FN": int, "TP": int})),
        "",
        f"![Confusion matrices]({fig}/cv_confusion_matrices.png)",
        "",
        f"![ROC curves]({fig}/cv_roc_curves.png) ![PR curves]({fig}/cv_pr_curves.png)",
        "",
        "## Decision threshold (analysis on out-of-fold predictions)",
        "",
        "Best-F1 threshold per model. It is chosen on the same out-of-fold predictions, so "
        "`f1_at_best` is slightly optimistic; the final threshold is selected during tuning "
        "and then checked once on the test matches.",
        "",
        markdown_table(thresholds),
        "",
        "## Recall by cheat type and severity",
        "",
        markdown_table(by_type),
        "",
        markdown_table(by_severity),
        "",
        f"![Recall by cheat type]({fig}/cv_recall_by_cheat_type.png)",
        "",
        "## False-positive review (median engineered values per outcome)",
        "",
        markdown_table(profiles, floatfmt="{:.2f}"),
        "",
    ]
    if reproduction is not None:
        lines += ["## Reproduction of notebook 03", "",
                  "Maximum absolute difference from `reports/baseline_cv_results.csv` "
                  "over accuracy, precision, recall, F1 and ROC-AUC.", "",
                  markdown_table(reproduction, floatfmt="{:.4f}"), ""]
    (out_dir / "baseline_evaluation.md").write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------ final test
def evaluate_on_test(model, threshold, name="Final model", out_dir=EVAL_DIR / "test",
                     fig_dir=FIG_DIR / "test", reference_threshold=0.5):
    """Evaluate a fitted, *already selected* pipeline once on the held-out matches.

    ``threshold`` must have been chosen on training data (out-of-fold). The
    result at ``reference_threshold`` (0.5) is reported next to it for context.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    _, (X_test, y_test, test_groups) = load_splits()
    meta = load_analysis_columns("test")
    prob = model.predict_proba(X_test)[:, 1]

    results = {f"threshold {t:.2f}": classification_metrics(y_test, prob, t)
               for t in dict.fromkeys([threshold, reference_threshold])}
    table = pd.DataFrame(results).T
    table.to_csv(out_dir / "test_metrics.csv")

    by_type = recall_by_group(y_test, prob, meta["cheat_type"], threshold)
    by_severity = recall_by_group(y_test, prob, severity_bins(meta["cheat_severity"]), threshold)
    by_severity = by_severity.reindex([s for s in SEVERITY_ORDER if s in by_severity.index])
    profile = false_positive_profile(X_test, y_test, prob, threshold)
    sweep = threshold_sweep(y_test, prob)
    by_type.round(4).to_csv(out_dir / "test_recall_by_cheat_type.csv")
    by_severity.round(4).to_csv(out_dir / "test_recall_by_severity.csv")
    profile.round(4).to_csv(out_dir / "test_false_positive_profile.csv")
    sweep.round(4).to_csv(out_dir / "test_threshold_sweep.csv", index=False)

    # Rows flagged although they are original: kept for manual review (gameplay only).
    flagged = X_test.assign(probability=prob, cheat_type=meta["cheat_type"].to_numpy())
    false_pos = flagged[(y_test.to_numpy() == 0) & (prob >= threshold)]
    false_pos.sort_values("probability", ascending=False).round(4).to_csv(
        out_dir / "test_false_positives.csv", index=False)

    plots.plot_confusion_matrices(y_test, {name: prob}, fig_dir / "test_confusion_matrix.png",
                                  thresholds={name: threshold}, ncols=1,
                                  title="Held-out test matches")
    plots.plot_roc_curves(y_test, {name: prob}, fig_dir / "test_roc_curve.png",
                          f"ROC curve - held-out test matches ({name})")
    plots.plot_pr_curves(y_test, {name: prob}, fig_dir / "test_pr_curve.png",
                         f"Precision-recall - held-out test matches ({name})")
    plots.plot_threshold_curve(sweep, fig_dir / "test_threshold_curve.png",
                               f"{name}: metrics vs threshold (test, for reference only)",
                               chosen=threshold)
    return {"metrics": table, "by_type": by_type, "by_severity": by_severity,
            "profile": profile, "false_positives": false_pos, "probabilities": prob,
            "n_rows": len(y_test), "n_matches": int(test_groups.nunique()),
            "positive_rate": float(y_test.mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--splits", type=int, default=N_SPLITS)
    args = parser.parse_args()
    result = evaluate_baselines(n_splits=args.splits)
    print("\n" + mean_std_table(result["summary"]).to_string())
    print(f"\nWrote {EVAL_DIR.relative_to(ROOT)}/ and {FIG_DIR.relative_to(ROOT)}/")
    if result["reproduction"] is not None:
        print("Notebook 03 reproduced:", bool(result["reproduction"]["reproduced"].all()))


if __name__ == "__main__":
    main()
