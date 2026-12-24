"""Static evaluation figures (PNG) for the reports folder.

Colours follow the model, never its rank: each model keeps the same colour in
every figure, so a reader can compare charts side by side.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from src.evaluation.metrics import confusion_counts, predict_at  # noqa: E402

# Fixed categorical order (validated palette, light mode).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_COLORS = dict(zip([
    "Logistic Regression", "Gaussian NB", "Bernoulli NB", "Multinomial NB",
    "Decision Tree (Gini)", "Decision Tree (Entropy)", "Random Forest", "XGBoost",
], PALETTE))
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def _color(name, i):
    return MODEL_COLORS.get(name, PALETTE[i % len(PALETTE)])


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return path


def plot_roc_curves(y_true, probabilities, path, title="ROC curves"):
    """One ROC curve per model; ``probabilities`` maps name -> probability array."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color=MUTED, linewidth=1, label="Chance")
    for i, (name, prob) in enumerate(probabilities.items()):
        fpr, tpr, _ = roc_curve(y_true, prob)
        ax.plot(fpr, tpr, linewidth=2, color=_color(name, i), label=name)
    _style(ax, title, "False positive rate (legitimate rows flagged)", "Recall (injected rows caught)")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    return _save(fig, path)


def plot_pr_curves(y_true, probabilities, path, title="Precision-recall curves"):
    """Precision-recall curves; the dashed line is the positive rate (a random model)."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    base = float(np.mean(y_true))
    ax.axhline(base, linestyle="--", color=MUTED, linewidth=1, label=f"Random ({base:.2f})")
    for i, (name, prob) in enumerate(probabilities.items()):
        precision, recall, _ = precision_recall_curve(y_true, prob)
        ax.plot(recall, precision, linewidth=2, color=_color(name, i), label=name)
    _style(ax, title, "Recall", "Precision")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    return _save(fig, path)


def _draw_confusion(ax, y_true, prob, threshold, title):
    c = confusion_counts(y_true, predict_at(prob, threshold))
    matrix = np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]])
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for (r, k), value in np.ndenumerate(matrix):
        ax.text(k, r, f"{value:,}\n{shares[r, k]:.1%}", ha="center", va="center",
                fontsize=9, color="white" if shares[r, k] > 0.6 else TEXT)
    ax.set_xticks([0, 1], ["Pred. legit (0)", "Pred. cheater (1)"], fontsize=8)
    ax.set_yticks([0, 1], ["True legit (0)", "True cheater (1)"], fontsize=8)
    ax.set_title(title, fontsize=9, color=TEXT)


def plot_confusion_matrices(y_true, probabilities, path, thresholds=None, ncols=4,
                            title="Confusion matrices"):
    """Grid of confusion matrices (counts + row percentages)."""
    names = list(probabilities)
    thresholds = thresholds or {}
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.1 * nrows), squeeze=False)
    for ax, name in zip(axes.flat, names):
        t = thresholds.get(name, 0.5)
        _draw_confusion(ax, y_true, probabilities[name], t, f"{name} (t={t:.2f})")
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    return _save(fig, path)


def plot_threshold_curve(sweep, path, title, chosen=None):
    """Precision, recall, F1 and FPR against the decision threshold."""
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    lines = [("precision", PALETTE[0]), ("recall", PALETTE[1]),
             ("f1", PALETTE[2]), ("false_positive_rate", PALETTE[7])]
    for column, color in lines:
        ax.plot(sweep["threshold"], sweep[column], linewidth=2, color=color,
                label=column.replace("_", " ").replace("f1", "F1"))
    if chosen is not None:
        ax.axvline(chosen, color=MUTED, linestyle=":", linewidth=1.2)
        ax.annotate(f"chosen {chosen:.2f}", (chosen, 0.04), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, color=MUTED)
    _style(ax, title, "Decision threshold", "Score")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)
    return _save(fig, path)


def plot_group_recall(table, path, title):
    """Horizontal grouped bars: recall per cheat type (columns) for each model (rows)."""
    models = list(table.index)
    groups = list(table.columns)
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(models) * len(groups) / 2 + 1.6))
    height = 0.8 / len(groups)
    y = np.arange(len(models))
    for j, group in enumerate(groups):
        ax.barh(y + j * height, table[group], height=height * 0.9, color=PALETTE[j],
                label=str(group), edgecolor="white", linewidth=1)
    ax.set_yticks(y + height * (len(groups) - 1) / 2, models, fontsize=8)
    ax.invert_yaxis()
    _style(ax, title, "Recall", "")
    ax.set_xlim(0, 1)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False,
              title="cheat type", title_fontsize=8)
    return _save(fig, path)


def plot_metric_bars(summary, metric, path, title, compare=None):
    """Mean CV score per model with ±1 std error bars; optional baseline overlay."""
    names = list(summary.index)
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(names) + 1.4))
    y = np.arange(len(names))
    if compare is not None:
        ax.barh(y + 0.2, compare.reindex(names)[metric], height=0.38, color="#c9c9c9",
                label="baseline (untuned)", edgecolor="white")
        ax.barh(y - 0.2, summary[metric], height=0.38, xerr=summary[f"{metric}_std"],
                color=PALETTE[0], ecolor=MUTED, label="tuned", edgecolor="white")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)
    else:
        ax.barh(y, summary[metric], height=0.6, xerr=summary[f"{metric}_std"],
                color=[_color(n, i) for i, n in enumerate(names)], ecolor=MUTED, edgecolor="white")
    for yi, value, std in zip(y, summary[metric], summary[f"{metric}_std"]):
        ax.text(min(value + std + 0.015, 0.93), yi - (0.2 if compare is not None else 0),
                f"{value:.3f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, names, fontsize=8)
    ax.invert_yaxis()
    _style(ax, title, metric.replace("_", " "), "")
    ax.set_xlim(0, 1)
    return _save(fig, path)
