"""Generate the quality report for the synthetic labeling experiment."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_config
from src.data.inject import consistency_violations
from src.data.prepare import ID_DTYPES

COLORS = {0: "#4c78a8", 1: "#e45756"}
LABELS = {0: "Original", 1: "Injected"}
COMPARISON_COLUMNS = [
    "kills", "headshotKills", "hs_rate", "damageDealt", "longestKill",
    "killStreaks", "walk_speed", "weaponsAcquired", "winPlacePerc",
]


def md_table(df):
    table = df.reset_index()
    lines = [
        "| " + " | ".join(map(str, table.columns)) + " |",
        "| " + " | ".join(["---"] * len(table.columns)) + " |",
    ]
    for row in table.itertuples(index=False, name=None):
        cells = [f"{value:.3f}" if isinstance(value, float) else str(value) for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_figures(train, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    counts = train["is_cheater"].value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(4.5, 3.2), layout="constrained")
    ax.bar(list(LABELS.values()), counts.values, color=list(COLORS.values()))
    ax.set(title="Class balance in training", ylabel="Player rows")
    fig.savefig(fig_dir / "class_balance.png", dpi=140)
    plt.close(fig)

    for column, label in [
        ("hs_rate", "Headshot share among players with kills"),
        ("walk_speed", "Walking distance per match second (m/s)"),
        ("kills", "Kills per player"),
    ]:
        fig, ax = plt.subplots(figsize=(5.5, 3.4), layout="constrained")
        values = train[column].dropna()
        if not values.empty:
            upper = max(float(values.quantile(0.995)), 1e-9)
            if column == "kills":
                upper = max(round(upper), 1)
                bins = np.arange(upper + 2) - 0.5
            else:
                bins = np.linspace(0, upper, 40)
            for is_cheater, group in train.groupby("is_cheater"):
                values = group[column].dropna().clip(0, upper)
                if not values.empty:
                    ax.hist(
                        values, bins=bins, weights=np.full(len(values), 100 / len(values)),
                        alpha=0.55, color=COLORS[is_cheater], label=LABELS[is_cheater],
                    )
            ax.legend()
        ax.set(xlabel=label, ylabel="Percent within class")
        fig.savefig(fig_dir / f"hist_{column}.png", dpi=140)
        plt.close(fig)


def baseline_check(train, test, excluded):
    if train["is_cheater"].nunique() < 2 or test["is_cheater"].nunique() < 2:
        return None, []
    # The target and injection metadata must stay out even with a custom config.
    excluded = set(excluded) | {"Id", "groupId", "matchId", "matchType", "is_cheater",
                                "source_id", "cheat_type", "cheat_severity"}
    features = [name for name in train.select_dtypes(include="number") if name not in excluded]
    models = {
        "Logistic regression": make_pipeline(
            SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Random forest": make_pipeline(
            SimpleImputer(), RandomForestClassifier(n_estimators=100, random_state=0)
        ),
    }
    results = {}
    for name, model in models.items():
        model.fit(train[features], train["is_cheater"])
        probability = model.predict_proba(test[features])[:, 1]
        results[name] = {
            "ROC-AUC": roc_auc_score(test["is_cheater"], probability),
            "F1 (injected)": f1_score(test["is_cheater"], probability >= 0.5, zero_division=0),
        }
    return pd.DataFrame.from_dict(results, orient="index").rename_axis("Model"), features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments.yaml")
    cfg = load_config(parser.parse_args().config)
    processed = Path(cfg["paths"]["processed_dir"])
    reports = Path(cfg["paths"]["reports_dir"])
    parts = {
        name: pd.read_csv(processed / f"{name}_labeled.csv", dtype=ID_DTYPES)
        for name in ("train", "test")
    }
    train, test = parts["train"], parts["test"]
    view = train.assign(
        hs_rate=train["headshotKills"] / train["kills"].replace(0, np.nan),
        walk_speed=train["walkDistance"] / train["matchDuration"].clip(lower=1),
    )
    plot_figures(view, reports / "figures")

    counts = []
    for name, df in parts.items():
        injected = int(df["is_cheater"].sum())
        counts.append({
            "Split": name, "Rows": len(df), "Matches": df["matchId"].nunique(),
            "Original": len(df) - injected, "Injected": injected,
            "Injected %": 100 * injected / len(df),
        })
    classes = pd.DataFrame(counts).set_index("Split")
    types = pd.DataFrame({
        name: df["cheat_type"].value_counts() for name, df in parts.items()
    }).fillna(0).astype(int).rename_axis("Cheat type")
    violations = pd.DataFrame({
        f"{name} {label}": consistency_violations(df[df["is_cheater"].eq(value)])
        for name, df in parts.items()
        for value, label in LABELS.items()
    }).rename_axis("Rule")
    medians = view.groupby("cheat_type")[COMPARISON_COLUMNS].median()

    shared_matches = len(set(train["matchId"]) & set(test["matchId"]))
    shared_ids = len(set(train["Id"]) & set(test["Id"]))
    result, features = baseline_check(train, test, cfg["features_excluded"])
    lines = [
        "# Data Quality Summary",
        "",
        "> The labels are simulated. Scores describe detection of the injected patterns.",
        "",
        "## Class distribution",
        "",
        md_table(classes),
        "",
        "![Class balance in training](figures/class_balance.png)",
        "",
        "## Cheat types",
        "",
        md_table(types),
        "",
        "## Median statistics by type in training",
        "",
        md_table(medians),
        "",
        "![Headshot share](figures/hist_hs_rate.png)",
        "![Walking speed](figures/hist_walk_speed.png)",
        "![Kills](figures/hist_kills.png)",
        "",
        "The histograms group values above the 99.5th percentile in the last bin.",
        "",
        "## Consistency violations",
        "",
        md_table(violations),
        "",
        "Violations in original rows predate injection. The labeling step stops if an injected row fails a check.",
        "",
        "## Leakage and duplicates",
        "",
        f"- Shared match IDs across splits: {shared_matches}",
        f"- Shared player IDs across splits: {shared_ids}",
        f"- Duplicate player IDs within train: {train['Id'].duplicated().sum()}",
        f"- Duplicate player IDs within test: {test['Id'].duplicated().sum()}",
        "",
        "## Difficulty check",
        "",
    ]
    if result is None:
        lines.append("Both classes must be present in each split to evaluate the baselines.")
    else:
        lines.extend([
            md_table(result),
            "",
            f"The baselines used {len(features)} numeric features. High scores can indicate "
            "that the models learned the rules used to generate the labels.",
        ])
    (reports / "data_quality_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved:", reports / "data_quality_summary.md")


if __name__ == "__main__":
    main()
