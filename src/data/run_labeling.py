
import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.data.inject import (
    consistency_violations,
    inject_cheats,
    reference_stats
)
from src.data.prepare import ID_DTYPES


def main():

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default="configs/experiments.yaml"
    )

    args = ap.parse_args()

    # Load configuration
    cfg = load_config(args.config)
    inj = cfg["injection"]

    # Load datasets
    interim = Path(cfg["paths"]["interim_dir"])

    train = pd.read_csv(interim / "train_part.csv", dtype=ID_DTYPES)
    test = pd.read_csv(interim / "test_part.csv", dtype=ID_DTYPES)

    # Process rule 1: no match may be in both parts
    shared = set(train["matchId"]) & set(test["matchId"])

    if shared:
        raise SystemExit(
            f"STOP: {len(shared)} matchId values are in both train and test"
        )

    player_ids = pd.concat([train["Id"], test["Id"]], ignore_index=True)
    if player_ids.isna().any() or player_ids.duplicated().any():
        raise SystemExit("STOP: missing or duplicate player Id values in the splits")
    if train["matchId"].isna().any() or test["matchId"].isna().any():
        raise SystemExit("STOP: missing matchId values in the splits")

    # Random seeds
    seed_train = cfg["seed"]
    seed_test = cfg["seed"] + inj["test_seed_offset"]

    # Initialize log
    log = {
        "seed_train": seed_train,
        "seed_test": seed_test,
        "injection_config": inj,
        "parts": {}
    }

    # Create output directory
    out_dir = Path(cfg["paths"]["processed_dir"])
    labeled_parts = {}

    # Process train and test
    for name, part, seed in [
        ("train", train, seed_train),
        ("test", test, seed_test)
    ]:

        # Inject cheats
        labeled = inject_cheats(part, inj, seed)

        # Check consistency
        bad_injected = consistency_violations(
            labeled[labeled["is_cheater"] == 1]
        )

        bad_original = consistency_violations(
            labeled[labeled["is_cheater"] == 0]
        )

        # Stop if injected rows break rules
        if any(bad_injected.values()):
            raise SystemExit(
                f"STOP: injected rows break rules in {name}: {bad_injected}"
            )

        labeled_parts[name] = labeled

        # Count cheat types
        counts = labeled["cheat_type"].value_counts().to_dict()

        # Save statistics
        log["parts"][name] = {
            "rows": len(labeled),
            "cheaters": int(labeled["is_cheater"].sum()),
            "by_type": counts,
            "reference_stats_before_injection": reference_stats(
                part,
                inj["reference_quantile"]
            ),
            "violations_in_original_rows": bad_original,
            "violations_in_injected_rows": bad_injected,
        }

        print(
            f"{name}: {len(labeled):,} rows, "
            f"cheaters {int(labeled['is_cheater'].sum()):,}, "
            f"types {counts}"
        )

        if any(bad_original.values()):
            print(
                f"  note: original rows already break some rules "
                f"(not our injection): {bad_original}"
            )

    # Validate both splits before replacing any of the previous outputs.
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, labeled in labeled_parts.items():
        labeled.to_csv(out_dir / f"{name}_labeled.csv", index=False)

    with open(
        out_dir / "injection_log.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(log, f, indent=2, default=float)

    print("saved:", out_dir)


if __name__ == "__main__":
    main()
