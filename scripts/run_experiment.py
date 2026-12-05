
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Add the project root so imports work when this script is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # pyright: ignore[reportMissingImports]
from src.data.inject import (  # pyright: ignore[reportMissingImports]
    consistency_violations,
    inject_cheats,
    reference_stats
)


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

    train = pd.read_csv(interim / "train_part.csv")
    test = pd.read_csv(interim / "test_part.csv")

    # Process rule 1: no match may be in both parts
    shared = set(train["matchId"]) & set(test["matchId"])

    if shared:
        raise SystemExit(
            f"STOP: {len(shared)} matchId values are in both train and test"
        )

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
    out_dir.mkdir(parents=True, exist_ok=True)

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

        # Save labeled dataset
        labeled.to_csv(
            out_dir / f"{name}_labeled.csv",
            index=False
        )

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
            "violations_in_original_rows": bad_original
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

    # Save experiment log
    with open(
        out_dir / "injection_log.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(log, f, indent=2, default=float)

    print("saved:", out_dir)


if __name__ == "__main__":
    main()
