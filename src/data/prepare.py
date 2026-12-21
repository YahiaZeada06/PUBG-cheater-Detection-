"""Select complete solo matches and split them before synthetic labeling."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config

ID_DTYPES = dict.fromkeys(("Id", "groupId", "matchId"), str)


def load_solo_candidates(raw_path, match_types):
    """Read the raw CSV in chunks, keeping solo rows and rows with unknown mode."""
    with pd.read_csv(raw_path, dtype=ID_DTYPES, chunksize=200_000) as chunks:
        return pd.concat(
            (
                chunk.loc[chunk["matchType"].isin(match_types) | chunk["matchType"].isna()]
                for chunk in chunks
            ),
            ignore_index=True,
        )


def sample_whole_matches(df, target_rows, seed):
    """Sample enough complete matches to reach the approximate row target."""
    if target_rows is None or target_rows >= len(df):
        return df.reset_index(drop=True)
    if target_rows <= 0:
        raise ValueError("target_rows must be positive or null")

    sizes = df.groupby("matchId", sort=False).size()
    matches = np.random.default_rng(seed).permutation(sizes.index.to_numpy())
    cumulative = sizes.reindex(matches).cumsum().to_numpy()
    count = np.searchsorted(cumulative, target_rows, side="left") + 1
    # Keep at least two matches whenever possible so both splits can be nonempty.
    return df.loc[df["matchId"].isin(matches[:max(2, count)])].reset_index(drop=True)


def split_by_match(df, test_size, seed):
    """Assign each match to a single split and return nonempty train and test."""
    if not 0 < test_size < 1:
        raise ValueError("split.test must be between 0 and 1")
    matches = np.random.default_rng(seed).permutation(df["matchId"].unique())
    if len(matches) < 2:
        raise ValueError("at least two complete solo matches are required")
    n_test = min(len(matches) - 1, max(1, round(len(matches) * test_size)))
    is_test = df["matchId"].isin(matches[:n_test])
    return df.loc[~is_test].reset_index(drop=True), df.loc[is_test].reset_index(drop=True)


def prepare(raw, cfg):
    sample_cfg = cfg["sample"]
    is_solo = raw["matchType"].isin(sample_cfg["match_types"])
    candidates = raw.loc[is_solo | raw["matchType"].isna()]
    incomplete_matches = candidates.loc[candidates.isna().any(axis=1), "matchId"]
    complete = raw.loc[is_solo & ~raw["matchId"].isin(incomplete_matches)]
    if complete["Id"].duplicated().any():
        raise ValueError("duplicate player Id in complete solo matches")
    sample = sample_whole_matches(complete, sample_cfg["target_rows"], cfg["seed"])
    return split_by_match(sample, cfg["split"]["test"], cfg["seed"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments.yaml")
    cfg = load_config(parser.parse_args().config)
    raw = load_solo_candidates(cfg["paths"]["raw"], cfg["sample"]["match_types"])
    train, test = prepare(raw, cfg)
    out = Path(cfg["paths"]["interim_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name, df in (("train", train), ("test", test)):
        df.to_csv(out / f"{name}_part.csv", index=False)
        print(f"{name}: {len(df):,} rows, {df['matchId'].nunique():,} matches")


if __name__ == "__main__":
    main()
