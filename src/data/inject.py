"""Synthetic cheat injection for train_V2 (solo players).
 Main function: inject_cheats(df, inj_cfg, seed)
   What it does, in short:
     1. Measure what an "extreme but human" player looks like in THIS part (99th percentile of kills, damage, longest kill, walk speed ...).
     2. Pick a random share of players (cheater_ratio) and give each one a cheat type (aimbot / esp / speed) and a severity between 0.25 and 1.0.
     3. Move the cheater's numbers from their original value toward the extreme level. Severity decides how far. Weak cheaters stay close to normal.
     4. Repair dependent columns so that nothing is contradictory (headshotKills <= kills, killStreaks <= kills, ...).
     5. Add is_cheater, source_id, cheat_type, cheat_severity. Nothing here reads files: it takes a DataFrame and returns a new DataFrame, so it can be tested and reused. """
import numpy as np
import pandas as pd
INT_COLS = [ "kills", "headshotKills", "killStreaks", "weaponsAcquired", "killPlace", ]
FLOAT_COLS = ["damageDealt", "longestKill", "walkDistance", "winPlacePerc"]
CHEAT_TYPES = ["aimbot", "esp", "speed"]
REQUIRED_COLS = [ "Id", "matchId", "kills", "headshotKills", "killStreaks", "damageDealt",
                  "longestKill", "walkDistance", "weaponsAcquired", "killPlace", "winPlacePerc",
                    "matchDuration", "numGroups", ]


def reference_stats(df, q=0.99):
     """'Extreme but human' levels, measured on the clean data of one part."""
     speed = df["walkDistance"] / df["matchDuration"].clip(lower=1)
     killers = df[df["kills"] > 0]
     hs_rate = (killers["headshotKills"] / killers["kills"]).mean() if len(killers) else 0.0
     return { "kills_q": float(df["kills"].quantile(q)),
             "damage_q": float(df["damageDealt"].quantile(q)),
             "longest_q": float(df["longestKill"].quantile(q)),
             "weapons_q": float(df["weaponsAcquired"].quantile(q)),
             "speed_q": float(speed.quantile(q)),
             "hs_rate_mean": float(hs_rate), }


def _more_kills(w, idx, sev, ref, rng, strength):
     """Raise kills toward the extreme level. strength=1.0 aimbot, <1 weaker."""
     k0 = w.loc[idx, "kills"].to_numpy()
     gap = np.maximum(ref["kills_q"] - k0, 1.0)
     u = rng.uniform(0.5, 1.0, len(idx))
     k1 = k0 + np.ceil(strength * sev * gap * u)
     max_kills = np.maximum(w.loc[idx, "numGroups"].to_numpy() - 1, k0)
     return np.minimum(k1, max_kills)


def _fix_kill_columns(w, idx, k1, sev, rng):
     """Damage and kill streaks that match the new number of kills."""
     d0 = w.loc[idx, "damageDealt"].to_numpy()
     floor = 100.0 * k1 * rng.uniform(0.9, 1.2, len(idx))
     w.loc[idx, "damageDealt"] = np.maximum(d0, floor)
     ks0 = w.loc[idx, "killStreaks"].to_numpy()
     want = np.round(sev * k1 * rng.uniform(0.4, 0.8, len(idx)))
     ks1 = np.maximum.reduce([ks0, (k1 > 0).astype(float), want])
     w.loc[idx, "killStreaks"] = np.minimum(ks1, k1)


def _aimbot(w, idx, sev, ref, rng):
     """Aim assist: more kills, very high headshot share, longer kills."""
     k0 = w.loc[idx, "kills"].to_numpy()
     h0 = w.loc[idx, "headshotKills"].to_numpy()
     k1 = _more_kills(w, idx, sev, ref, rng, strength=1.0)
     rate0 = np.where(k0 > 0, h0 / np.maximum(k0, 1), ref["hs_rate_mean"])
     rate1 = rate0 + sev * np.clip(0.95 - rate0, 0, None) * rng.uniform(0.7, 1.0, len(idx))
     h1 = np.maximum(h0, np.round(rate1 * k1))
     w.loc[idx, "headshotKills"] = np.minimum(h1, k1)
     l0 = w.loc[idx, "longestKill"].to_numpy()
     gain = sev * np.clip(ref["longest_q"] - l0, 0, None) * rng.uniform(0.5, 1.0, len(idx))
     w.loc[idx, "longestKill"] = np.where(k1 > 0, l0 + gain, l0)
     w.loc[idx, "kills"] = k1
     _fix_kill_columns(w, idx, k1, sev, rng)



def _esp(w, idx, sev, ref, rng):
     """Wallhack: finds enemies easily. More kills, normal headshot share."""
     k0 = w.loc[idx, "kills"].to_numpy()
     h0 = w.loc[idx, "headshotKills"].to_numpy()
     k1 = _more_kills(w, idx, sev, ref, rng, strength=0.6)
     rate0 = np.where(k0 > 0, h0 / np.maximum(k0, 1), ref["hs_rate_mean"])
     h1 = np.maximum(h0, np.round(rate0 * k1))             # same headshot share as before
     w.loc[idx, "headshotKills"] = np.minimum(h1, k1)
     w.loc[idx, "kills"] = k1
     _fix_kill_columns(w, idx, k1, sev, rng)



def _speed(w, idx, sev, ref, rng):
 """Speed hack: walks much faster than a normal player in the same match."""
 d = w.loc[idx, "matchDuration"].clip(lower=1).to_numpy()
 w0 = w.loc[idx, "walkDistance"].to_numpy()
 target = d * ref["speed_q"] * (1.0 + sev * rng.uniform(0.5, 1.5, len(idx)))
 cap = d * ref["speed_q"] * ref["speed_cap_multiplier"]
 w.loc[idx, "walkDistance"] = np.maximum(w0, np.minimum(target, cap))
 a0 = w.loc[idx, "weaponsAcquired"].to_numpy()
 more = np.round(0.5 * sev * np.clip(ref["weapons_q"] - a0, 0, None)
                  * rng.uniform(0.5, 1.0, len(idx)))
 w.loc[idx, "weaponsAcquired"] = a0 + more

_APPLY = {"aimbot": _aimbot, "esp": _esp, "speed": _speed}


def inject_cheats(df, inj_cfg, seed):
    """Inject reproducible synthetic labels into a copy of one split."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    mix = inj_cfg["type_mix"]
    if set(mix) != set(CHEAT_TYPES) or any(v < 0 for v in mix.values()) or not np.isclose(sum(mix.values()), 1):
        raise ValueError("type_mix must contain nonnegative aimbot, esp, speed probabilities summing to 1")
    if not 0 <= inj_cfg["cheater_ratio"] <= 1:
        raise ValueError("cheater_ratio must be between 0 and 1")
    if not 0 <= inj_cfg["severity"]["low"] <= inj_cfg["severity"]["high"] <= 1:
        raise ValueError("severity bounds must be ordered and between 0 and 1")
    if not 0 <= inj_cfg["reference_quantile"] <= 1:
        raise ValueError("reference_quantile must be between 0 and 1")
    if inj_cfg["speed_cap_multiplier"] <= 0:
        raise ValueError("speed_cap_multiplier must be positive")
    if df.empty:
        raise ValueError("cannot inject an empty dataset")

    out = df.copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)

    n = len(out)
    n_cheat = int(round(n * inj_cfg["cheater_ratio"]))

    ref = reference_stats(out, inj_cfg["reference_quantile"])
    ref["speed_cap_multiplier"] = inj_cfg["speed_cap_multiplier"]

    # BEFORE any change
    pos = rng.choice(n, size=n_cheat, replace=False)

    types = rng.choice(
        CHEAT_TYPES,
        size=n_cheat,
        p=[mix[t] for t in CHEAT_TYPES]
    )

    sev = rng.uniform(
        inj_cfg["severity"]["low"],
        inj_cfg["severity"]["high"],
        n_cheat
    )

    # Work on float copies
    cols = INT_COLS + FLOAT_COLS + [
        "matchDuration", "numGroups", "damageDealt"
    ]

    cols = list(dict.fromkeys(cols))
    w = out[cols].astype(float)

    for t in CHEAT_TYPES:
        m = types == t

        if m.any():
            _APPLY[t](w, pos[m], sev[m], ref, rng)

    # Things every cheater gets
    kills_pos = w.loc[pos, "kills"].to_numpy()
    ll = w.loc[pos, "longestKill"].to_numpy(copy=True)

    fix = (kills_pos > 0) & (ll <= 0)
    ll[fix] = rng.uniform(5, 60, fix.sum())

    w.loc[pos, "longestKill"] = ll

    p0 = w.loc[pos, "winPlacePerc"].to_numpy()

    p1 = p0 + sev * (1 - p0) * rng.uniform(
        0.3, 0.8, n_cheat
    )

    w.loc[pos, "winPlacePerc"] = np.clip(p1, 0, 1)

    kp_mask = np.isin(types, ["aimbot", "esp"])

    kp = w.loc[pos, "killPlace"].to_numpy(copy=True)

    kp_new = np.maximum(
        1,
        np.round(
            kp * (1 - sev * rng.uniform(0.3, 0.7, n_cheat))
        )
    )

    kp[kp_mask] = kp_new[kp_mask]
    w.loc[pos, "killPlace"] = kp

    # Cast values back to original dtypes
    for c in INT_COLS:
        out[c] = np.round(w[c]).astype(df[c].dtype)

    for c in FLOAT_COLS:
        out[c] = w[c].astype(df[c].dtype)

    # Add labels
    out["is_cheater"] = np.int8(0)
    out["source_id"] = "original"
    out["cheat_type"] = "none"
    out["cheat_severity"] = 0.0

    out.loc[pos, "is_cheater"] = np.int8(1)
    out.loc[pos, "source_id"] = "injected"
    out.loc[pos, "cheat_type"] = types
    out.loc[pos, "cheat_severity"] = np.round(sev, 4)

    return out

def consistency_violations(df):
     """Count rows that break a basic game rule. Returns {rule_name: n_rows}."""
     return {
         "headshotKills > kills": int((df["headshotKills"] > df["kills"]).sum()),
         "killStreaks > kills": int((df["killStreaks"] > df["kills"]).sum()),
         "kills > numGroups - 1": int((df["kills"] > df["numGroups"] - 1).sum()),
         "kills > 0 but longestKill = 0": int(((df["kills"] > 0) & (df["longestKill"] <= 0)).sum()),
         "negative value": int((df[["kills", "headshotKills", "killStreaks", "damageDealt",
                                    "longestKill", "walkDistance", "weaponsAcquired"]] < 0).any(axis= 1).sum()),
                                      "winPlacePerc outside 0-1": int(((df["winPlacePerc"] < 0) | (df["winPlacePerc"] > 1)).sum()),
                                        "killPlace < 1": int((df["killPlace"] < 1).sum()),
                                          }
