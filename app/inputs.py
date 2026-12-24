"""Input definitions, example players and validation for the Streamlit app (kept separate so they can be tested)."""

# name: (label, min, max, step, default, help)
FIELDS = {
    "kills": ("Kills", 0, 100, 1, 1, "Enemy players killed"),
    "headshotKills": ("Headshot kills", 0, 100, 1, 0, "Kills by headshot (cannot exceed kills)"),
    "killStreaks": ("Kill streaks", 0, 100, 1, 1, "Most kills in a short time (cannot exceed kills)"),
    "damageDealt": ("Damage dealt", 0.0, 10000.0, 10.0, 110.0, "Total damage dealt"),
    "longestKill": ("Longest kill (m)", 0.0, 2000.0, 1.0, 18.0, "Longest kill distance in metres"),
    "walkDistance": ("Walk distance (m)", 0.0, 30000.0, 50.0, 750.0, "Distance travelled on foot"),
    "weaponsAcquired": ("Weapons picked up", 0, 200, 1, 3, "Weapons picked up during the match"),
    "matchDuration": ("Match length (s)", 1, 4000, 10, 1450, "Length of the match in seconds"),
    "winPlacePerc": ("Final placement", 0.0, 1.0, 0.01, 0.48, "Percentile: 1 = winner, 0 = first out"),
}

INTEGER_FIELDS = {"kills", "headshotKills", "killStreaks", "weaponsAcquired", "matchDuration"}

# How the form is grouped on screen
GROUPS = {
    "Combat": ["kills", "headshotKills", "killStreaks", "damageDealt", "longestKill"],
    "Movement and loot": ["walkDistance", "weaponsAcquired"],
    "Match": ["matchDuration", "winPlacePerc"],
}

# Example players, close to the medians of each group in the training data
EXAMPLES = {
    "Typical player": dict(kills=1, headshotKills=0, killStreaks=1, damageDealt=110.0, longestKill=18.0,
                           walkDistance=750.0, weaponsAcquired=3, matchDuration=1450, winPlacePerc=0.48),
    "Aimbot": dict(kills=5, headshotKills=4, killStreaks=2, damageDealt=520.0, longestKill=110.0,
                   walkDistance=600.0, weaponsAcquired=3, matchDuration=1450, winPlacePerc=0.70),
    "Wallhack": dict(kills=4, headshotKills=1, killStreaks=2, damageDealt=420.0, longestKill=30.0,
                     walkDistance=550.0, weaponsAcquired=3, matchDuration=1450, winPlacePerc=0.70),
    "Speed hack": dict(kills=0, headshotKills=0, killStreaks=0, damageDealt=70.0, longestKill=0.0,
                       walkDistance=5900.0, weaponsAcquired=5, matchDuration=1450, winPlacePerc=0.70),
}


def defaults():
    return {name: spec[4] for name, spec in FIELDS.items()}


def validate(values):
    """Return a list of error messages. An empty list means the inputs are usable."""
    errors = []
    missing = [name for name in FIELDS if name not in values]
    if missing:
        return [f"Missing input: {', '.join(missing)}"]

    for name, (label, low, high, *_rest) in FIELDS.items():
        value = values[name]
        if value is None:
            errors.append(f"{label} is required.")
        elif not low <= value <= high:
            errors.append(f"{label} must be between {low} and {high}.")
        elif name in INTEGER_FIELDS and float(value) != int(value):
            errors.append(f"{label} must be a whole number.")
    if errors:
        return errors

    if values["headshotKills"] > values["kills"]:
        errors.append("Headshot kills cannot be more than kills.")
    if values["killStreaks"] > values["kills"]:
        errors.append("Kill streaks cannot be more than kills.")
    if values["kills"] == 0 and values["longestKill"] > 0:
        errors.append("Longest kill must be 0 when the player has no kills.")
    return errors
