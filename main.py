import matplotlib.pyplot as plt
import nflreadpy as nfl
import numpy as np

# Use a completed season, or pass a list of seasons for more data.
pbp = nfl.load_pbp(2025).to_pandas()

# Keep regular-season offensive plays with a valid offense, defense, game,
# and EPA value. Pass plays include sacks and scrambles in this dataset.
off_plays = pbp[
    (pbp["season_type"] == "REG") &
    ((pbp["pass"] == 1) | (pbp["rush"] == 1)) &
    (pbp["epa"].notna()) &
    (pbp["posteam"].notna()) &
    (pbp["defteam"].notna()) &
    (pbp["game_id"].notna())
].copy()

# EPA produced by each offense against each defense in each game.
games = (
    off_plays
    .groupby(["game_id", "posteam", "defteam"], as_index=False)
    .agg(
        game_epa=("epa", "sum"),
        game_plays=("epa", "size"),
    )
)

games["game_epa_per_play"] = (
    games["game_epa"] / games["game_plays"]
)

# Season totals for every offense.
offense_totals = (
    off_plays
    .groupby("posteam", as_index=False)
    .agg(
        offense_epa=("epa", "sum"),
        offense_plays=("epa", "size"),
    )
)

# Season totals for every defense. Since EPA is recorded from the offense's
# perspective, this is also the defense's EPA allowed.
defense_totals = (
    off_plays
    .groupby("defteam", as_index=False)
    .agg(
        defense_epa_allowed=("epa", "sum"),
        defense_plays=("epa", "size"),
    )
)

games = games.merge(offense_totals, on="posteam")
games = games.merge(defense_totals, on="defteam")

# Remove the current game from both teams' season averages.
games["offense_epa_excluding_game"] = (
    (games["offense_epa"] - games["game_epa"]) /
    (games["offense_plays"] - games["game_plays"])
)

games["defense_epa_allowed_excluding_game"] = (
    (games["defense_epa_allowed"] - games["game_epa"]) /
    (games["defense_plays"] - games["game_plays"])
)

# This is the quantity you described:
#
# How much more EPA/play did this offense make the defense allow
# compared with what that defense normally allowed?
games["defensive_epa_increase"] = (
    games["game_epa_per_play"] -
    games["defense_epa_allowed_excluding_game"]
)

# Remove games that do not have enough plays to calculate a useful
# excluding-game baseline.
games = games[
    (games["game_plays"] >= 10) &
    (games["offense_plays"] > games["game_plays"]) &
    (games["defense_plays"] > games["game_plays"])
].copy()

# Fit a linear trendline:
# x = offense's normal EPA/play
# y = EPA/play increase the offense caused the defense to allow
x = games["offense_epa_excluding_game"]
y = games["defensive_epa_increase"]

slope, intercept = np.polyfit(x, y, 1)
trend_x = np.linspace(x.min(), x.max(), 100)
trend_y = slope * trend_x + intercept

plt.figure(figsize=(10, 7))

plt.scatter(
    x,
    y,
    alpha=0.6,
)

plt.plot(
    trend_x,
    trend_y,
    color="red",
    linewidth=2,
    label=f"Trendline (slope={slope:.3f})",
)

plt.axhline(0, color="black", linewidth=1, alpha=0.5)

plt.xlabel("Offense EPA/play, excluding this game")
plt.ylabel("Increase in defense EPA allowed/play")
plt.title("How Much Offenses Make Defenses Look Worse")
plt.legend()
plt.tight_layout()
plt.show()