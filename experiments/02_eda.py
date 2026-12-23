"""Stage 2. Exploratory analysis of the training journeys.

The marker of the group report asked for more analysis of delay by hour and
by weekday. This stage produces it, and it looks at how the Nottingham delay
depends on the Sheffield delay before any model is fitted.

Outputs
    results/raw/02_*.csv, results/figures/fig02_*.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trains import config, plotting  # noqa: E402
from trains.reporting import Summary, ensure_folders, save_table  # noqa: E402

DELAY_BINS = [-300, -100, -50, 0, 50, 100, 150, 200, 300, 400, 600, 900, 1500, 4000]
N_PERMUTATIONS = 2000            # shuffles of weekday within hour for the test of a weekday-by-hour pattern
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", [plotting.BLUE, "#e9e9e9", plotting.RED])


def mean_with_interval(frame, by, column):
    """Group mean with a 95% t interval."""
    grouped = frame.groupby(by, observed=True)[column]
    out = grouped.agg(n="size", mean="mean", sd="std", median="median")
    out["half_width"] = stats.t.ppf(0.975, out["n"] - 1) * out["sd"] / np.sqrt(out["n"])
    return out


def anova_share(frame, by, column):
    """Share of the variance of a column explained by a grouping (eta squared), with the F-test p-value."""
    groups = [g[column].to_numpy() for _, g in frame.groupby(by, observed=True)]
    grand = frame[column].mean()
    between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    total = ((frame[column] - grand) ** 2).sum()
    return between / total, float(stats.f_oneway(*groups).pvalue)


def figure_distributions(train):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.3))
    for ax, column, title in zip(axes, ("shef_delay", "nott_delay", "increment"),
                                 ("Delay on arrival at Sheffield", "Delay on arrival at Nottingham", "Change between Sheffield and Nottingham")):
        clipped = train[column].clip(-600, 1500)
        ax.hist(clipped, bins=np.arange(-600, 1501, 50), color=plotting.BLUE, edgecolor="white", linewidth=0.3)
        ax.axvline(0, color=plotting.INK_SOFT, lw=0.9)
        ax.axvline(train[column].median(), color=plotting.ORANGE, lw=1.5)
        ax.text(train[column].median(), 0.93, f" median {train[column].median():.0f} s", transform=ax.get_xaxis_transform(), fontsize=8.5)
        ax.set_title(title, fontsize=10); ax.set_xlabel("Seconds (values beyond 1,500 are shown at 1,500)")
    axes[0].set_ylabel("Journeys")
    fig.tight_layout()
    return plotting.save(fig, config.RESULTS_FIG, "fig02a_distributions")


def figure_hockey_stick(train, binned):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.6, 4.0))
    shown = train[train["shef_delay"] <= 1500]
    left.scatter(shown["shef_delay"], shown["nott_delay"].clip(upper=1800), s=6, color=plotting.NEUTRAL, alpha=0.6, rasterized=True)
    left.plot(binned["mean_shef"], binned["mean_nott"], marker="o", color=plotting.BLUE, label="Mean within a band of Sheffield delay")
    line = np.array([-300, 1500])
    left.plot(line, line, color=plotting.INK_SOFT, lw=0.9, ls="--", label="No change after Sheffield")
    left.set_xlim(-300, 1500); left.set_ylim(-500, 1800)
    left.set_xlabel("Delay at Sheffield, seconds"); left.set_ylabel("Delay at Nottingham, seconds")
    left.set_title("Nottingham delay against Sheffield delay"); left.legend(loc="upper left")
    right.errorbar(binned["mean_shef"], binned["mean_increment"], yerr=binned["half_width"], marker="o", color=plotting.BLUE, capsize=2.5)
    right.axhline(train["increment"].mean(), color=plotting.ORANGE, lw=1.2)
    right.text(1450, train["increment"].mean() + 8, "overall mean", ha="right", fontsize=8.5, color=plotting.INK)
    right.set_xlim(-300, 1500)
    right.set_xlabel("Delay at Sheffield, seconds"); right.set_ylabel("Mean change after Sheffield, seconds")
    right.set_title("Time made up after Sheffield (95% intervals)")
    fig.tight_layout()
    return plotting.save(fig, config.RESULTS_FIG, "fig02b_sheffield_to_nottingham")


def figure_hour_and_day(by_hour, by_day):
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.0), sharey="row")
    for row, column, label in ((0, "nott_delay", "Mean delay at Nottingham, s"), (1, "increment", "Mean change after Sheffield, s")):
        hour, day = by_hour[column], by_day[column]
        axes[row, 0].errorbar(hour.index, hour["mean"], yerr=hour["half_width"], marker="o", color=plotting.BLUE, capsize=2.5)
        axes[row, 1].errorbar(range(len(day)), day["mean"], yerr=day["half_width"], marker="o", color=plotting.BLUE, capsize=2.5, ls="none")
        axes[row, 1].set_xticks(range(len(day))); axes[row, 1].set_xticklabels([d[:3] for d in day.index])
        axes[row, 0].set_ylabel(label)
    axes[0, 0].set_title("By hour of scheduled arrival at Sheffield"); axes[0, 1].set_title("By weekday")
    axes[1, 0].set_xlabel("Hour"); axes[1, 1].set_xlabel("Weekday")
    fig.suptitle("Delay by hour and by weekday, with 95% intervals", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return plotting.save(fig, config.RESULTS_FIG, "fig02c_hour_and_weekday")


def figure_heatmap(grid, counts):
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    limit = np.nanmax(np.abs(grid.to_numpy() - np.nanmean(grid.to_numpy())))
    centre = float(np.nanmean(grid.to_numpy()))
    image = ax.imshow(grid.to_numpy(), cmap=DIVERGING, norm=TwoSlopeNorm(vcenter=centre, vmin=centre - limit, vmax=centre + limit), aspect="auto")
    ax.set_xticks(range(grid.shape[1])); ax.set_xticklabels(grid.columns)
    ax.set_yticks(range(grid.shape[0])); ax.set_yticklabels(grid.index)
    for i in range(grid.shape[0]):
        for k in range(grid.shape[1]):
            if not np.isnan(grid.iat[i, k]):
                ax.text(k, i, f"{grid.iat[i, k]:.0f}", ha="center", va="center", fontsize=7.5, color=plotting.INK)
    ax.grid(False)
    ax.set_xlabel("Hour of scheduled arrival at Sheffield")
    ax.set_title(f"Mean change after Sheffield by weekday and hour, seconds (about {counts.median():.0f} journeys per cell)")
    fig.colorbar(image, ax=ax, label="Seconds", shrink=0.85)
    return plotting.save(fig, config.RESULTS_FIG, "fig02d_weekday_hour_heatmap")


def figure_route_profile(profile):
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    for (label, part), colour in zip(profile.groupby("group", sort=False), (plotting.BLUE, plotting.AQUA, plotting.ORANGE)):
        ax.plot(part["stop"], part["mean_delay"], marker="o", color=colour, label=label)
    ax.axhline(0, color=plotting.INK_SOFT, lw=0.9)
    ax.set_ylabel("Mean arrival delay, seconds")
    ax.set_title("Delay along the standard route, by outcome at Nottingham")
    ax.legend(loc="upper left")
    return plotting.save(fig, config.RESULTS_FIG, "fig02e_route_profile")


def main():
    ensure_folders()
    plotting.use_style()
    summary = Summary("STAGE 2. EXPLORATORY ANALYSIS")
    journeys = pd.read_parquet(config.DATA_PROCESSED / "journeys.parquet")
    legs = pd.read_parquet(config.DATA_PROCESSED / "legs.parquet")
    historical = pd.read_parquet(config.DATA_PROCESSED / "historical.parquet")
    train = journeys[journeys["split"] == "train"].copy()
    train["day"] = pd.Categorical(train["day"], categories=config.DAY_ORDER, ordered=True)

    # --- Nottingham delay against Sheffield delay ---------------------------
    train["band"] = pd.cut(train["shef_delay"], DELAY_BINS)
    binned = train.groupby("band", observed=True).agg(n=("increment", "size"), mean_shef=("shef_delay", "mean"),
                                                      mean_nott=("nott_delay", "mean"), median_nott=("nott_delay", "median"),
                                                      mean_increment=("increment", "mean"), sd_increment=("increment", "std"))
    binned["half_width"] = stats.t.ppf(0.975, binned["n"] - 1) * binned["sd_increment"] / np.sqrt(binned["n"])
    save_table(binned.reset_index().astype({"band": str}), "02_by_sheffield_delay_band")
    summary.add("Nottingham delay and change after Sheffield, by band of Sheffield delay (seconds)", binned.drop(columns="half_width").round(1))

    # --- Hour and weekday ---------------------------------------------------
    by_hour = {column: mean_with_interval(train, "hour", column) for column in ("nott_delay", "increment", "shef_delay")}
    by_day = {column: mean_with_interval(train, "day", column) for column in ("nott_delay", "increment", "shef_delay")}
    hour_table = pd.concat({k: v[["n", "mean", "median", "half_width"]] for k, v in by_hour.items()}, axis=1)
    day_table = pd.concat({k: v[["n", "mean", "median", "half_width"]] for k, v in by_day.items()}, axis=1)
    save_table(hour_table, "02_by_hour", index=True)
    save_table(day_table, "02_by_weekday", index=True)
    summary.add("By hour (means in seconds)", pd.DataFrame({"journeys": by_hour["increment"]["n"], "Sheffield delay": by_hour["shef_delay"]["mean"],
                                                            "Nottingham delay": by_hour["nott_delay"]["mean"], "change after Sheffield": by_hour["increment"]["mean"]}).round(1))
    summary.add("By weekday (means in seconds)", pd.DataFrame({"journeys": by_day["increment"]["n"], "Sheffield delay": by_day["shef_delay"]["mean"],
                                                               "Nottingham delay": by_day["nott_delay"]["mean"], "change after Sheffield": by_day["increment"]["mean"]}).round(1))
    explained = pd.DataFrame([{"grouping": grouping, "target": column, "share_of_variance": share, "p_value": p}
                              for grouping in ("hour", "day") for column in ("nott_delay", "increment", "shef_delay")
                              for share, p in [anova_share(train, grouping, column)]])
    train["day_hour"] = train["day"].astype(str) + "_" + train["hour"].astype(str)
    share, p = anova_share(train, "day_hour", "increment")
    cells, hours = train["day_hour"].nunique(), train["hour"].nunique()
    explained.loc[len(explained)] = {"grouping": f"weekday and hour together ({cells} cells with data)", "target": "increment",
                                     "share_of_variance": share, "p_value": p}
    # The share that the cell means would take if only the hour mattered, and two tests of the cells against hour alone.
    # The F test assumes well-behaved errors. The permutation test does not. It shuffles the weekday within each hour.
    hour_share = anova_share(train, "hour", "increment")[0]
    f_value = ((share - hour_share) / (cells - hours)) / ((1 - share) / (len(train) - cells))
    rng = np.random.default_rng(config.RANDOM_STATE)
    shuffled, permuted = train[["hour", "day", "increment"]].copy(), []
    for _ in range(N_PERMUTATIONS):
        shuffled["day"] = shuffled.groupby("hour", observed=True)["day"].transform(lambda values: rng.permutation(values.to_numpy()))
        shuffled["cell"] = shuffled["day"].astype(str) + "_" + shuffled["hour"].astype(str)
        permuted.append(anova_share(shuffled, "cell", "increment")[0])
    permuted = np.array(permuted)
    explained.loc[len(explained)] = {"grouping": "expected for the cells if only the hour mattered (formula)", "target": "increment",
                                     "share_of_variance": hour_share + (1 - hour_share) * (cells - hours) / (len(train) - hours),
                                     "p_value": np.nan}
    explained.loc[len(explained)] = {"grouping": f"mean over {N_PERMUTATIONS} shuffles of weekday within hour", "target": "increment",
                                     "share_of_variance": float(permuted.mean()), "p_value": np.nan}
    explained.loc[len(explained)] = {"grouping": "cells beyond hour alone, F test", "target": "increment",
                                     "share_of_variance": share - hour_share,
                                     "p_value": float(stats.f.sf(f_value, cells - hours, len(train) - cells))}
    explained.loc[len(explained)] = {"grouping": "cells beyond hour alone, permutation test", "target": "increment",
                                     "share_of_variance": share - hour_share,
                                     "p_value": float((1 + (permuted >= share).sum()) / (1 + N_PERMUTATIONS))}
    save_table(explained, "02_variance_explained_by_time")
    summary.add("Share of variance explained by hour and by weekday (one-way analysis of variance)", explained)

    grid = train.pivot_table(index="day", columns="hour", values="increment", aggfunc="mean", observed=True)
    counts = train.pivot_table(index="day", columns="hour", values="increment", aggfunc="size", observed=True)
    save_table(grid.round(1), "02_increment_by_weekday_and_hour", index=True)

    # --- Delay along the route ----------------------------------------------
    standard = legs[(legs["split"] == "train") & (legs["n_legs"] == 4)].merge(train[["journey_id", "nott_delay", "route"]], on="journey_id")
    standard = standard[standard["route"] == "LEEDS>WKFLDKG>BNSLY>MEADWHL>SHEFFLD"]
    standard["group"] = pd.cut(standard["nott_delay"], [-np.inf, 0, config.SEVERE_DELAY_SECONDS, np.inf],
                               labels=["Early at Nottingham", "Up to ten minutes late", "More than ten minutes late"])
    stops = {0: "Wakefield", 1: "Barnsley", 2: "Meadowhall", 3: "Sheffield"}
    profile = standard.groupby(["group", "leg"], observed=True)["arr_delay"].mean().rename("mean_delay").reset_index()
    profile["stop"] = profile["leg"].map(stops)
    origin = standard[standard["leg"] == 0].groupby("group", observed=True)["dep_delay"].mean().rename("mean_delay").reset_index().assign(leg=-1, stop="Leeds (departure)")
    final = standard[standard["leg"] == 3].groupby("group", observed=True)["nott_delay"].mean().rename("mean_delay").reset_index().assign(leg=4, stop="Nottingham")
    profile = pd.concat([origin, profile, final]).sort_values(["group", "leg"])
    save_table(profile, "02_route_profile")
    summary.add("Mean delay along the standard route by outcome (seconds)", profile.pivot(index="group", columns="stop", values="mean_delay")[
        ["Leeds (departure)", "Wakefield", "Barnsley", "Meadowhall", "Sheffield", "Nottingham"]].round(0))

    # --- Congestion against its historical level ----------------------------
    matched = train.merge(historical, on=["day", "hour"], how="left")
    rows = []
    for station in ("leeds", "sheffield", "nottingham"):
        for measure in ("trains", "av_delay"):
            current, usual = matched[f"{station}_{measure}"], matched[f"hist_{station}_{measure}"]
            rows.append({"variable": f"{station}_{measure}", "mean_current": current.mean(), "mean_historical": usual.mean(),
                         "corr_current_with_historical": current.corr(usual),
                         "corr_deviation_with_increment": (current - usual).corr(matched["increment"]),
                         "corr_current_with_increment": current.corr(matched["increment"])})
    congestion = pd.DataFrame(rows)
    save_table(congestion, "02_congestion_against_history")
    summary.add("Congestion at the time of travel against the historical level for the same weekday and hour", congestion.round(3))

    # --- Size of the tail ---------------------------------------------------
    squared = (train["increment"] - train["increment"].mean()) ** 2
    ordered = squared.sort_values(ascending=False)
    tail = pd.DataFrame([{"journeys": len(train), "variance_of_increment": squared.mean(),
                          "share_of_variance_from_top_1_percent": ordered.head(int(len(train) * 0.01)).sum() / squared.sum(),
                          "share_of_variance_from_top_5_percent": ordered.head(int(len(train) * 0.05)).sum() / squared.sum(),
                          "journeys_losing_more_than_5_minutes_after_sheffield": int((train["increment"] > 300).sum())}])
    save_table(tail, "02_tail_of_increment")
    summary.add("How much of the variance of the increment comes from a few journeys", tail.T)

    figure_distributions(train)
    figure_hockey_stick(train, binned)
    figure_hour_and_day(by_hour, by_day)
    figure_heatmap(grid, counts.stack())
    figure_route_profile(profile)
    summary.write("02_eda")


if __name__ == "__main__":
    main()
