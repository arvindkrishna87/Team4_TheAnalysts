
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "stain_analysis_results"
PLOTS_DIR = RESULTS_DIR / "figures"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

STAINS = ["h&e", "melan", "sox10"]

NAMES = {
    "h&e": "H&E",
    "melan": "Melan-A",
    "sox10": "SOX10",
}

COLORS = {
    "h&e": "#9875B9",
    "melan": "#D6A052",
    "sox10": "#639BBF",
}

CORRECT_COLOR = "#36966E"
INCORRECT_COLOR = "#CB6262"

df = pd.read_csv(
    RESULTS_DIR / "stain_contribution_summary.csv"
)

df["diagnosis"] = df["true_label"].map({
    0: "Benign",
    1: "High-grade",
})

denominator = (
    df["total_correct_strength"]
    + df["total_incorrect_strength"]
)

df["pct_correct_strength"] = (
    100 * df["total_correct_strength"]
    / denominator.replace(0, np.nan)
)

df["net_correct_contribution"] = (
    df["total_correct_strength"]
    - df["total_incorrect_strength"]
)

rng = np.random.default_rng(42)


def save_plot(fig, filename, legend=False):

    if legend:
        fig.tight_layout(
            pad=0.6,
            w_pad=0.8,
            h_pad=0.6,
            rect=[0, 0.09, 1, 1],
        )
    else:
        fig.tight_layout(
            pad=0.6,
            w_pad=0.8,
            h_pad=0.6,
        )

    fig.savefig(
        PLOTS_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.06,
        facecolor="white",
    )

    plt.close(fig)
    print(f"Saved {filename}")


def shared_legend(fig, ax, ncol=2):

    handles, labels = ax.get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=ncol,
        frameon=False,
        columnspacing=1.1,
        handletextpad=0.4,
    )


# ==================================================
# NUMERICAL SUMMARIES
# ==================================================

metrics = [
    "pct_correct_direction",
    "pct_incorrect_direction",
    "pct_neutral",
    "total_correct_strength",
    "total_incorrect_strength",
    "correct_strength_per_patch",
    "incorrect_strength_per_patch",
    "mean_correct_patch_strength",
    "mean_incorrect_patch_strength",
    "pct_correct_strength",
    "net_correct_contribution",
]

summary = (
    df.groupby("stain")[metrics]
    .mean()
    .reindex(STAINS)
)

summary.to_csv(
    RESULTS_DIR / "part2_contribution_summary.csv"
)

print("\nOVERALL MEAN CONTRIBUTION METRICS")
print(summary.round(5).T.to_string())


class_summary = df.groupby(
    ["diagnosis", "stain"]
)[metrics].mean()

class_summary.to_csv(
    RESULTS_DIR / "part2_contribution_by_class.csv"
)

print("\nCONTRIBUTION METRICS BY DIAGNOSIS")
print(class_summary.round(5).T.to_string())


pooled = df.groupby("stain")[
    [
        "n_patches",
        "n_correct_direction",
        "n_incorrect_direction",
        "n_neutral",
        "total_correct_strength",
        "total_incorrect_strength",
    ]
].sum().reindex(STAINS)

pooled["pct_correct_direction"] = (
    100 * pooled["n_correct_direction"]
    / pooled["n_patches"]
)

pooled["pct_correct_strength"] = (
    100 * pooled["total_correct_strength"]
    / (
        pooled["total_correct_strength"]
        + pooled["total_incorrect_strength"]
    ).replace(0, np.nan)
)

pooled.to_csv(
    RESULTS_DIR / "part2_pooled_patch_summary.csv"
)

print("\nPOOLED PATCH-LEVEL SUMMARY")
print(pooled.round(5).to_string())


# ==================================================
# FIGURE 1: Correct contribution direction
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(6.5, 4.2),
    sharey=True,
)

for ax, diagnosis in zip(
    axes, ["Benign", "High-grade"]
):

    subset = df[df["diagnosis"] == diagnosis]

    data = [
        subset.loc[
            subset["stain"] == stain,
            "pct_correct_direction"
        ].dropna().to_numpy()
        for stain in STAINS
    ]

    bp = ax.boxplot(
        data,
        patch_artist=True,
        widths=0.55,
        showfliers=False,
        medianprops={
            "color": "black",
            "linewidth": 2,
        },
    )

    for i, stain in enumerate(STAINS):

        bp["boxes"][i].set_facecolor(COLORS[stain])
        bp["boxes"][i].set_alpha(0.45)

        jitter = rng.uniform(
            -0.16, 0.16, len(data[i])
        )

        ax.scatter(
            i + 1 + jitter,
            data[i],
            color=COLORS[stain],
            alpha=0.55,
            s=17,
            edgecolors="none",
        )

    ax.axhline(
        50,
        color="gray",
        linestyle="--",
        linewidth=1,
    )

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([NAMES[s] for s in STAINS])
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(-3, 103)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter(100))

    ax.set_title(diagnosis)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

axes[0].set_ylabel("Patches supporting true diagnosis")

fig.suptitle("Patch Contribution Direction")

save_plot(
    fig,
    "part2_correct_direction.png",
)


# ==================================================
# FIGURES 2 AND 3: Contribution strength
# ==================================================

def plot_strength(
    correct_metric,
    incorrect_metric,
    ylabel,
    title,
    filename,
):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(6.3, 4.2),
        sharey=True,
    )

    x = np.arange(len(STAINS))
    width = 0.36

    for ax, diagnosis in zip(
        axes, ["Benign", "High-grade"]
    ):

        subset = df[df["diagnosis"] == diagnosis]

        means = subset.groupby("stain")[
            [correct_metric, incorrect_metric]
        ].mean().reindex(STAINS)

        ax.bar(
            x - width / 2,
            means[correct_metric],
            width,
            color=CORRECT_COLOR,
            label="Correct direction",
        )

        ax.bar(
            x + width / 2,
            means[incorrect_metric],
            width,
            color=INCORRECT_COLOR,
            label="Incorrect direction",
        )

        ax.set_xticks(x)
        ax.set_xticklabels([NAMES[s] for s in STAINS])
        ax.set_title(diagnosis)
        ax.set_xlim(-0.5, 2.5)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    axes[0].set_ylabel(ylabel)

    fig.suptitle(title)

    shared_legend(fig, axes[0])

    save_plot(
        fig,
        filename,
        legend=True,
    )


plot_strength(
    "total_correct_strength",
    "total_incorrect_strength",
    "Mean total absolute contribution",
    "Total Contribution Strength",
    "part2_total_strength.png",
)

plot_strength(
    "correct_strength_per_patch",
    "incorrect_strength_per_patch",
    "Mean contribution per stain patch",
    "Contribution Strength per Patch",
    "part2_strength_per_patch.png",
)


# ==================================================
# FIGURE 4: Direction versus strength
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(7, 4.3),
    sharex=True,
    sharey=True,
)

for ax, diagnosis in zip(
    axes, ["Benign", "High-grade"]
):

    subset = df[df["diagnosis"] == diagnosis]

    for stain in STAINS:

        stain_df = subset[subset["stain"] == stain]

        ax.scatter(
            stain_df["pct_correct_direction"],
            stain_df["pct_correct_strength"],
            color=COLORS[stain],
            label=NAMES[stain],
            alpha=0.65,
            s=24,
        )

    ax.plot(
        [0, 100],
        [0, 100],
        linestyle="--",
        color="gray",
        linewidth=1,
    )

    ax.axvline(50, color="gray", alpha=0.3)
    ax.axhline(50, color="gray", alpha=0.3)

    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)

    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])

    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.yaxis.set_major_formatter(PercentFormatter(100))

    ax.set_title(diagnosis)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Correct-direction patches")

axes[0].set_ylabel("Correct-direction strength")

fig.suptitle("Patch Direction vs. Strength")

shared_legend(fig, axes[0], ncol=3)

save_plot(
    fig,
    "part2_direction_vs_strength.png",
    legend=True,
)


# ==================================================
# FIGURE 5: Per-case contribution heatmap
# ==================================================

wide = df.pivot(
    index="case_id",
    columns="stain",
    values="pct_correct_strength",
).reindex(columns=STAINS)

metadata = df.drop_duplicates("case_id").set_index(
    "case_id"
)

wide = wide.join(
    metadata[["true_label", "prediction_correct"]]
)

wide = wide.sort_values(
    ["true_label", "h&e"],
    ascending=[True, False],
)

fig, ax = plt.subplots(figsize=(8, 3.2))

im = ax.imshow(
    wide[STAINS].to_numpy().T,
    aspect="auto",
    cmap="RdYlGn",
    vmin=0,
    vmax=100,
    interpolation="nearest",
)

ax.set_yticks([0, 1, 2])
ax.set_yticklabels([NAMES[s] for s in STAINS])
ax.set_xticks([])

n_benign = (wide["true_label"] == 0).sum()
n_high_grade = (wide["true_label"] == 1).sum()

ax.axvline(
    n_benign - 0.5,
    color="black",
    linewidth=1.5,
)

ax.text(
    (n_benign - 1) / 2,
    -0.75,
    "Benign",
    ha="center",
    fontweight="bold",
    fontsize=10,
)

ax.text(
    n_benign + (n_high_grade - 1) / 2,
    -0.75,
    "High-grade",
    ha="center",
    fontweight="bold",
    fontsize=10,
)

incorrect_positions = np.where(
    ~wide["prediction_correct"].to_numpy()
)[0]

ax.scatter(
    incorrect_positions,
    np.full(len(incorrect_positions), 2.75),
    color="black",
    marker="*",
    s=55,
    clip_on=False,
)

ax.set_xlabel(
    "Held-out cases (* misclassified)",
    labelpad=12,
)

cbar = fig.colorbar(
    im,
    ax=ax,
    pad=0.02,
    fraction=0.035,
)

cbar.set_label("Correct strength")
cbar.ax.yaxis.set_major_formatter(PercentFormatter(100))

fig.suptitle("Correct Contribution Strength by Case")

save_plot(
    fig,
    "part2_strength_heatmap.png",
)


# ==================================================
# FIGURE 6: Misclassified case contributions
# ==================================================

incorrect = df[~df["prediction_correct"]]

print("\nMISCLASSIFIED CASE CONTRIBUTIONS")

print(
    incorrect[
        [
            "case_id",
            "diagnosis",
            "stain",
            "pct_correct_direction",
            "total_correct_strength",
            "total_incorrect_strength",
            "pct_correct_strength",
            "net_correct_contribution",
        ]
    ].round(4).to_string(index=False)
)

if not incorrect.empty:

    case_ids = sorted(
        incorrect["case_id"].unique()
    )

    fig, axes = plt.subplots(
        1,
        len(case_ids),
        figsize=(2.5 * len(case_ids), 4.3),
        sharey=True,
        squeeze=False,
    )

    for ax, case_id in zip(axes[0], case_ids):

        subset = incorrect[
            incorrect["case_id"] == case_id
        ]

        values = subset.set_index("stain").reindex(STAINS)

        x = np.arange(len(STAINS))

        ax.bar(
            x,
            values["total_correct_strength"],
            color=CORRECT_COLOR,
            width=0.65,
            label="Supports true diagnosis",
        )

        ax.bar(
            x,
            -values["total_incorrect_strength"],
            color=INCORRECT_COLOR,
            width=0.65,
            label="Opposes true diagnosis",
        )

        ax.axhline(
            0,
            color="black",
            linewidth=1,
        )

        ax.set_xticks(x)
        ax.set_xticklabels([NAMES[s] for s in STAINS])

        diagnosis = subset["diagnosis"].iloc[0]

        ax.set_title(
            f"Case {case_id}\nTrue: {diagnosis}",
            fontsize=11,
        )

        ax.set_xlim(-0.5, 2.5)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    axes[0][0].set_ylabel(
        "Directional contribution strength"
    )

    fig.suptitle("Misclassified Case Contributions")

    shared_legend(fig, axes[0][0])

    save_plot(
        fig,
        "part2_misclassified_contributions.png",
        legend=True,
    )

print("\nPart 2 analysis complete!")
print(f"Figures saved to: {PLOTS_DIR}")
