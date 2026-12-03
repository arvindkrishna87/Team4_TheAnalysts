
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

df = pd.read_csv(
    RESULTS_DIR / "stain_rank_summary.csv"
)

predictions = pd.read_csv(
    RESULTS_DIR / "case_predictions.csv"
)

patches = pd.read_csv(
    RESULTS_DIR / "patch_contributions.csv"
)

df = df.merge(
    predictions[
        [
            "outer_fold",
            "case_id",
            "true_label",
            "correct",
        ]
    ],
    on=["outer_fold", "case_id"],
    validate="many_to_one",
)

df["diagnosis"] = df["true_label"].map({
    0: "Benign",
    1: "High-grade",
})

patches["diagnosis"] = patches["true_label"].map({
    0: "Benign",
    1: "High-grade",
})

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


def shared_legend(fig, ax, ncol=3):

    handles, labels = ax.get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=ncol,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.4,
    )


def stain_boxplot(ax, subset, metric):

    data = [
        subset.loc[
            subset["stain"] == stain,
            metric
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

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([NAMES[s] for s in STAINS])
    ax.set_xlim(0.5, 3.5)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)


# ==================================================
# NUMERICAL SUMMARIES
# ==================================================

metrics = [
    "mean_normalized_rank",
    "median_normalized_rank",
    "pct_patches_in_top_10_percent",
    "pct_patches_in_top_25_percent",
]

summary = (
    df.groupby("stain")[metrics]
    .mean()
    .reindex(STAINS)
)

summary.to_csv(
    RESULTS_DIR / "part3_rank_summary.csv"
)

print("\nOVERALL PATCH RANKING SUMMARY")
print(summary.round(4).to_string())


class_summary = df.groupby(
    ["diagnosis", "stain"]
)[metrics].mean()

class_summary.to_csv(
    RESULTS_DIR / "part3_rank_by_class.csv"
)

print("\nPATCH RANKINGS BY DIAGNOSIS")
print(class_summary.round(4).to_string())


# ==================================================
# TOP PATCH REPRESENTATION AND ENRICHMENT
# ==================================================

patches["top_10"] = (
    patches["normalized_rank"] < 0.10
)

patches["top_25"] = (
    patches["normalized_rank"] < 0.25
)

representation = patches.groupby(
    ["outer_fold", "case_id", "stain"]
).agg(
    n_patches=("normalized_rank", "size"),
    n_top_10=("top_10", "sum"),
    n_top_25=("top_25", "sum"),
).reset_index()

case_groups = representation.groupby(
    ["outer_fold", "case_id"]
)

representation["total_case_patches"] = (
    case_groups["n_patches"].transform("sum")
)

representation["total_top_10"] = (
    case_groups["n_top_10"].transform("sum")
)

representation["total_top_25"] = (
    case_groups["n_top_25"].transform("sum")
)

representation["patch_share"] = (
    representation["n_patches"]
    / representation["total_case_patches"]
)

representation["top_10_share"] = (
    representation["n_top_10"]
    / representation["total_top_10"].replace(0, np.nan)
)

representation["top_25_share"] = (
    representation["n_top_25"]
    / representation["total_top_25"].replace(0, np.nan)
)

representation["top_10_enrichment"] = (
    representation["top_10_share"]
    / representation["patch_share"]
)

representation["top_25_enrichment"] = (
    representation["top_25_share"]
    / representation["patch_share"]
)

representation = representation.merge(
    predictions[
        [
            "outer_fold",
            "case_id",
            "true_label",
            "correct",
        ]
    ],
    on=["outer_fold", "case_id"],
    validate="many_to_one",
)

representation["diagnosis"] = (
    representation["true_label"].map({
        0: "Benign",
        1: "High-grade",
    })
)

representation.to_csv(
    RESULTS_DIR / "part3_case_enrichment.csv",
    index=False,
)

enrichment_metrics = [
    "patch_share",
    "top_10_share",
    "top_25_share",
    "top_10_enrichment",
    "top_25_enrichment",
]

enrichment_summary = representation.groupby(
    ["diagnosis", "stain"]
)[enrichment_metrics].mean()

enrichment_summary.to_csv(
    RESULTS_DIR / "part3_enrichment_by_class.csv"
)

print("\nTOP ATTENTION PATCH REPRESENTATION")
print(enrichment_summary.round(4).to_string())


# ==================================================
# FIGURE 1: Normalized rank distributions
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

    stain_boxplot(
        ax,
        subset,
        "mean_normalized_rank",
    )

    ax.axhline(
        0.5,
        color="gray",
        linestyle="--",
        linewidth=1,
    )

    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_title(diagnosis)

axes[0].set_ylabel(
    "Mean normalized rank\n(lower = higher attention)"
)

fig.suptitle("Patch Attention Rankings")

save_plot(
    fig,
    "part3_normalized_rank.png",
)


# ==================================================
# FIGURE 2: Full patch rank distributions
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(7, 4.3),
    sharey=True,
)

for ax, diagnosis in zip(
    axes, ["Benign", "High-grade"]
):

    subset = patches[
        patches["diagnosis"] == diagnosis
    ]

    for stain in STAINS:

        values = np.sort(
            subset.loc[
                subset["stain"] == stain,
                "normalized_rank"
            ].to_numpy()
        )

        if len(values) == 0:
            continue

        cumulative = (
            np.arange(1, len(values) + 1)
            / len(values)
        )

        ax.step(
            np.r_[0, values, 1],
            np.r_[0, cumulative, 1],
            where="post",
            color=COLORS[stain],
            label=NAMES[stain],
            linewidth=2,
        )

    ax.plot(
        [0, 1],
        [0, 1],
        color="gray",
        linestyle="--",
        linewidth=1,
        label="Uniform",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])

    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))

    ax.set_xlabel("Normalized rank")
    ax.set_title(diagnosis)
    ax.grid(alpha=0.2)
    ax.set_aspect("equal", adjustable="box")

axes[0].set_ylabel("Cumulative share of stain patches")

fig.suptitle("Patch Rank Distributions")

shared_legend(fig, axes[0], ncol=4)

save_plot(
    fig,
    "part3_rank_distribution.png",
    legend=True,
)


# ==================================================
# FIGURE 3: Top 10% and top 25% membership
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(6.5, 4.2),
    sharey=True,
)

x = np.arange(len(STAINS))
width = 0.36

for ax, diagnosis in zip(
    axes, ["Benign", "High-grade"]
):

    subset = df[df["diagnosis"] == diagnosis]

    means = subset.groupby("stain")[
        [
            "pct_patches_in_top_10_percent",
            "pct_patches_in_top_25_percent",
        ]
    ].mean().reindex(STAINS)

    ax.bar(
        x - width / 2,
        means["pct_patches_in_top_10_percent"],
        width,
        color="#537FA5",
        label="Top 10%",
    )

    ax.bar(
        x + width / 2,
        means["pct_patches_in_top_25_percent"],
        width,
        color="#A7C5DD",
        label="Top 25%",
    )

    ax.axhline(
        10,
        color="#537FA5",
        linestyle="--",
        alpha=0.7,
    )

    ax.axhline(
        25,
        color="#A7C5DD",
        linestyle="--",
        alpha=0.7,
    )

    ax.set_xticks(x)
    ax.set_xticklabels([NAMES[s] for s in STAINS])
    ax.set_xlim(-0.5, 2.5)
    ax.set_title(diagnosis)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

axes[0].set_ylabel("Share of stain patches")

fig.suptitle("Highest-Attention Patch Membership")

shared_legend(fig, axes[0], ncol=2)

save_plot(
    fig,
    "part3_top_patch_membership.png",
    legend=True,
)


# ==================================================
# FIGURE 4: Stain composition of top patches
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(6.5, 4.2),
    sharey=True,
)

for ax, diagnosis in zip(
    axes, ["Benign", "High-grade"]
):

    subset = representation[
        representation["diagnosis"] == diagnosis
    ]

    means = subset.groupby("stain")[
        [
            "patch_share",
            "top_10_share",
            "top_25_share",
        ]
    ].mean().reindex(STAINS)

    bottom = np.zeros(3)

    for stain in STAINS:

        values = means.loc[stain].to_numpy()

        ax.bar(
            np.arange(3),
            values,
            bottom=bottom,
            color=COLORS[stain],
            width=0.72,
            label=NAMES[stain],
        )

        # Label sufficiently large segments

        for j, value in enumerate(values):

            if value >= 0.10:

                ax.text(
                    j,
                    bottom[j] + value / 2,
                    f"{value * 100:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color="black",
                )

        bottom += values

    ax.set_xticks([0, 1, 2])

    ax.set_xticklabels([
        "All",
        "Top 10%",
        "Top 25%",
    ])

    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 6))

    ax.yaxis.set_major_formatter(PercentFormatter(1))

    ax.set_title(diagnosis)

axes[0].set_ylabel("Share of patches")

fig.suptitle("Stain Composition of Top Patches")

shared_legend(fig, axes[0], ncol=3)

save_plot(
    fig,
    "part3_top_patch_composition.png",
    legend=True,
)


# ==================================================
# FIGURE 5: Top 10% enrichment
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(6.5, 4.2),
    sharey=True,
)

for ax, diagnosis in zip(
    axes, ["Benign", "High-grade"]
):

    subset = representation[
        representation["diagnosis"] == diagnosis
    ]

    stain_boxplot(
        ax,
        subset,
        "top_10_enrichment",
    )

    ax.axhline(
        1,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax.set_title(diagnosis)

axes[0].set_ylabel("Top 10% enrichment ratio")

fig.suptitle("Top Patch Enrichment")

save_plot(
    fig,
    "part3_top10_enrichment.png",
)


# ==================================================
# FIGURE 6: Per-case normalized rank heatmap
# ==================================================

wide = df.pivot(
    index="case_id",
    columns="stain",
    values="mean_normalized_rank",
).reindex(columns=STAINS)

metadata = df.drop_duplicates("case_id").set_index(
    "case_id"
)

wide = wide.join(
    metadata[["true_label", "correct"]]
)

wide = wide.sort_values(
    ["true_label", "h&e"],
    ascending=[True, True],
)

fig, ax = plt.subplots(figsize=(8, 3.2))

im = ax.imshow(
    wide[STAINS].to_numpy().T,
    aspect="auto",
    cmap="viridis_r",
    vmin=0,
    vmax=1,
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
    ~wide["correct"].to_numpy()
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

cbar.set_label("Mean normalized rank")

fig.suptitle("Patch Attention Rankings by Case")

save_plot(
    fig,
    "part3_rank_heatmap.png",
)


# ==================================================
# MISCLASSIFIED CASE SUMMARY
# ==================================================

incorrect = df[~df["correct"]]

print("\nMISCLASSIFIED CASE PATCH RANKINGS")

print(
    incorrect[
        [
            "case_id",
            "diagnosis",
            "stain",
            "mean_normalized_rank",
            "median_normalized_rank",
            "pct_patches_in_top_10_percent",
            "pct_patches_in_top_25_percent",
        ]
    ].round(4).to_string(index=False)
)

print("\nMISCLASSIFIED CASE ENRICHMENT")

print(
    representation.loc[
        ~representation["correct"],
        [
            "case_id",
            "diagnosis",
            "stain",
            "patch_share",
            "top_10_share",
            "top_10_enrichment",
        ]
    ].round(4).to_string(index=False)
)

print("\nPart 3 analysis complete!")
print(f"Figures saved to: {PLOTS_DIR}")
