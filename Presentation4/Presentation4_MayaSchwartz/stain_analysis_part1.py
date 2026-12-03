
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

df = pd.read_csv(RESULTS_DIR / "stain_attention.csv")

df["diagnosis"] = df["true_label"].map({
    0: "Benign",
    1: "High-grade",
})

present = df[df["stain_present"]].copy()

rng = np.random.default_rng(42)


def save_plot(fig, filename):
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


def attention_boxplot(ax, subset):

    data = [
        subset.loc[
            subset["stain"] == stain,
            "stain_attention"
        ].to_numpy()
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
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)


# ==================================================
# NUMERICAL SUMMARY
# ==================================================

summary = present.groupby("stain")["stain_attention"].agg(
    n_cases="count",
    mean="mean",
    median="median",
    std="std",
    minimum="min",
    maximum="max",
)

summary["missing_cases"] = (
    df["case_id"].nunique() - summary["n_cases"]
)

summary["mean_all_cases"] = (
    df.groupby("stain")["stain_attention"].mean()
)

summary = summary.reindex(STAINS)

summary.to_csv(
    RESULTS_DIR / "part1_attention_summary.csv"
)

print("\nOVERALL STAIN ATTENTION SUMMARY")
print(summary.round(4).to_string())


class_summary = present.groupby(
    ["diagnosis", "stain"]
)["stain_attention"].agg(
    n_cases="count",
    mean="mean",
    median="median",
    std="std",
)

class_summary.to_csv(
    RESULTS_DIR / "part1_attention_by_class.csv"
)

print("\nATTENTION BY TRUE DIAGNOSIS")
print(class_summary.round(4).to_string())


dominant = present.loc[
    present.groupby("case_id")["stain_attention"].idxmax()
]

print("\nDOMINANT STAIN COUNTS")

print(
    dominant["stain"]
    .value_counts()
    .reindex(STAINS, fill_value=0)
)

print("\nDOMINANT STAIN BY DIAGNOSIS")

print(pd.crosstab(
    dominant["diagnosis"],
    dominant["stain"],
))


# ==================================================
# FIGURE 1: Overall attention distributions
# ==================================================

fig, ax = plt.subplots(figsize=(4.5, 4.2))

attention_boxplot(ax, present)

ax.set_ylabel("Share of case attention")
ax.set_title("Overall Stain Attention")

save_plot(
    fig,
    "part1_attention_distribution.png",
)


# ==================================================
# FIGURE 2: Attention by diagnosis
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(6.5, 4.2),
    sharey=True,
)

for ax, diagnosis in zip(
    axes, ["Benign", "High-grade"]
):

    subset = present[
        present["diagnosis"] == diagnosis
    ]

    attention_boxplot(ax, subset)

    n_cases = df.loc[
        df["diagnosis"] == diagnosis,
        "case_id"
    ].nunique()

    ax.set_title(f"{diagnosis} (n={n_cases})")

axes[0].set_ylabel("Share of case attention")

fig.suptitle("Attention by Diagnosis")

save_plot(
    fig,
    "part1_attention_by_diagnosis.png",
)


# ==================================================
# FIGURE 3: Attention across all cases
# ==================================================

wide = df.pivot(
    index="case_id",
    columns="stain",
    values="stain_attention",
)

wide = wide.reindex(columns=STAINS).fillna(0)

metadata = df.drop_duplicates("case_id").set_index(
    "case_id"
)

wide = wide.join(
    metadata[["true_label", "correct"]]
)

wide = wide.sort_values(
    ["true_label", "h&e"],
    ascending=[True, False],
)

fig, ax = plt.subplots(figsize=(8, 3.8))

x = np.arange(len(wide))
bottom = np.zeros(len(wide))

for stain in STAINS:

    values = wide[stain].to_numpy()

    ax.bar(
        x,
        values,
        bottom=bottom,
        color=COLORS[stain],
        width=0.95,
        label=NAMES[stain],
    )

    bottom += values

n_benign = (wide["true_label"] == 0).sum()
n_high_grade = (wide["true_label"] == 1).sum()

ax.axvline(
    n_benign - 0.5,
    color="black",
    linestyle="--",
    linewidth=1,
)

ax.text(
    (n_benign - 1) / 2,
    1.035,
    f"Benign (n={n_benign})",
    ha="center",
    fontweight="bold",
    fontsize=10,
)

ax.text(
    n_benign + (n_high_grade - 1) / 2,
    1.035,
    f"High-grade (n={n_high_grade})",
    ha="center",
    fontweight="bold",
    fontsize=10,
)

incorrect_positions = np.where(
    ~wide["correct"].to_numpy()
)[0]

ax.scatter(
    incorrect_positions,
    np.full(len(incorrect_positions), -0.035),
    color="#CB6262",
    marker="*",
    s=65,
    clip_on=False,
    label="Misclassified",
)

ax.set_ylim(-0.07, 1.10)
ax.set_xlim(-0.6, len(wide) - 0.4)
ax.set_xticks([])
ax.set_yticks(np.linspace(0, 1, 6))

ax.set_xlabel("Cases sorted by diagnosis and H&E attention")
ax.set_ylabel("Attention share")

ax.yaxis.set_major_formatter(PercentFormatter(1))

ax.set_title(
    "Attention Across 99 Cases",
    pad=10,
)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.14),
    ncol=4,
    frameon=False,
    columnspacing=0.9,
    handletextpad=0.4,
)

save_plot(
    fig,
    "part1_attention_all_cases.png",
)


# ==================================================
# FIGURE 4: Misclassified cases
# ==================================================

incorrect = wide[~wide["correct"]]

print("\nMISCLASSIFIED CASES: STAIN ATTENTION")
print(incorrect.round(4).to_string())

if not incorrect.empty:

    fig, ax = plt.subplots(figsize=(4.5, 4.3))

    x = np.arange(len(incorrect))
    bottom = np.zeros(len(incorrect))

    for stain in STAINS:

        values = incorrect[stain].to_numpy()

        ax.bar(
            x,
            values,
            bottom=bottom,
            width=0.65,
            color=COLORS[stain],
            label=NAMES[stain],
        )

        bottom += values

    labels = [
        f"Case {case_id}\n"
        f"{'Benign' if row['true_label'] == 0 else 'High-grade'}"
        for case_id, row in incorrect.iterrows()
    ]

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Attention share")
    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 6))

    ax.yaxis.set_major_formatter(PercentFormatter(1))

    ax.set_title("Misclassified Cases")

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    save_plot(
        fig,
        "part1_attention_misclassified.png",
    )

print("\nPart 1 analysis complete!")
print(f"Figures saved to: {PLOTS_DIR}")
