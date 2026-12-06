from pathlib import Path
import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent

OUTDIR = ROOT / "accuracy_recall_analysis"
OUTDIR.mkdir(exist_ok=True)

DIMS = [512, 128]
FOLDS = ["A", "B", "C", "D", "E"]

COLORS = {
    512: "tab:blue",
    128: "tab:orange"
}

results = {}
predictions = {}
summary_rows = []


# --------------------------------------------------
# 1. Load predictions
# --------------------------------------------------

def load_predictions(dim, fold):

    path = (
        ROOT
        / f"nested_cv_runs_{dim}"
        / f"outer_{fold}"
        / "predictions.csv"
    )

    with open(path, newline="") as f:

        rows = list(csv.DictReader(f))

    return [
        {
            "case_id": int(r["case_id"]),
            "true_label": int(r["true_label"]),
            "predicted_label": int(r["predicted_label"]),
            "outer_fold": fold
        }
        for r in rows
    ]


# --------------------------------------------------
# 2. Calculate accuracy and recall
# --------------------------------------------------

def calculate_metrics(rows):

    tp = sum(
        r["true_label"] == 1
        and r["predicted_label"] == 1
        for r in rows
    )

    tn = sum(
        r["true_label"] == 0
        and r["predicted_label"] == 0
        for r in rows
    )

    fp = sum(
        r["true_label"] == 0
        and r["predicted_label"] == 1
        for r in rows
    )

    fn = sum(
        r["true_label"] == 1
        and r["predicted_label"] == 0
        for r in rows
    )

    total = tp + tn + fp + fn

    return {
        "total_cases": total,
        "correct": tp + tn,
        "incorrect": fp + fn,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "accuracy": (tp + tn) / total,
        "high_grade_recall": tp / (tp + fn),
        "benign_recall": tn / (tn + fp),
        "balanced_accuracy": (
            tp / (tp + fn)
            + tn / (tn + fp)
        ) / 2
    }


# --------------------------------------------------
# 3. Calculate metrics for each fold and overall
# --------------------------------------------------

for dim in DIMS:

    results[dim] = {}
    predictions[dim] = []

    for fold in FOLDS:

        rows = load_predictions(dim, fold)

        predictions[dim].extend(rows)

        results[dim][fold] = calculate_metrics(rows)

    case_ids = [
        r["case_id"] for r in predictions[dim]
    ]

    if len(case_ids) != 99:
        raise RuntimeError(
            f"{dim}: Expected 99 cases"
        )

    if len(set(case_ids)) != 99:
        raise RuntimeError(
            f"{dim}: Duplicate case IDs"
        )

    results[dim]["Overall"] = calculate_metrics(
        predictions[dim]
    )


# Verify matching cases, labels and outer folds

mapping = {}

for dim in DIMS:

    mapping[dim] = {
        r["case_id"]: (
            r["true_label"],
            r["outer_fold"]
        )
        for r in predictions[dim]
    }

if mapping[512] != mapping[128]:
    raise RuntimeError(
        "Cases, true labels or folds do not match"
    )


# --------------------------------------------------
# 4. Generate grouped bar charts
# --------------------------------------------------

def plot_metric(metric, title, filename):

    groups = FOLDS + ["Overall"]

    x = np.arange(len(groups))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    for i, dim in enumerate(DIMS):

        values = [
            results[dim][group][metric] * 100
            for group in groups
        ]

        positions = x + (i - 0.5) * width

        bars = ax.bar(
            positions,
            values,
            width,
            color=COLORS[dim],
            label=f"{dim} dimensions"
        )

        for bar, value in zip(bars, values):

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{value:.1f}%",
                ha="center",
                fontsize=9
            )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [f"Fold {f}" for f in FOLDS]
        + ["Overall"]
    )

    ax.set_ylim(0, 115)
    ax.set_ylabel("Percentage (%)")

    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold"
    )

    # Separate pooled results from individual folds

    ax.axvline(
        4.5,
        color="gray",
        linestyle="--",
        alpha=0.5
    )

    ax.legend(loc="upper right")

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    path = OUTDIR / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {path}")


plot_metric(
    "accuracy",
    "Classification Accuracy: 512 vs. 128",
    "accuracy_comparison.png"
)

plot_metric(
    "high_grade_recall",
    "High-Grade Recall: 512 vs. 128",
    "high_grade_recall_comparison.png"
)

plot_metric(
    "benign_recall",
    "Benign Recall: 512 vs. 128",
    "benign_recall_comparison.png"
)

plot_metric(
    "balanced_accuracy",
    "Balanced Accuracy: 512 vs. 128",
    "balanced_accuracy_comparison.png"
)


# --------------------------------------------------
# 5. Generate pooled confusion matrices
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(11, 5)
)

max_count = max(
    results[dim]["Overall"][key]
    for dim in DIMS
    for key in ["TN", "FP", "FN", "TP"]
)

for ax, dim in zip(axes, DIMS):

    r = results[dim]["Overall"]

    matrix = np.array([
        [r["TN"], r["FP"]],
        [r["FN"], r["TP"]]
    ])

    ax.imshow(
        matrix,
        cmap="Blues",
        vmin=0,
        vmax=max_count
    )

    for i in range(2):

        for j in range(2):

            value = matrix[i, j]

            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                fontsize=20,
                color=(
                    "white"
                    if value > max_count / 2
                    else "black"
                )
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(
        ["Benign", "High-grade"]
    )

    ax.set_yticklabels(
        ["Benign", "High-grade"]
    )

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    ax.set_title(
        f"{dim} Dimensions\n"
        f"Accuracy: {r['accuracy']:.2%}"
    )

fig.suptitle(
    "Pooled Confusion Matrices",
    fontsize=15,
    fontweight="bold"
)

fig.tight_layout()

fig.savefig(
    OUTDIR / "pooled_confusion_matrices.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# 6. Save numerical summary
# --------------------------------------------------

for scope in FOLDS + ["Overall"]:

    for dim in DIMS:

        summary_rows.append({
            "scope": scope,
            "embedding_dim": dim,
            **results[dim][scope]
        })

csv_path = OUTDIR / "accuracy_recall_summary.csv"

with open(csv_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(summary_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary_rows)


# --------------------------------------------------
# 7. Save case-by-case correctness comparison
# --------------------------------------------------

p512 = {
    r["case_id"]: r
    for r in predictions[512]
}

p128 = {
    r["case_id"]: r
    for r in predictions[128]
}

case_rows = []

for case_id in sorted(p512):

    a = p512[case_id]
    b = p128[case_id]

    correct512 = (
        a["predicted_label"] == a["true_label"]
    )

    correct128 = (
        b["predicted_label"] == b["true_label"]
    )

    case_rows.append({
        "case_id": case_id,
        "outer_fold": a["outer_fold"],
        "true_label": a["true_label"],
        "prediction_512": a["predicted_label"],
        "prediction_128": b["predicted_label"],
        "correct_512": int(correct512),
        "correct_128": int(correct128),
        "prediction_changed": int(
            a["predicted_label"] != b["predicted_label"]
        )
    })

with open(
    OUTDIR / "case_by_case_accuracy.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(case_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(case_rows)


# --------------------------------------------------
# 8. Print results
# --------------------------------------------------

print("\n===== ACCURACY AND RECALL =====")

for scope in FOLDS + ["Overall"]:

    print(f"\n===== {scope} =====")

    for dim in DIMS:

        r = results[dim][scope]

        print(
            f"{dim} dimensions | "
            f"Accuracy: {r['accuracy']:.2%} | "
            f"High-grade recall: "
            f"{r['high_grade_recall']:.2%} | "
            f"Benign recall: "
            f"{r['benign_recall']:.2%}"
        )

        print(
            f"  TP={r['TP']} "
            f"TN={r['TN']} "
            f"FP={r['FP']} "
            f"FN={r['FN']}"
        )

print("\n===== CHANGED PREDICTIONS =====")

for r in case_rows:

    if r["prediction_changed"]:
        print(r)

print(f"\nOutput directory: {OUTDIR}")