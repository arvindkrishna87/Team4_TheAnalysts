import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "case_confidence_analysis"
OUTDIR.mkdir(exist_ok=True)

PATH_512 = ROOT / "nested_cv_runs_512"
PATH_128 = ROOT / "nested_cv_runs_128"


# --------------------------------------------------
# 1. Load predictions
# --------------------------------------------------

def load_predictions(base_dir):

    predictions = {}

    for csv_path in sorted(
        base_dir.glob("outer_*/predictions.csv")
    ):

        with open(csv_path, newline="") as f:

            for row in csv.DictReader(f):

                case_id = int(row["case_id"])

                if case_id in predictions:
                    raise RuntimeError(
                        f"Duplicate case: {case_id}"
                    )

                true_label = int(row["true_label"])
                predicted_label = int(row["predicted_label"])

                prob_high_grade = float(row["prob_high_grade"])
                prob_benign = float(row["prob_benign"])

                if not 0 <= prob_high_grade <= 1:
                    raise RuntimeError(
                        f"Invalid probability for case {case_id}"
                    )

                if not 0 <= prob_benign <= 1:
                    raise RuntimeError(
                        f"Invalid benign probability for case {case_id}"
                    )

                if not np.isclose(
                    prob_high_grade + prob_benign,
                    1.0,
                    atol=1e-6
                ):
                    raise RuntimeError(
                        f"Probabilities do not sum to 1: {case_id}"
                    )

                if true_label not in [0, 1]:
                    raise RuntimeError(
                        f"Invalid true label for case {case_id}"
                    )

                if predicted_label not in [0, 1]:
                    raise RuntimeError(
                        f"Invalid predicted label for case {case_id}"
                    )

                predictions[case_id] = {
                    "case_id": case_id,
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    "prob_high_grade": prob_high_grade,
                    "correct": predicted_label == true_label,
                    "outer_fold": csv_path.parent.name
                }

    return predictions


pred512 = load_predictions(PATH_512)
pred128 = load_predictions(PATH_128)


# --------------------------------------------------
# 2. Verify both dimensions contain the same 99 cases
# --------------------------------------------------

if len(pred512) != 99:
    raise RuntimeError(
        f"512 contains {len(pred512)} cases instead of 99."
    )

if len(pred128) != 99:
    raise RuntimeError(
        f"128 contains {len(pred128)} cases instead of 99."
    )

if set(pred512) != set(pred128):
    raise RuntimeError(
        f"Case IDs do not match between dimensions.\n"
        f"Missing in 512: {sorted(set(pred128) - set(pred512))}\n"
        f"Missing in 128: {sorted(set(pred512) - set(pred128))}"
    )

case_ids = sorted(pred512)

print(f"Verified {len(case_ids)} matching cases.")
print(f"Original case IDs: {case_ids}")


# --------------------------------------------------
# 3. Merge predictions in original case ID order
# --------------------------------------------------

merged = []

for plot_index, case_id in enumerate(case_ids, start=1):

    a = pred512[case_id]
    b = pred128[case_id]

    if a["true_label"] != b["true_label"]:
        raise RuntimeError(
            f"True label mismatch for case {case_id}"
        )

    if a["outer_fold"] != b["outer_fold"]:
        raise RuntimeError(
            f"Outer fold mismatch for case {case_id}"
        )

    if a["correct"] and b["correct"]:
        comparison = "both_correct"

    elif not a["correct"] and not b["correct"]:
        comparison = "both_wrong"

    elif a["correct"]:
        comparison = "only_512_correct"

    else:
        comparison = "only_128_correct"

    merged.append({
        "plot_index": plot_index,
        "case_id": case_id,
        "true_label": a["true_label"],
        "prob_512": a["prob_high_grade"],
        "prob_128": b["prob_high_grade"],
        "pred_512": a["predicted_label"],
        "pred_128": b["predicted_label"],
        "correct_512": a["correct"],
        "correct_128": b["correct"],
        "outer_fold": a["outer_fold"],
        "abs_diff": abs(
            a["prob_high_grade"] - b["prob_high_grade"]
        ),
        "comparison": comparison
    })

n = len(merged)


# --------------------------------------------------
# 4. Calculate summary statistics
# --------------------------------------------------

both_correct = sum(
    r["comparison"] == "both_correct" for r in merged
)

both_wrong = sum(
    r["comparison"] == "both_wrong" for r in merged
)

only_512 = sum(
    r["comparison"] == "only_512_correct" for r in merged
)

only_128 = sum(
    r["comparison"] == "only_128_correct" for r in merged
)

correct_512 = sum(r["correct_512"] for r in merged)
correct_128 = sum(r["correct_128"] for r in merged)


# --------------------------------------------------
# 5. Generate case-level confidence plot
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 26))


# Horizontal connecting lines
for r in merged:

    ax.plot(
        [r["prob_512"], r["prob_128"]],
        [r["plot_index"], r["plot_index"]],
        color="gray",
        linewidth=1.0,
        alpha=0.6,
        zorder=1
    )


# True labels
ax.scatter(
    [r["true_label"] for r in merged],
    [r["plot_index"] for r in merged],
    marker="s",
    s=65,
    facecolors="none",
    edgecolors="black",
    linewidths=1.2,
    label="True label",
    zorder=5
)


# 512 predictions
ax.scatter(
    [r["prob_512"] for r in merged],
    [r["plot_index"] for r in merged],
    s=26,
    color="tab:blue",
    marker="o",
    label="512 prediction",
    zorder=3
)


# 128 predictions
ax.scatter(
    [r["prob_128"] for r in merged],
    [r["plot_index"] for r in merged],
    s=40,
    facecolors="none",
    edgecolors="tab:orange",
    linewidths=1.4,
    marker="o",
    label="128 prediction",
    zorder=4
)


# Classification threshold
ax.axvline(
    0.5,
    color="red",
    linestyle="--",
    linewidth=1.2,
    alpha=0.8,
    label="Classification threshold"
)


# Reference lines for actual labels
ax.axvline(
    0,
    color="black",
    linestyle=":",
    alpha=0.4
)

ax.axvline(
    1,
    color="black",
    linestyle=":",
    alpha=0.4
)


# --------------------------------------------------
# 6. Axis formatting
# --------------------------------------------------

ax.set_xlim(-0.035, 1.035)
ax.set_ylim(0.5, n + 0.5)

# Case index 1 at top, 99 at bottom
ax.invert_yaxis()

# Display all 99 sequential indices
# alongside their original case IDs
ax.set_yticks(range(1, n + 1))

ax.set_yticklabels(
    [
        f'{r["plot_index"]} (ID {r["case_id"]})'
        for r in merged
    ],
    fontsize=8
)

ax.set_xticks(np.arange(0, 1.01, 0.1))

ax.set_xlabel(
    "Predicted probability of high-grade",
    fontsize=12
)

ax.set_ylabel(
    "Case index (original case ID)",
    fontsize=12
)

ax.set_title(
    "Case-Level Prediction Confidence: 512 vs. 128\n"
    "99 Cases Sorted by Original Case ID",
    fontsize=15
)


# Horizontal guides for individual cases
ax.grid(
    axis="y",
    alpha=0.12,
    linewidth=0.5
)

ax.grid(
    axis="x",
    alpha=0.2
)


# Benign and high-grade direction labels
ax.text(
    0, 1.005,
    "Benign",
    transform=ax.get_xaxis_transform(),
    ha="left",
    color="darkgreen",
    fontsize=11
)

ax.text(
    1, 1.005,
    "High-grade",
    transform=ax.get_xaxis_transform(),
    ha="right",
    color="darkred",
    fontsize=11
)


# Legend
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.035),
    ncol=2,
    frameon=True
)


# Summary below the graph
summary = (
    f"Both correct: {both_correct} | "
    f"Both wrong: {both_wrong} | "
    f"Only 512 correct: {only_512} | "
    f"Only 128 correct: {only_128}\n"
    f"512 accuracy: {correct_512}/{n} "
    f"({correct_512/n:.2%}) | "
    f"128 accuracy: {correct_128}/{n} "
    f"({correct_128/n:.2%})"
)

fig.text(
    0.5,
    0.01,
    summary,
    ha="center",
    fontsize=10
)

fig.tight_layout(rect=[0, 0.05, 1, 0.98])


# --------------------------------------------------
# 7. Save graph
# --------------------------------------------------

out_png = OUTDIR / "case_confidence_sorted_by_id.png"

fig.savefig(
    out_png,
    dpi=220,
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# 8. Save case-level numerical results
# --------------------------------------------------

out_csv = OUTDIR / "case_confidence_sorted_by_id.csv"

with open(out_csv, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(merged[0].keys())
    )

    writer.writeheader()
    writer.writerows(merged)


# --------------------------------------------------
# 9. Print results
# --------------------------------------------------

print("\n===== CASE-LEVEL COMPARISON =====")
print(f"Total cases: {n}")
print(f"Both correct: {both_correct}")
print(f"Both wrong: {both_wrong}")
print(f"Only 512 correct: {only_512}")
print(f"Only 128 correct: {only_128}")

print(
    f"\n512 accuracy: {correct_512}/{n} "
    f"({correct_512/n:.2%})"
)

print(
    f"128 accuracy: {correct_128}/{n} "
    f"({correct_128/n:.2%})"
)

print(f"\nPlot saved to: {out_png}")
print(f"CSV saved to: {out_csv}")