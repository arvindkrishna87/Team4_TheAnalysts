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

# Options
SORT_MODE = "difference"   # "difference" or "confidence"
LABEL_EVERY_CASE = False   # set True if you want every case_id on y-axis
FIG_WIDTH = 11
FIG_HEIGHT_PER_CASE = 0.18
MIN_FIG_HEIGHT = 10


def load_predictions(base_dir, dim_label):
    rows = []
    for csv_path in sorted(base_dir.glob("outer_*/predictions.csv")):
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append({
                    "case_id": int(row["case_id"]),
                    "true_label": int(row["true_label"]),
                    f"pred_{dim_label}": int(row["predicted_label"]),
                    f"prob_hg_{dim_label}": float(row["prob_high_grade"]),
                    f"prob_benign_{dim_label}": float(row["prob_benign"]),
                    f"correct_{dim_label}": row["correct"].strip().lower() == "true",
                    "outer_fold": csv_path.parent.name,
                })
    return rows


# Load both sets
rows_512 = load_predictions(PATH_512, "512")
rows_128 = load_predictions(PATH_128, "128")

# Index by case_id
d512 = {r["case_id"]: r for r in rows_512}
d128 = {r["case_id"]: r for r in rows_128}

case_ids_512 = set(d512)
case_ids_128 = set(d128)

if case_ids_512 != case_ids_128:
    missing_512 = sorted(case_ids_128 - case_ids_512)
    missing_128 = sorted(case_ids_512 - case_ids_128)
    raise RuntimeError(
        f"Case mismatch.\nMissing in 512: {missing_512}\nMissing in 128: {missing_128}"
    )

# Merge
merged = []
for case_id in sorted(case_ids_512):
    a = d512[case_id]
    b = d128[case_id]

    if a["true_label"] != b["true_label"]:
        raise RuntimeError(f"True label mismatch for case {case_id}")

    entry = {
        "case_id": case_id,
        "true_label": a["true_label"],   # 0 benign, 1 high-grade
        "truth_x": float(a["true_label"]),
        "prob_hg_512": a["prob_hg_512"],
        "prob_hg_128": b["prob_hg_128"],
        "pred_512": a["pred_512"],
        "pred_128": b["pred_128"],
        "correct_512": a["correct_512"],
        "correct_128": b["correct_128"],
    }

    entry["abs_diff"] = abs(entry["prob_hg_512"] - entry["prob_hg_128"])
    entry["avg_prob"] = 0.5 * (entry["prob_hg_512"] + entry["prob_hg_128"])
    entry["flip_512"] = (entry["pred_512"] != entry["true_label"])
    entry["flip_128"] = (entry["pred_128"] != entry["true_label"])

    # helpful summary category
    if entry["correct_512"] and entry["correct_128"]:
        entry["comparison"] = "both_correct"
    elif (not entry["correct_512"]) and (not entry["correct_128"]):
        entry["comparison"] = "both_wrong"
    elif entry["correct_512"] and (not entry["correct_128"]):
        entry["comparison"] = "only_512_correct"
    else:
        entry["comparison"] = "only_128_correct"

    merged.append(entry)

# Split by true class
benign = [r for r in merged if r["true_label"] == 0]
high_grade = [r for r in merged if r["true_label"] == 1]

# Sort within class
if SORT_MODE == "difference":
    benign.sort(key=lambda r: (-r["abs_diff"], r["avg_prob"], r["case_id"]))
    high_grade.sort(key=lambda r: (-r["abs_diff"], -r["avg_prob"], r["case_id"]))
elif SORT_MODE == "confidence":
    benign.sort(key=lambda r: (r["avg_prob"], r["case_id"]))
    high_grade.sort(key=lambda r: (-r["avg_prob"], r["case_id"]))
else:
    raise ValueError("SORT_MODE must be 'difference' or 'confidence'")

ordered = benign + high_grade

# Assign y positions
n = len(ordered)
for i, row in enumerate(ordered):
    row["y"] = i + 1

# Save merged table for reference
merged_csv = OUTDIR / "case_confidence_merged.csv"
with open(merged_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "case_id", "true_label", "prob_hg_512", "prob_hg_128",
        "pred_512", "pred_128", "correct_512", "correct_128",
        "abs_diff", "avg_prob", "comparison"
    ])
    for r in ordered:
        writer.writerow([
            r["case_id"], r["true_label"], r["prob_hg_512"], r["prob_hg_128"],
            r["pred_512"], r["pred_128"], r["correct_512"], r["correct_128"],
            r["abs_diff"], r["avg_prob"], r["comparison"]
        ])

# Summary counts
summary_counts = {
    "both_correct": sum(r["comparison"] == "both_correct" for r in ordered),
    "both_wrong": sum(r["comparison"] == "both_wrong" for r in ordered),
    "only_512_correct": sum(r["comparison"] == "only_512_correct" for r in ordered),
    "only_128_correct": sum(r["comparison"] == "only_128_correct" for r in ordered),
}

# Plot
fig_height = max(MIN_FIG_HEIGHT, FIG_HEIGHT_PER_CASE * n)
fig, ax = plt.subplots(figsize=(FIG_WIDTH, fig_height))

# connecting lines
for r in ordered:
    ax.plot(
        [r["prob_hg_512"], r["prob_hg_128"]],
        [r["y"], r["y"]],
        linewidth=1.0,
        alpha=0.55,
        color="gray",
        zorder=1
    )

# truth markers
ax.scatter(
    [r["truth_x"] for r in ordered],
    [r["y"] for r in ordered],
    s=28,
    marker="s",
    color="black",
    alpha=0.7,
    label="True label (0=benign, 1=high-grade)",
    zorder=2
)

# 512 dots
ax.scatter(
    [r["prob_hg_512"] for r in ordered],
    [r["y"] for r in ordered],
    s=36,
    color="tab:blue",
    label="512 prediction",
    zorder=3
)

# 128 dots
ax.scatter(
    [r["prob_hg_128"] for r in ordered],
    [r["y"] for r in ordered],
    s=36,
    color="tab:orange",
    label="128 prediction",
    zorder=4
)

# threshold and guide lines
ax.axvline(0.5, linestyle="--", linewidth=1.2, color="red", alpha=0.8, label="0.5 threshold")
ax.axvline(0.0, linestyle=":", linewidth=1.0, color="black", alpha=0.4)
ax.axvline(1.0, linestyle=":", linewidth=1.0, color="black", alpha=0.4)

# class divider
n_benign = len(benign)
if 0 < n_benign < n:
    ax.axhline(n_benign + 0.5, linewidth=1.2, color="black", alpha=0.8)

# labels for class blocks
if len(benign) > 0:
    ax.text(
        0.02, (1 + n_benign) / 2,
        "True benign",
        va="center", ha="left",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.8)
    )

if len(high_grade) > 0:
    ax.text(
        0.02, (n_benign + 1 + n) / 2,
        "True high-grade",
        va="center", ha="left",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.8)
    )

ax.set_xlim(-0.03, 1.03)
ax.set_ylim(0, n + 1)
ax.invert_yaxis()  # benign block on top

ax.set_xlabel("Predicted probability of high-grade")
ax.set_ylabel("Cases")

title = (
    "Case-level prediction confidence: 512 vs 128\n"
    f"Sorted by true class and {SORT_MODE}"
)
ax.set_title(title)

# y tick labels
if LABEL_EVERY_CASE:
    ax.set_yticks([r["y"] for r in ordered])
    ax.set_yticklabels([str(r["case_id"]) for r in ordered], fontsize=6)
else:
    # show fewer ticks to keep readable
    tick_rows = [r["y"] for i, r in enumerate(ordered) if i % 5 == 0]
    tick_labels = [str(r["case_id"]) for i, r in enumerate(ordered) if i % 5 == 0]
    ax.set_yticks(tick_rows)
    ax.set_yticklabels(tick_labels, fontsize=7)

ax.grid(axis="x", alpha=0.25)

legend = ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=True)

# Footer text
summary_text = (
    f"Both correct: {summary_counts['both_correct']} | "
    f"Both wrong: {summary_counts['both_wrong']} | "
    f"Only 512 correct: {summary_counts['only_512_correct']} | "
    f"Only 128 correct: {summary_counts['only_128_correct']}"
)

fig.text(0.5, 0.01, summary_text, ha="center", fontsize=9)

fig.tight_layout(rect=[0, 0.03, 1, 1])

out_png = OUTDIR / "case_confidence_dumbbell_plot.png"
fig.savefig(out_png, dpi=220, bbox_inches="tight")
plt.close(fig)

print(f"Saved plot to: {out_png}")
print(f"Saved merged case table to: {merged_csv}")
print("Summary counts:")
for k, v in summary_counts.items():
    print(f"  {k}: {v}")