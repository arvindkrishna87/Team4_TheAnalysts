from pathlib import Path
import csv
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parent

OUTDIR = ROOT / "ce_loss_analysis"
OUTDIR.mkdir(exist_ok=True)

DIMS = [512, 128]
FOLDS = ["A", "B", "C", "D", "E"]

COLORS = {
    512: "tab:blue",
    128: "tab:orange"
}

fold_results = {}
overall_results = {}
summary_rows = []

all_curves = {
    dim: {
        "train": [],
        "val": []
    }
    for dim in DIMS
}


# --------------------------------------------------
# 1. Average all available epochs
# --------------------------------------------------

def average_curves(curves):

    max_length = max(len(c) for c in curves)

    padded = np.full(
        (len(curves), max_length),
        np.nan
    )

    for i, curve in enumerate(curves):
        padded[i, :len(curve)] = curve

    mean = np.nanmean(padded, axis=0)

    count = np.sum(
        np.isfinite(padded),
        axis=0
    )

    return mean, count


def epochs(curve):
    return np.arange(1, len(curve) + 1)


# --------------------------------------------------
# 2. Load reproduced CE loss curves
# --------------------------------------------------

for dim in DIMS:

    fold_results[dim] = {}

    for outer in FOLDS:

        fold_dir = (
            ROOT
            / f"ce_replay_runs_{dim}"
            / f"outer_{outer}"
        )

        npz_path = fold_dir / "selected_ce_curves.npz"

        check_path = fold_dir / "reproduction_check.json"

        if not npz_path.exists():
            raise FileNotFoundError(npz_path)

        if check_path.exists():

            with open(check_path) as f:
                check = json.load(f)

            match = check.get(
                "histories_match", "Unknown"
            )

            print(
                f"{dim} | Outer {outer} | "
                f"Histories match: {match}"
            )

            if match is not True:
                print(
                    "WARNING: Exact reproduction "
                    "has not been confirmed."
                )

        else:
            print(
                f"WARNING: Missing reproduction check "
                f"for {dim}, outer {outer}"
            )

        train_curves = []
        val_curves = []

        with np.load(npz_path) as data:

            train_keys = sorted(
                k for k in data.files
                if k.startswith("train_ce_epochs_")
            )

            if len(train_keys) != 4:
                raise RuntimeError(
                    f"Expected 4 inner models: {npz_path}"
                )

            for train_key in train_keys:

                inner_name = train_key.replace(
                    "train_ce_epochs_", "", 1
                )

                val_key = f"val_epochs_{inner_name}"

                if val_key not in data.files:
                    raise RuntimeError(
                        f"Missing curve: {val_key}"
                    )

                train = np.asarray(
                    data[train_key],
                    dtype=float
                ).reshape(-1)

                val = np.asarray(
                    data[val_key],
                    dtype=float
                ).reshape(-1)

                if len(train) == 0 or len(val) == 0:
                    raise RuntimeError("Empty CE curve")

                if len(train) != len(val):
                    raise RuntimeError(
                        "Train and validation lengths differ"
                    )

                if not np.all(np.isfinite(train)):
                    raise RuntimeError(
                        "Non-finite training CE"
                    )

                if not np.all(np.isfinite(val)):
                    raise RuntimeError(
                        "Non-finite validation CE"
                    )

                if np.any(train < -1e-8):
                    raise RuntimeError(
                        "Negative training CE"
                    )

                if np.any(val < -1e-8):
                    raise RuntimeError(
                        "Negative validation CE"
                    )

                train_curves.append(train)
                val_curves.append(val)

                all_curves[dim]["train"].append(train)
                all_curves[dim]["val"].append(val)

                print(
                    f"  Inner {inner_name}: "
                    f"{len(train)} epochs"
                )

        # The four inner models should have
        # identical training lengths within a fold.

        lengths = {
            len(c)
            for c in train_curves + val_curves
        }

        if len(lengths) != 1:
            raise RuntimeError(
                f"Inner curve lengths differ: "
                f"{dim}, outer {outer}"
            )

        mean_train, train_count = average_curves(
            train_curves
        )

        mean_val, val_count = average_curves(
            val_curves
        )

        fold_results[dim][outer] = {
            "train": mean_train,
            "val": mean_val,
            "train_count": train_count,
            "val_count": val_count
        }


# --------------------------------------------------
# 3. Overall averages across 20 inner models
# --------------------------------------------------

for dim in DIMS:

    train_curves = all_curves[dim]["train"]
    val_curves = all_curves[dim]["val"]

    if len(train_curves) != 20:
        raise RuntimeError(
            f"{dim}: Expected 20 training curves"
        )

    if len(val_curves) != 20:
        raise RuntimeError(
            f"{dim}: Expected 20 validation curves"
        )

    mean_train, train_count = average_curves(
        train_curves
    )

    mean_val, val_count = average_curves(
        val_curves
    )

    overall_results[dim] = {
        "train": mean_train,
        "val": mean_val,
        "train_count": train_count,
        "val_count": val_count
    }


# --------------------------------------------------
# 4. Common axis limits across all six graphs
# --------------------------------------------------

max_epoch = 0
max_loss = 0.0

for dim in DIMS:

    for outer in FOLDS:

        result = fold_results[dim][outer]

        for kind in ["train", "val"]:

            curve = result[kind]

            max_epoch = max(
                max_epoch,
                len(curve)
            )

            max_loss = max(
                max_loss,
                float(np.max(curve))
            )

    for kind in ["train", "val"]:

        curve = overall_results[dim][kind]

        max_epoch = max(
            max_epoch,
            len(curve)
        )

        max_loss = max(
            max_loss,
            float(np.max(curve))
        )


y_max = max(
    0.1,
    np.ceil(max_loss * 1.05 * 10) / 10
)

print(f"\nMaximum epoch: {max_epoch}")
print(f"Common y-axis maximum: {y_max:.2f}")


# --------------------------------------------------
# 5. Standardized plotting function
# --------------------------------------------------

def plot_comparison(results, title, filename):

    fig, ax = plt.subplots(figsize=(10, 6))

    for dim in DIMS:

        train = results[dim]["train"]
        val = results[dim]["val"]

        # Training CE: solid line

        ax.plot(
            epochs(train),
            train,
            color=COLORS[dim],
            linestyle="-",
            linewidth=2.3,
            label=f"{dim}: Mean Training CE"
        )

        # Validation CE: dashed line

        ax.plot(
            epochs(val),
            val,
            color=COLORS[dim],
            linestyle="--",
            linewidth=2.3,
            label=f"{dim}: Mean Validation CE"
        )

    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel(
        "Epoch",
        fontsize=12
    )

    ax.set_ylabel(
        "Cross-Entropy Loss",
        fontsize=12
    )

    # Same axis limits for all six graphs

    ax.set_xlim(1, max_epoch)
    ax.set_ylim(0, y_max)

    ax.xaxis.set_major_locator(
        MaxNLocator(integer=True)
    )

    ax.grid(
        True,
        alpha=0.2,
        linewidth=0.7
    )

    ax.legend(
        loc="upper right",
        fontsize=10,
        frameon=True
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    output_path = OUTDIR / filename

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


# --------------------------------------------------
# 6. Generate five outer-fold comparison graphs
# --------------------------------------------------

for outer in FOLDS:

    results = {
        dim: fold_results[dim][outer]
        for dim in DIMS
    }

    plot_comparison(
        results=results,
        title=(
            f"Outer Fold {outer}: "
            "512 vs. 128 Dimensions"
        ),
        filename=(
            f"ce_loss_comparison_outer_{outer}.png"
        )
    )

    for dim in DIMS:

        result = results[dim]

        for i in range(len(result["train"])):

            summary_rows.append({
                "scope": f"outer_{outer}",
                "embedding_dim": dim,
                "epoch": i + 1,
                "mean_train_ce": result["train"][i],
                "mean_val_ce": result["val"][i],
                "n_train_curves": result["train_count"][i],
                "n_val_curves": result["val_count"][i]
            })


# --------------------------------------------------
# 7. Overall comparison using ALL available epochs
# --------------------------------------------------

plot_comparison(
    results=overall_results,
    title=(
        "Overall Mean CE Loss: "
        "512 vs. 128 Dimensions"
    ),
    filename="ce_loss_comparison_overall.png"
)


# --------------------------------------------------
# 8. Save overall numerical results
# --------------------------------------------------

for dim in DIMS:

    result = overall_results[dim]

    for i in range(len(result["train"])):

        summary_rows.append({
            "scope": "overall",
            "embedding_dim": dim,
            "epoch": i + 1,
            "mean_train_ce": result["train"][i],
            "mean_val_ce": result["val"][i],
            "n_train_curves": result["train_count"][i],
            "n_val_curves": result["val_count"][i]
        })

csv_path = OUTDIR / "ce_loss_summary.csv"

with open(csv_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(summary_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary_rows)


# --------------------------------------------------
# 9. Print final summary
# --------------------------------------------------

print("\n===== CE LOSS ANALYSIS COMPLETE =====")

for outer in FOLDS:

    n512 = len(
        fold_results[512][outer]["train"]
    )

    n128 = len(
        fold_results[128][outer]["train"]
    )

    print(
        f"Outer {outer}: "
        f"512 = {n512} epochs | "
        f"128 = {n128} epochs"
    )


print("\n===== OVERALL EPOCH CONTRIBUTIONS =====")

for dim in DIMS:

    result = overall_results[dim]

    print(f"\n{dim} dimensions:")

    for i, count in enumerate(result["train_count"]):

        print(
            f"Epoch {i + 1:2d}: "
            f"{count:2d}/20 inner models"
        )


print(
    f"\n512 overall curve: "
    f"{len(overall_results[512]['train'])} epochs"
)

print(
    f"128 overall curve: "
    f"{len(overall_results[128]['train'])} epochs"
)

print(f"\nCSV saved to: {csv_path}")
print(f"Output directory: {OUTDIR}")