
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "loss_analysis"
OUTPUT.mkdir(exist_ok=True)

DIMS = [512, 128]
FOLDS = ["A", "B", "C", "D", "E"]

COLORS = {
    512: "tab:blue",
    128: "tab:orange"
}


# --------------------------------------------------
# 1. Identify the selected trial for each outer fold
# --------------------------------------------------

def find_selected_trial(outer_dir):

    with open(outer_dir / "best_params.json") as f:
        info = json.load(f)

    target = info["hparams"]
    matches = []

    for study_name in ["study", "study_widened"]:

        study_dir = outer_dir / study_name
        trials_file = study_dir / "trials.csv"

        if not trials_file.exists():
            continue

        with open(trials_file) as f:
            trials = list(csv.DictReader(f))

        for trial in trials:

            if trial["state"] != "COMPLETE":
                continue

            params = {
                "learning_rate":
                    float(trial["params_learning_rate"]),

                "classifier_dropout":
                    float(trial["params_classifier_dropout"]),

                "projector_dropout":
                    float(trial["params_projector_dropout"]),

                "weight_decay":
                    0.0 if int(float(
                        trial["params_weight_decay_is_zero"]
                    )) else float(trial["params_weight_decay"]),

                "entropy_lambda":
                    0.0 if int(float(
                        trial["params_entropy_lambda_is_zero"]
                    )) else float(trial["params_entropy_lambda"])
            }

            same_params = all(
                np.isclose(
                    params[k], target[k],
                    rtol=1e-9, atol=1e-12
                )
                for k in target
            )

            same_epochs = (
                int(float(trial["user_attrs_selected_epochs"]))
                == info["selected_epochs"]
            )

            same_loss = np.isclose(
                float(trial["user_attrs_mean_val_at_selected"]),
                info["mean_val_at_selected"],
                rtol=1e-7, atol=1e-9
            )

            if same_params and same_epochs and same_loss:

                number = int(trial["number"])

                matches.append(
                    study_dir / "curves"
                    / f"trial_{number:04d}.npz"
                )

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one selected trial in {outer_dir}, "
            f"found {len(matches)}: {matches}"
        )

    return matches[0], info["selected_epochs"]


# --------------------------------------------------
# 2. Load all four inner-fold curves without truncation
# --------------------------------------------------

def load_outer_curves(dim, fold):

    outer_dir = ROOT / f"nested_cv_runs_{dim}" / f"outer_{fold}"

    curve_file, selected_epoch = find_selected_trial(outer_dir)

    train_curves = []
    val_curves = []

    with np.load(curve_file) as data:

        for inner_fold in FOLDS:

            if inner_fold == fold:
                continue

            train = data[f"train_epochs_{inner_fold}"]
            val = data[f"val_epochs_{inner_fold}"]

            train_curves.append(train)
            val_curves.append(val)

            print(
                f"{dim} | Outer {fold} | Inner {inner_fold} | "
                f"Train epochs: {len(train)} | "
                f"Val epochs: {len(val)}"
            )

    print(
        f"Selected trial: "
        f"{curve_file.parent.parent.name}/{curve_file.name} | "
        f"Selected epoch: {selected_epoch}\n"
    )

    return {
        "train": train_curves,
        "val": val_curves,
        "selected_epoch": selected_epoch
    }


# --------------------------------------------------
# 3. Load all twenty curves for each dimension
# --------------------------------------------------

results = {}
all_curves = {}

for dim in DIMS:

    results[dim] = {}

    all_curves[dim] = {
        "train": [],
        "val": []
    }

    for fold in FOLDS:

        results[dim][fold] = load_outer_curves(dim, fold)

        all_curves[dim]["train"].extend(
            results[dim][fold]["train"]
        )

        all_curves[dim]["val"].extend(
            results[dim][fold]["val"]
        )

    assert len(all_curves[dim]["train"]) == 20
    assert len(all_curves[dim]["val"]) == 20


# --------------------------------------------------
# 4. Average all available curves at each epoch
# --------------------------------------------------

def aggregate_all_epochs(curves):

    max_epochs = max(len(c) for c in curves)

    mean_loss = []
    curve_count = []

    for epoch_index in range(max_epochs):

        available = [
            c[epoch_index]
            for c in curves
            if epoch_index < len(c)
            and np.isfinite(c[epoch_index])
        ]

        if available:
            mean_loss.append(np.mean(available))
        else:
            mean_loss.append(np.nan)

        curve_count.append(len(available))

    return {
        "epochs": np.arange(1, max_epochs + 1),
        "mean": np.array(mean_loss),
        "count": np.array(curve_count)
    }


aggregated = {}

for dim in DIMS:

    aggregated[dim] = {}

    for kind in ["train", "val"]:

        aggregated[dim][kind] = aggregate_all_epochs(
            all_curves[dim][kind]
        )


# --------------------------------------------------
# 5. Print epoch ranges
# --------------------------------------------------

common_epochs = min(
    len(curve)
    for dim in DIMS
    for kind in ["train", "val"]
    for curve in all_curves[dim][kind]
)

max_epochs = max(
    len(curve)
    for dim in DIMS
    for kind in ["train", "val"]
    for curve in all_curves[dim][kind]
)

print(f"Common epoch range: 1-{common_epochs}")
print(f"Full epoch range: 1-{max_epochs}")

for dim in DIMS:

    for kind in ["train", "val"]:

        data = aggregated[dim][kind]

        print(
            f"{dim} {kind}: "
            f"{len(data['epochs'])} epochs, "
            f"{data['count'][-1]} curves at final epoch"
        )


# --------------------------------------------------
# 6. Plot each dimension separately
# --------------------------------------------------

for dim in DIMS:

    fig, ax = plt.subplots(figsize=(8, 5))

    for kind, color, label in [
        ("train", "tab:blue", "Mean training loss"),
        ("val", "tab:orange", "Mean validation loss")
    ]:

        data = aggregated[dim][kind]

        ax.plot(
            data["epochs"],
            data["mean"],
            color=color,
            linewidth=2,
            label=label
        )

    ax.axvline(
        common_epochs,
        color="gray",
        linestyle=":",
        label=f"Common epoch limit ({common_epochs})"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(
        f"Aggregated Loss Curves: {dim} Dimensions"
    )
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"aggregated_loss_{dim}_all_epochs.png",
        dpi=200
    )

    plt.close(fig)


# --------------------------------------------------
# 7. Combined comparison using all available epochs
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 6))

for dim in DIMS:

    for kind, linestyle in [
        ("train", "-"),
        ("val", "--")
    ]:

        data = aggregated[dim][kind]

        ax.plot(
            data["epochs"],
            data["mean"],
            color=COLORS[dim],
            linestyle=linestyle,
            linewidth=2,
            label=f"{dim} {kind}"
        )

ax.axvline(
    common_epochs,
    color="gray",
    linestyle=":",
    label=f"Common epoch limit ({common_epochs})"
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_title(
    "Aggregated Loss Curves: 512 vs. 128 (All Epochs)"
)
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "aggregated_loss_comparison_all_epochs.png",
    dpi=200
)

plt.close(fig)


# --------------------------------------------------
# 8. Common-epoch comparison
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 6))

for dim in DIMS:

    for kind, linestyle in [
        ("train", "-"),
        ("val", "--")
    ]:

        data = aggregated[dim][kind]

        ax.plot(
            data["epochs"][:common_epochs],
            data["mean"][:common_epochs],
            color=COLORS[dim],
            linestyle=linestyle,
            linewidth=2,
            label=f"{dim} {kind}"
        )

ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_title(
    "Aggregated Loss Curves: Common Epoch Range"
)
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "aggregated_loss_comparison_common_epochs.png",
    dpi=200
)

plt.close(fig)


# --------------------------------------------------
# 9. Plot number of contributing curves by epoch
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

for dim in DIMS:

    for kind, linestyle in [
        ("train", "-"),
        ("val", "--")
    ]:

        data = aggregated[dim][kind]

        ax.step(
            data["epochs"],
            data["count"],
            where="post",
            color=COLORS[dim],
            linestyle=linestyle,
            linewidth=2,
            label=f"{dim} {kind}"
        )

ax.set_xlabel("Epoch")
ax.set_ylabel("Number of contributing curves")
ax.set_title("Available Inner-Fold Curves by Epoch")
ax.set_ylim(0, 21)
ax.set_yticks([0, 4, 8, 12, 16, 20])
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "contributing_curves_per_epoch.png",
    dpi=200
)

plt.close(fig)


# --------------------------------------------------
# 10. Save numerical results and curve counts
# --------------------------------------------------

def get_epoch_value(data, key, index):

    if index >= len(data[key]):
        return 0 if key == "count" else ""

    return data[key][index]


with open(
    OUTPUT / "aggregated_loss_all_epochs.csv", "w"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "epoch",
        "train_512",
        "val_512",
        "train_128",
        "val_128",
        "n_train_512",
        "n_val_512",
        "n_train_128",
        "n_val_128"
    ])

    for i in range(max_epochs):

        writer.writerow([
            i + 1,

            get_epoch_value(
                aggregated[512]["train"], "mean", i
            ),
            get_epoch_value(
                aggregated[512]["val"], "mean", i
            ),
            get_epoch_value(
                aggregated[128]["train"], "mean", i
            ),
            get_epoch_value(
                aggregated[128]["val"], "mean", i
            ),

            get_epoch_value(
                aggregated[512]["train"], "count", i
            ),
            get_epoch_value(
                aggregated[512]["val"], "count", i
            ),
            get_epoch_value(
                aggregated[128]["train"], "count", i
            ),
            get_epoch_value(
                aggregated[128]["val"], "count", i
            )
        ])

print(f"\nResults saved to: {OUTPUT}")
