import argparse
from pathlib import Path

import torch

from nested_cv import (
    load_groups,
    prepare_case_index,
    make_dataset,
    make_loader,
    infer_pooled_dim,
    class_weights_from_labels,
    refit_model,
    evaluate_once,
    classification_metrics,
    seed_all,
)

# --------------------------------------------------
# Paths and settings
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

GROUPS_PATH = BASE_DIR / "nested_groups.npz"
LABELS_CSV = BASE_DIR / "extra_benign_case_grade_match.csv"

EMBEDDINGS_DIR = "/projects/e32998/patch_embeddings"
PATCHES_DIR = "/projects/e32998/patch_images"

OUTPUT_DIR = BASE_DIR / "stain_analysis_runs"

SEED = 42
NUM_WORKERS = 2
PER_SLICE_CAP = 500
MAX_SLICES_PER_STAIN = 5

# --------------------------------------------------
# Team 3's selected hyperparameters
# --------------------------------------------------

FOLD_SETTINGS = {
    "A": {
        "learning_rate": 1.119e-3,
        "weight_decay": 1.080e-4,
        "classifier_dropout": 0.0111,
        "projector_dropout": 0.0317,
        "entropy_lambda": 0.0,
        "epochs": 8,
    },
    "B": {
        "learning_rate": 4.871e-4,
        "weight_decay": 0.0,
        "classifier_dropout": 0.0735,
        "projector_dropout": 0.1951,
        "entropy_lambda": 0.0,
        "epochs": 11,
    },
    "C": {
        "learning_rate": 7.107e-4,
        "weight_decay": 0.2266,
        "classifier_dropout": 0.3481,
        "projector_dropout": 0.1780,
        "entropy_lambda": 0.0423,
        "epochs": 12,
    },
    "D": {
        "learning_rate": 4.871e-4,
        "weight_decay": 0.0,
        "classifier_dropout": 0.0735,
        "projector_dropout": 0.1951,
        "entropy_lambda": 0.0,
        "epochs": 5,
    },
    "E": {
        "learning_rate": 1.303e-3,
        "weight_decay": 7.089e-3,
        "classifier_dropout": 0.4524,
        "projector_dropout": 0.1215,
        "entropy_lambda": 0.0436,
        "epochs": 8,
    },
}


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--outer_fold",
        required=True,
        choices=["A", "B", "C", "D", "E"],
    )
    args = parser.parse_args()

    outer = args.outer_fold
    outer_index = ["A", "B", "C", "D", "E"].index(outer)
    fold_seed = SEED + outer_index

    seed_all(fold_seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Outer fold: {outer}")
    print(f"Device: {device}")

    fold_dir = OUTPUT_DIR / f"outer_{outer}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # Load fixed hyperparameters
    # --------------------------------------------------

    hparams = FOLD_SETTINGS[outer].copy()
    epochs = hparams.pop("epochs")

    # Constant learning rate because the original
    # per-epoch learning rate schedules are unavailable.
    lr_schedule = [hparams["learning_rate"]] * epochs

    print(f"Hyperparameters: {hparams}")
    print(f"Training epochs: {epochs}")

    # --------------------------------------------------
    # Load cross-validation groups
    # --------------------------------------------------

    groups = load_groups(str(GROUPS_PATH))

    test_cases = sorted(groups[outer])

    train_cases = sorted(
        case
        for group, cases in groups.items()
        if group != outer
        for case in cases
    )

    # Check for data leakage
    assert not set(train_cases).intersection(test_cases)

    print(f"Training cases: {len(train_cases)}")
    print(f"Testing cases: {len(test_cases)}")

    # --------------------------------------------------
    # Prepare data
    # --------------------------------------------------

    patches, slice_to_class = prepare_case_index(
        str(LABELS_CSV),
        PATCHES_DIR,
    )

    pooled_dim = infer_pooled_dim(EMBEDDINGS_DIR)

    print(f"UNI2 feature dimension: {pooled_dim}")

    train_dataset, train_labels = make_dataset(
        train_cases,
        patches,
        slice_to_class,
        EMBEDDINGS_DIR,
        PER_SLICE_CAP,
        MAX_SLICES_PER_STAIN,
        shuffle_patches=True,
    )

    train_loader = make_loader(
        train_dataset,
        True,
        fold_seed,
        NUM_WORKERS,
        device.type == "cuda",
    )

    class_weights = class_weights_from_labels(
        train_labels.values()
    )

    print(f"Class weights: {class_weights}")

    # --------------------------------------------------
    # Train model using fixed hyperparameters
    # --------------------------------------------------

    model, train_updates, train_losses, refit_lrs, snapshots = (
        refit_model(
            hparams,
            epochs,
            lr_schedule,
            train_loader,
            class_weights,
            device,
            pooled_dim,
            seed=fold_seed,
        )
    )

    del snapshots

    # --------------------------------------------------
    # Save trained model
    # --------------------------------------------------

    checkpoint_path = fold_dir / "refit.pth"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "hparams": hparams,
            "selected_epochs": epochs,
            "pooled_dim": pooled_dim,
            "refit_train_loss_per_epoch": train_losses,
            "refit_lr_schedule": refit_lrs,
            "outer_fold": outer,
            "train_cases": train_cases,
            "test_cases": test_cases,
            "per_slice_cap": PER_SLICE_CAP,
            "max_slices_per_stain": MAX_SLICES_PER_STAIN,
            "seed": fold_seed,
        },
        checkpoint_path,
    )

    print(f"Saved model: {checkpoint_path}")

    # --------------------------------------------------
    # Evaluate held-out cases
    # --------------------------------------------------

    test_dataset, test_labels = make_dataset(
        test_cases,
        patches,
        slice_to_class,
        EMBEDDINGS_DIR,
        PER_SLICE_CAP,
        MAX_SLICES_PER_STAIN,
        shuffle_patches=False,
    )

    test_loader = make_loader(
        test_dataset,
        False,
        SEED,
        NUM_WORKERS,
        device.type == "cuda",
    )

    predictions = evaluate_once(
        model,
        test_loader,
        device,
    )

    predictions["outer_fold"] = outer

    predictions.to_csv(
        fold_dir / "predictions.csv",
        index=False,
    )

    metrics = classification_metrics(
        predictions["true_label"],
        predictions["predicted_label"],
    )

    print(f"Fold {outer} metrics: {metrics}")
    print(predictions.to_string(index=False))
    print(f"Completed fold {outer}")


if __name__ == "__main__":
    main()