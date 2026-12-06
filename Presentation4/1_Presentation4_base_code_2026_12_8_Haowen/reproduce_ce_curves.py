
import csv
import json
import inspect
from pathlib import Path

import numpy as np
import torch
import optuna

import nested_cv as cv


ROOT = Path(__file__).resolve().parent
FOLDS = ["A", "B", "C", "D", "E"]


# ==================================================
# 1. Locate the originally selected Optuna trial
# ==================================================

def find_selected_trial(dim, outer):

    outer_dir = (
        ROOT / f"nested_cv_runs_{dim}" / f"outer_{outer}"
    )

    with open(outer_dir / "best_params.json") as f:
        info = json.load(f)

    matches = []

    for study_name in ["study", "study_widened"]:

        study_dir = outer_dir / study_name
        trials_file = study_dir / "trials.csv"

        if not trials_file.exists():
            continue

        with open(trials_file) as f:

            for row in csv.DictReader(f):

                if row["state"] != "COMPLETE":
                    continue

                raw_params = {
                    key[7:]: float(value)
                    for key, value in row.items()
                    if key.startswith("params_") and value
                }

                params = cv.decode_hparams(raw_params)

                same_params = all(
                    np.isclose(
                        params[k],
                        info["hparams"][k],
                        rtol=1e-9,
                        atol=1e-12
                    )
                    for k in info["hparams"]
                )

                same_epochs = (
                    int(float(row["user_attrs_selected_epochs"]))
                    == info["selected_epochs"]
                )

                same_loss = np.isclose(
                    float(row["user_attrs_mean_val_at_selected"]),
                    info["mean_val_at_selected"],
                    rtol=1e-7,
                    atol=1e-9
                )

                if same_params and same_epochs and same_loss:

                    number = int(row["number"])

                    matches.append({
                        "study": study_name,
                        "number": number,
                        "raw_params": raw_params,
                        "hparams": info["hparams"],
                        "original_curve": (
                            study_dir / "curves"
                            / f"trial_{number:04d}.npz"
                        )
                    })

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one selected trial, found {len(matches)}"
        )

    return matches[0]


# ==================================================
# 2. Extend the original trainer to record CE loss
# ==================================================

class CERecordingTrainer(cv.LockstepTrainer):

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.train_ce_updates = []
        self.train_ce_epochs = []

    def train_epoch(self, loader):

        self.lr_epochs.append(
            float(self.optimizer.param_groups[0]["lr"])
        )

        self.model.train()

        losses = []
        ce_losses = []

        for batch in loader:

            if not batch:
                continue

            need_entropy = self.entropy_lambda > 0.0

            logits, label, attention = cv._forward_case(
                self.model,
                batch[0],
                self.device,
                need_entropy
            )

            ce_loss = self.criterion(logits, label)

            if need_entropy:

                entropy = cv.patch_attention_entropy(
                    attention, self.device
                )

                loss = (
                    ce_loss
                    - self.entropy_lambda * entropy
                )

            else:

                loss = ce_loss

            # NEW: Record CE separately.
            ce_value = float(ce_loss.detach().item())

            ce_losses.append(ce_value)
            self.train_ce_updates.append(ce_value)

            # Original optimization procedure.
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

            value = float(loss.detach().item())

            losses.append(value)
            self.train_updates.append(value)

        if not losses:
            raise RuntimeError("Training loader produced no cases.")

        mean_loss = float(np.mean(losses))

        self.train_epochs.append(mean_loss)

        # NEW: Record mean CE for this epoch.
        self.train_ce_epochs.append(
            float(np.mean(ce_losses))
        )

        return mean_loss


# ==================================================
# 3. Extend the original curve-saving function
# ==================================================

original_save_curves = cv._save_trial_curves


def save_ce_curves(path, trainers, folds, result):

    original_save_curves(path, trainers, folds, result)

    with np.load(path) as stored:

        payload = {
            key: stored[key]
            for key in stored.files
        }

    for trainer, fold in zip(trainers, folds):

        name = fold["val_group"]

        payload[f"train_ce_epochs_{name}"] = np.asarray(
            trainer.train_ce_epochs,
            dtype=np.float32
        )

        payload[f"train_ce_updates_{name}"] = np.asarray(
            trainer.train_ce_updates,
            dtype=np.float32
        )

    np.savez_compressed(path, **payload)


# ==================================================
# 4. Verify reproduction against original histories
# ==================================================

def verify_reproduction(original_path, reproduced_path):

    print("\n===== REPRODUCTION CHECK =====")

    all_match = True

    with np.load(original_path) as original:
        with np.load(reproduced_path) as reproduced:

            for key in original.files:

                if not key.startswith(
                    ("train_epochs_", "val_epochs_", "lr_epochs_")
                ):
                    continue

                a = original[key]
                b = reproduced[key]

                if a.shape != b.shape:

                    print(
                        f"{key}: DIFFERENT LENGTHS "
                        f"{a.shape} vs {b.shape}"
                    )

                    all_match = False
                    continue

                difference = np.max(np.abs(a - b))

                match = np.allclose(
                    a, b,
                    rtol=1e-5,
                    atol=1e-6
                )

                all_match = all_match and match

                print(
                    f"{key}: "
                    f"max difference={difference:.8f} | "
                    f"match={match}"
                )

    print(f"\nAll original histories match: {all_match}")

    return all_match


# ==================================================
# 5. Replace Optuna search with one selected trial
# ==================================================

class ReplayComplete(Exception):
    pass


original_study_signature = inspect.signature(cv.run_study)


def replay_selected_trial(*args, **kwargs):

    bound = original_study_signature.bind(*args, **kwargs)
    bound.apply_defaults()

    settings = bound.arguments

    dim = int(cv.MODEL_CONFIG["embed_dim"])
    outer_index = settings["outer_index"]
    outer = FOLDS[outer_index]

    selected = find_selected_trial(dim, outer)

    base_seed = settings["base_seed"]

    if selected["study"] == "study_widened":
        base_seed += 1000

    output_dir = (
        ROOT / f"ce_replay_runs_{dim}" / f"outer_{outer}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    curve_path = output_dir / "selected_ce_curves.npz"

    print("\n===== REPRODUCING SELECTED TRIAL =====")
    print("Dimension:", dim)
    print("Outer fold:", outer)
    print("Study:", selected["study"])
    print("Trial:", selected["number"])
    print("Base seed:", base_seed)
    print("Hyperparameters:", selected["hparams"])

    # Use the previously selected hyperparameters.
    # No hyperparameter search is performed.
    cv.suggest_hparams = (
        lambda trial, bounds: dict(selected["hparams"])
    )

    trial = optuna.trial.FixedTrial(
        selected["raw_params"],
        number=selected["number"]
    )

    cv.run_one_trial(
        trial=trial,
        folds=settings["folds"],
        bounds=settings["bounds"],
        device=settings["device"],
        pooled_dim=settings["pooled_dim"],
        base_seed=base_seed,
        outer_index=outer_index,
        max_epochs=settings["max_epochs"],
        patience=settings["patience"],
        min_delta=settings["min_delta"],
        min_epochs=settings["min_epochs"],
        curve_path=str(curve_path),
        num_workers=settings["num_workers"]
    )

    matched = verify_reproduction(
        selected["original_curve"],
        curve_path
    )

    with open(output_dir / "reproduction_check.json", "w") as f:

        json.dump({
            "dimension": dim,
            "outer_fold": outer,
            "original_study": selected["study"],
            "original_trial": selected["number"],
            "base_seed": base_seed,
            "histories_match": bool(matched)
        }, f, indent=2)

    print(f"\nCE curves saved to: {curve_path}")

    # Stop here: no additional tuning, refitting, or testing.
    raise ReplayComplete()


# ==================================================
# 6. Reuse the original data preparation pipeline
# ==================================================

if __name__ == "__main__":

    cv.LockstepTrainer = CERecordingTrainer
    cv._save_trial_curves = save_ce_curves
    cv.run_study = replay_selected_trial

    try:

        cv.main()

    except ReplayComplete:

        print("\nSelected trial reproduction completed.")
