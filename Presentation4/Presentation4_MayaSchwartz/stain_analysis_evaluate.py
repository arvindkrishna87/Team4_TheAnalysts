import numpy as np
import pandas as pd
import torch

from pathlib import Path

from nested_cv import (
    build_model,
    prepare_case_index,
    make_dataset,
    make_loader,
)

from stain_analysis_train import (
    BASE_DIR,
    LABELS_CSV,
    PATCHES_DIR,
    EMBEDDINGS_DIR,
    OUTPUT_DIR,
    SEED,
)

ANALYSIS_DIR = BASE_DIR / "stain_analysis_results"

FOLDS = ["A", "B", "C", "D", "E"]
STAINS = ["h&e", "melan", "sox10"]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def analyze_case(model, case, outer):

    case_id = int(case["case_id"])
    true_label = int(case["label"].item())

    stain_slices = case["stain_slices"]
    stain_paths = case["stain_paths"]

    patch_rows = []
    stain_rows = []

    model.eval()

    with torch.inference_mode():

        logits, attention = model(
            stain_slices,
            return_attn_weights=True,
        )

        logits = logits.reshape(-1)
        probabilities = torch.softmax(logits, dim=0)

        predicted_label = int(logits.argmax().item())
        correct = predicted_label == true_label

        # Final linear classifier
        classifier = model.classifier[-1]

        weight_difference = (
            classifier.weight[1] - classifier.weight[0]
        )

        bias_difference = float(
            (classifier.bias[1] - classifier.bias[0]).item()
        )

        # ------------------------------------------
        # Part 1: Stain attention
        # ------------------------------------------

        stain_order = attention["stain_order"]
        case_weights = attention["case_weights"]

        for stain in STAINS:

            present = stain in stain_order

            if present:
                stain_index = stain_order.index(stain)
                stain_weight = float(
                    case_weights[stain_index].item()
                )
            else:
                stain_weight = 0.0

            stain_rows.append({
                "outer_fold": outer,
                "case_id": case_id,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "correct": correct,
                "stain": stain,
                "stain_present": present,
                "stain_attention": stain_weight,
            })

        # ------------------------------------------
        # Part 2: Patch direction and strength
        # ------------------------------------------

        for stain_index, stain in enumerate(stain_order):

            stain_weight = case_weights[stain_index]

            stain_info = attention["stain_weights"][stain]

            slice_weights = stain_info["slice_weights"]
            patch_weights = stain_info["patch_weights"]

            for slice_index, slice_tensor in enumerate(
                stain_slices[stain]
            ):

                paths = stain_paths[stain][slice_index]

                projected = model.patch_projector(
                    slice_tensor.to(DEVICE)
                )

                slice_weight = slice_weights[slice_index]
                local_weights = patch_weights[slice_index]

                effective_weights = (
                    stain_weight
                    * slice_weight
                    * local_weights
                )

                contributions = effective_weights * (
                    projected @ weight_difference
                )

                effective_weights = (
                    effective_weights.cpu().numpy()
                )

                contributions = (
                    contributions.cpu().numpy()
                )

                local_weights = local_weights.cpu().numpy()

                assert len(paths) == len(contributions)

                for patch_index, path in enumerate(paths):

                    contribution = float(
                        contributions[patch_index]
                    )

                    if contribution > 0:
                        direction = "high_grade"
                        correct_direction = true_label == 1

                    elif contribution < 0:
                        direction = "benign"
                        correct_direction = true_label == 0

                    else:
                        direction = "neutral"
                        correct_direction = False

                    patch_rows.append({
                        "outer_fold": outer,
                        "case_id": case_id,
                        "true_label": true_label,
                        "predicted_label": predicted_label,
                        "correct": correct,
                        "stain": stain,
                        "slice_index": slice_index,
                        "patch_index": patch_index,
                        "patch_file": Path(path).name,
                        "patch_path": str(path),
                        "stain_attention": float(
                            stain_weight.item()
                        ),
                        "slice_attention": float(
                            slice_weight.item()
                        ),
                        "patch_attention": float(
                            local_weights[patch_index]
                        ),
                        "effective_attention": float(
                            effective_weights[patch_index]
                        ),
                        "contribution": contribution,
                        "absolute_contribution": abs(
                            contribution
                        ),
                        "direction": direction,
                        "correct_direction": correct_direction,
                    })

        # ------------------------------------------
        # Part 3: Patch attention rankings
        # ------------------------------------------

        patch_df = pd.DataFrame(patch_rows)

        patch_df["attention_rank"] = (
            patch_df["effective_attention"]
            .rank(method="average", ascending=False)
        )

        n_patches = len(patch_df)

        # 0 = highest attention, 1 = lowest attention
        patch_df["normalized_rank"] = (
            (patch_df["attention_rank"] - 1)
            / max(n_patches - 1, 1)
        )

        # ------------------------------------------
        # Validate mathematical calculations
        # ------------------------------------------

        stain_sum = sum(
            row["stain_attention"] for row in stain_rows
        )

        patch_sum = patch_df["effective_attention"].sum()

        actual_logit_difference = float(
            (logits[1] - logits[0]).item()
        )

        reconstructed_difference = (
            patch_df["contribution"].sum()
            + bias_difference
        )

        stain_check = np.isclose(
            stain_sum, 1.0, atol=1e-5
        )

        patch_check = np.isclose(
            patch_sum, 1.0, atol=1e-5
        )

        contribution_check = np.isclose(
            actual_logit_difference,
            reconstructed_difference,
            atol=1e-4,
            rtol=1e-4,
        )

        if not all([
            stain_check,
            patch_check,
            contribution_check,
        ]):
            raise RuntimeError(
                f"Mathematical validation failed "
                f"for case {case_id}"
            )

        validation_row = {
            "outer_fold": outer,
            "case_id": case_id,
            "stain_attention_sum": stain_sum,
            "effective_attention_sum": patch_sum,
            "actual_logit_difference": actual_logit_difference,
            "reconstructed_logit_difference": (
                reconstructed_difference
            ),
            "reconstruction_error": abs(
                actual_logit_difference
                - reconstructed_difference
            ),
            "stain_check_passed": stain_check,
            "patch_check_passed": patch_check,
            "contribution_check_passed": contribution_check,
        }

        prediction_row = {
            "outer_fold": outer,
            "case_id": case_id,
            "true_label": true_label,
            "predicted_label": predicted_label,
            "prob_benign": float(probabilities[0].item()),
            "prob_high_grade": float(probabilities[1].item()),
            "correct": correct,
            "n_patches": n_patches,
        }

    return (
        prediction_row,
        stain_rows,
        patch_df,
        validation_row,
    )


def summarize_contributions(patches):

    rows = []

    for (fold, case_id, stain), group in patches.groupby(
        ["outer_fold", "case_id", "stain"]
    ):

        correct = group[group["correct_direction"]]

        incorrect = group[
            (~group["correct_direction"])
            & (group["direction"] != "neutral")
        ]

        neutral = group[group["direction"] == "neutral"]

        n = len(group)

        correct_strength = (
            correct["absolute_contribution"].sum()
        )

        incorrect_strength = (
            incorrect["absolute_contribution"].sum()
        )

        rows.append({
            "outer_fold": fold,
            "case_id": case_id,
            "stain": stain,
            "true_label": group["true_label"].iloc[0],
            "prediction_correct": group["correct"].iloc[0],
            "n_patches": n,
            "n_correct_direction": len(correct),
            "n_incorrect_direction": len(incorrect),
            "n_neutral": len(neutral),
            "pct_correct_direction": 100 * len(correct) / n,
            "pct_incorrect_direction": 100 * len(incorrect) / n,
            "pct_neutral": 100 * len(neutral) / n,
            "total_correct_strength": correct_strength,
            "total_incorrect_strength": incorrect_strength,
            "correct_strength_per_patch": correct_strength / n,
            "incorrect_strength_per_patch": incorrect_strength / n,
            "mean_correct_patch_strength": (
                correct_strength / len(correct)
                if len(correct) else np.nan
            ),
            "mean_incorrect_patch_strength": (
                incorrect_strength / len(incorrect)
                if len(incorrect) else np.nan
            ),
            "total_absolute_contribution": (
                group["absolute_contribution"].sum()
            ),
            "mean_absolute_contribution": (
                group["absolute_contribution"].mean()
            ),
            "net_contribution": group["contribution"].sum(),
        })

    return pd.DataFrame(rows)


def summarize_rankings(patches):

    rows = []

    for (fold, case_id, stain), group in patches.groupby(
        ["outer_fold", "case_id", "stain"]
    ):

        rows.append({
            "outer_fold": fold,
            "case_id": case_id,
            "stain": stain,
            "n_patches": len(group),
            "mean_attention_rank": (
                group["attention_rank"].mean()
            ),
            "median_attention_rank": (
                group["attention_rank"].median()
            ),
            "mean_normalized_rank": (
                group["normalized_rank"].mean()
            ),
            "median_normalized_rank": (
                group["normalized_rank"].median()
            ),
            "pct_patches_in_top_10_percent": (
                100 * (group["normalized_rank"] < 0.1).mean()
            ),
            "pct_patches_in_top_25_percent": (
                100 * (group["normalized_rank"] < 0.25).mean()
            ),
        })

    return pd.DataFrame(rows)


def main():

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    # Confirm all models are available
    for outer in FOLDS:

        checkpoint_path = (
            OUTPUT_DIR / f"outer_{outer}" / "refit.pth"
        )

        prediction_path = (
            OUTPUT_DIR / f"outer_{outer}" / "predictions.csv"
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)

        if not prediction_path.exists():
            raise FileNotFoundError(prediction_path)

    patches, slice_to_class = prepare_case_index(
        str(LABELS_CSV),
        PATCHES_DIR,
    )

    all_predictions = []
    all_stain_rows = []
    all_patch_frames = []
    all_validation_rows = []

    for outer in FOLDS:

        print(f"\nAnalyzing fold {outer}")

        fold_dir = OUTPUT_DIR / f"outer_{outer}"

        checkpoint = torch.load(
            fold_dir / "refit.pth",
            map_location="cpu",
        )

        model = build_model(
            checkpoint["hparams"],
            checkpoint["seed"],
            checkpoint["pooled_dim"],
        ).to(DEVICE)

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model.eval()

        test_dataset, _ = make_dataset(
            checkpoint["test_cases"],
            patches,
            slice_to_class,
            EMBEDDINGS_DIR,
            checkpoint["per_slice_cap"],
            checkpoint["max_slices_per_stain"],
            shuffle_patches=False,
        )

        test_loader = make_loader(
            test_dataset,
            False,
            SEED,
            0,
            DEVICE.type == "cuda",
        )

        fold_predictions = []

        for batch in test_loader:

            case = batch[0]

            prediction, stains, patch_df, validation = (
                analyze_case(model, case, outer)
            )

            fold_predictions.append(prediction)
            all_predictions.append(prediction)
            all_stain_rows.extend(stains)
            all_patch_frames.append(patch_df)
            all_validation_rows.append(validation)

            print(
                f"Case {prediction['case_id']}: "
                f"{len(patch_df)} patches analyzed"
            )

        # Confirm predictions match the original evaluation
        original = pd.read_csv(
            fold_dir / "predictions.csv"
        ).sort_values("case_id")

        new = pd.DataFrame(
            fold_predictions
        ).sort_values("case_id")

        for column in [
            "case_id",
            "true_label",
            "predicted_label",
        ]:
            if not np.array_equal(
                original[column].to_numpy(),
                new[column].to_numpy(),
            ):
                raise RuntimeError(
                    f"Prediction mismatch in fold {outer}: "
                    f"{column}"
                )

        if not np.allclose(
            original["prob_high_grade"],
            new["prob_high_grade"],
            atol=1e-5,
            rtol=1e-5,
        ):
            raise RuntimeError(
                f"Probability mismatch in fold {outer}"
            )

        print(f"Fold {outer}: prediction checks passed")

        del model

    # ----------------------------------------------
    # Combine all five folds
    # ----------------------------------------------

    predictions_df = pd.DataFrame(all_predictions)
    stain_df = pd.DataFrame(all_stain_rows)
    patch_df = pd.concat(
        all_patch_frames,
        ignore_index=True,
    )

    validation_df = pd.DataFrame(all_validation_rows)

    if (
        len(predictions_df) != 99
        or predictions_df["case_id"].nunique() != 99
    ):
        raise RuntimeError(
            "Expected exactly 99 unique held-out cases"
        )

    contribution_summary = summarize_contributions(
        patch_df
    )

    rank_summary = summarize_rankings(patch_df)

    outputs = {
        "case_predictions.csv": predictions_df,
        "stain_attention.csv": stain_df,
        "patch_contributions.csv": patch_df,
        "stain_contribution_summary.csv": contribution_summary,
        "stain_rank_summary.csv": rank_summary,
        "validation_checks.csv": validation_df,
    }

    for filename, dataframe in outputs.items():

        dataframe.to_csv(
            ANALYSIS_DIR / filename,
            index=False,
        )

        print(f"Saved {filename}")

    print("\nAnalysis complete!")
    print(f"Total cases: {len(predictions_df)}")
    print(f"Total patches: {len(patch_df)}")
    print(f"Accuracy: {predictions_df['correct'].mean():.4f}")
    print(f"Misclassified cases: {(~predictions_df['correct']).sum()}")
    print(f"Results saved to: {ANALYSIS_DIR}")


if __name__ == "__main__":
    main()