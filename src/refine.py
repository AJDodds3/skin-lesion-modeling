from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
import torch

from src.data import CLINICAL_FIELDS, DIAGNOSES, load_metadata, patient_folds
from src.evaluate import patient_confusion, scores
from src.images import load_image_features
from src.models import metadata_input, predict, train_model


# These 11 fields are absent together in 804 original image records.
BLOCK_FIELDS = [
    "smoke", "drink", "pesticide", "gender", "skin_cancer_history",
    "cancer_history", "has_piped_water", "has_sewage_system",
    "fitspatrick", "diameter_1", "diameter_2",
]
FIELD_TESTS = {field: [field] for field in CLINICAL_FIELDS}
FIELD_TESTS["both_diameters"] = ["diameter_1", "diameter_2"]
FIELD_TESTS["11_field_block"] = BLOCK_FIELDS


# name: (uses photographs, includes missingness flags, training mask rate)
FULL_MODELS = {
    "clinical_original": (False, True, 0),
    "clinical_no_indicators": (False, False, 0),
    "fusion_original": (True, True, 0),
    "fusion_no_indicators": (True, False, 0),
    "fusion_masked": (True, True, 0.25),
}
BIOPSIED_MODELS = {
    "image_only": (True, True, 0),
    "clinical_only": (False, True, 0),
    "fusion": (True, True, 0),
}


def hide_selected(values, fields):
    """Hide named original clinical fields without changing the input columns."""
    modified = values.copy()
    for field in fields:
        modified[field] = np.nan
    return modified


def run_folds(data, features, model_specs, run_field_tests=False):
    """Train each model per fold and save one held-out prediction per image."""
    labels = pd.Categorical(data["diagnostic"], categories=DIAGNOSES).codes
    clinical = metadata_input(data, CLINICAL_FIELDS)
    blank_images = np.empty((len(data), 0), dtype=np.float32)

    predictions = {}
    for name in model_specs:
        predictions[name] = np.full(len(data), -1, dtype=int)

    manual_predictions = {}
    if run_field_tests:
        for name in ["clinical_original", "fusion_original", "fusion_masked"]:
            for test_name in FIELD_TESTS:
                manual_predictions[(name, test_name)] = np.full(len(data), -1, dtype=int)

    losses = []
    for fold, (train, test) in enumerate(patient_folds(data), start=1):
        seed = 42 + fold
        print(f"Fold {fold}: {len(train)} training, {len(test)} held out", flush=True)
        for name, (uses_image, indicators, mask_rate) in model_specs.items():
            image_inputs = features if uses_image else blank_images
            values = clinical if name != "image_only" else clinical.iloc[:, :0]
            model, preprocessor, history = train_model(
                image_inputs[train], values.iloc[train], labels[train],
                len(DIAGNOSES), seed, mask_rate=mask_rate,
                include_missingness=indicators,
            )
            probabilities = predict(
                model, preprocessor, image_inputs[test], values.iloc[test],
                include_missingness=indicators,
            )
            predictions[name][test] = probabilities.argmax(axis=1)
            print(f"  {name}: loss {history[0]:.3f} -> {history[-1]:.3f}", flush=True)

            for epoch, loss in enumerate(history, start=1):
                losses.append({"fold": fold, "model": name, "epoch": epoch,
                               "training_loss": loss})

            if run_field_tests and name in ["clinical_original", "fusion_original", "fusion_masked"]:
                for test_name, fields in FIELD_TESTS.items():
                    hidden = hide_selected(values.iloc[test], fields)
                    scores_for_case = predict(model, preprocessor, image_inputs[test], hidden)
                    manual_predictions[(name, test_name)][test] = scores_for_case.argmax(axis=1)

    for name, outputs in predictions.items():
        if (outputs < 0).any():
            raise ValueError(f"Missing held-out predictions for {name}")
    for (name, test_name), outputs in manual_predictions.items():
        if (outputs < 0).any():
            raise ValueError(f"Missing predictions for {name}, {test_name}")

    return predictions, manual_predictions, losses


def evaluate_group(data, predictions, subset):
    """Evaluate paired predictions with the same 2,000 patient bootstrap draws."""
    patients = data["patient_id"].nunique()
    random = np.random.default_rng(42)
    weights = random.multinomial(patients, np.full(patients, 1 / patients), size=2000)
    metrics = []
    bootstrap_scores = {}

    for name, predicted in predictions.items():
        counts = patient_confusion(data, np.array(DIAGNOSES)[predicted])
        point = scores(counts.sum(axis=0))
        matrices = (weights @ counts.reshape(patients, -1)).reshape(-1, 6, 6)
        boot = scores(matrices)
        bootstrap_scores[name] = boot
        low, high = np.quantile(boot[:, 1], [0.025, 0.975])
        metrics.append({
            "subset": subset, "model": name, "images": len(data),
            "patients": patients, "accuracy": point[0],
            "balanced_accuracy": point[1], "ci_low": low, "ci_high": high,
            "macro_f1": point[2], "recall_MEL": point[5], "recall_SCC": point[7],
        })

    contrasts = [
        ("clinical_original", "clinical_no_indicators"),
        ("fusion_original", "fusion_no_indicators"),
        ("fusion_masked", "fusion_original"),
    ] if subset == "all_images" else [
        ("fusion", "image_only"),
        ("fusion", "clinical_only"),
    ]
    differences = []
    for first, second in contrasts:
        first_score = next(x["balanced_accuracy"] for x in metrics if x["model"] == first)
        second_score = next(x["balanced_accuracy"] for x in metrics if x["model"] == second)
        sampled = bootstrap_scores[first][:, 1] - bootstrap_scores[second][:, 1]
        low, high = np.quantile(sampled, [0.025, 0.975])
        differences.append({
            "subset": subset, "comparison": f"{first} minus {second}",
            "balanced_accuracy_difference": first_score - second_score,
            "ci_low": low, "ci_high": high,
        })
    return metrics, differences


def field_results(data, baseline, masked):
    """Compute the change from each model's original, unmasked evaluation."""
    original_values = metadata_input(data, CLINICAL_FIELDS)
    rows = []
    for (model, field), predictions in masked.items():
        original = scores(patient_confusion(data, np.array(DIAGNOSES)[baseline[model]]).sum(axis=0))
        changed = scores(patient_confusion(data, np.array(DIAGNOSES)[predictions]).sum(axis=0))
        affected = int(original_values[FIELD_TESTS[field]].notna().any(axis=1).sum())
        counts = np.bincount(predictions, minlength=len(DIAGNOSES))
        common = int(counts.argmax())
        rows.append({
            "model": model, "hidden_fields": field, "affected_images": affected,
            "balanced_accuracy": changed[1],
            "change_from_original": changed[1] - original[1],
            "macro_f1": changed[2],
            "changed_predictions": int((predictions != baseline[model]).sum()),
            "most_common_prediction": DIAGNOSES[common],
            "most_common_fraction": counts[common] / len(predictions),
        })
    return pd.DataFrame(rows)


def plot_results(metrics, manual, biopsied_data, biopsied_predictions, results_dir):
    def plot_subset(subset, order, filename):
        group = metrics[metrics["subset"] == subset].set_index("model").loc[order]
        fig, ax = plt.subplots(figsize=(7.5, 3.8), layout="constrained")
        x = np.arange(len(order))
        ax.bar(x, group["balanced_accuracy"] * 100)
        ax.errorbar(x, group["balanced_accuracy"] * 100,
                    yerr=[(group["balanced_accuracy"] - group["ci_low"]) * 100,
                          (group["ci_high"] - group["balanced_accuracy"]) * 100],
                    fmt="none", capsize=3, color="black")
        ax.set_xticks(x, [name.replace("_", "\n") for name in order])
        ax.set_ylabel("Balanced accuracy (%)")
        ax.set_ylim(0, 100)
        fig.savefig(results_dir / filename, dpi=180)
        plt.close(fig)

    plot_subset("all_images", list(FULL_MODELS), "refinement_missingness_indicators.png")
    plot_subset("biopsied", list(BIOPSIED_MODELS), "refinement_biopsied.png")

    selected = ["smoke", "fitspatrick", "both_diameters", "11_field_block"]
    models = ["clinical_original", "fusion_original", "fusion_masked"]
    fig, ax = plt.subplots(figsize=(7.6, 4), layout="constrained")
    x = np.arange(len(selected))
    for i, name in enumerate(models):
        group = manual[manual["model"] == name].set_index("hidden_fields").loc[selected]
        ax.bar(x + (i - 1) * 0.25, group["change_from_original"] * 100,
               width=0.25, label=name.replace("_", " "))
    ax.set_xticks(x, [name.replace("_", "\n") for name in selected])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Change in balanced accuracy (percentage points)")
    ax.legend(fontsize=8)
    fig.savefig(results_dir / "refinement_manual_masking.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4), layout="constrained")
    for model, ax in zip(["image_only", "fusion"], axes):
        matrix = patient_confusion(
            biopsied_data, np.array(DIAGNOSES)[biopsied_predictions[model]]
        ).sum(axis=0)
        ConfusionMatrixDisplay(matrix, display_labels=DIAGNOSES).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d"
        )
        ax.set_title(f"Biopsied only: {model.replace('_', ' ')}")
    fig.savefig(results_dir / "refinement_biopsied_confusion.png", dpi=180)
    plt.close(fig)


def run_refinement(root):
    data = load_metadata(root / "data/metadata.csv")
    features = load_image_features(data, root)
    processed = root / "data/processed"
    results = root / "results"
    processed.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)

    print("FULL DATASET: missingness indicators and manual masking", flush=True)
    full_pred, manual_pred, full_losses = run_folds(data, features, FULL_MODELS, True)
    full_metrics, full_differences = evaluate_group(data, full_pred, "all_images")
    manual = field_results(data, full_pred, manual_pred)

    biopsied_mask = data["biopsed"].eq(True).to_numpy()
    biopsied_data = data.loc[biopsied_mask].reset_index(drop=True)
    counts = data.groupby(["biopsed", "diagnostic"]).agg(
        images=("img_id", "size"), patients=("patient_id", "nunique")
    )
    counts.to_csv(results / "refinement_biopsy_counts.csv")
    print(f"BIOPSIED ONLY: {len(biopsied_data)} images, "
          f"{biopsied_data['patient_id'].nunique()} patients", flush=True)
    bio_pred, _, bio_losses = run_folds(biopsied_data, features[biopsied_mask], BIOPSIED_MODELS)
    bio_metrics, bio_differences = evaluate_group(biopsied_data, bio_pred, "biopsied")

    metrics = pd.DataFrame(full_metrics + bio_metrics)
    differences = pd.DataFrame(full_differences + bio_differences)
    metrics.to_csv(results / "refinement_metrics.csv", index=False)
    differences.to_csv(results / "refinement_paired_differences.csv", index=False)
    manual.to_csv(results / "refinement_field_masking.csv", index=False)
    pd.DataFrame(full_losses + bio_losses).to_csv(results / "refinement_training_loss.csv", index=False)

    pd.DataFrame(full_pred).assign(img_id=data["img_id"]).to_csv(
        processed / "refinement_full_predictions.csv", index=False)
    pd.DataFrame(bio_pred).assign(img_id=biopsied_data["img_id"]).to_csv(
        processed / "refinement_biopsied_predictions.csv", index=False)
    plot_results(metrics, manual, biopsied_data, bio_pred, results)

    old = results / "prototype_metrics.csv"
    if old.exists():
        previous = pd.read_csv(old)
        previous = previous[previous["metric"] == "balanced_accuracy"].set_index("condition")
        current = metrics.set_index(["subset", "model"])
        for previous_name, current_name in [
            ("full_metadata", "clinical_original"),
            ("fusion_standard_0", "fusion_original"),
            ("fusion_masked_0", "fusion_masked"),
        ]:
            difference = abs(previous.loc[previous_name, "estimate"] -
                             current.loc[("all_images", current_name), "balanced_accuracy"])
            print(f"Old vs rerun {previous_name}: difference = {difference:.5f}", flush=True)
    print("\nRefinement results:", flush=True)
    print(metrics[["subset", "model", "balanced_accuracy", "macro_f1", "recall_MEL"]].round(4).to_string(index=False))
    return metrics


if __name__ == "__main__":
    torch.set_num_threads(4)
    run_refinement(Path(__file__).resolve().parents[1])
