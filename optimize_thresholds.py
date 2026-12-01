
import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef
)

# ==================================================
# 1. CONFIGURATION
# ==================================================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

MODEL_PATH = "models/custom_cnn_best.keras"
VAL_DIR = "prepared_dataset/val"
TEST_DIR = "prepared_dataset/test"

os.makedirs("results", exist_ok=True)


# ==================================================
# 2. LOAD MODEL
# ==================================================

print("\nLOADING CUSTOM CNN MODEL...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")


# ==================================================
# 3. LOAD DATASET
# ==================================================

def load_dataset(directory):

    dataset = tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return dataset


# ==================================================
# 4. GENERATE PREDICTIONS
# ==================================================

def get_predictions(directory):

    dataset = load_dataset(directory)

    # Actual labels
    y_true = np.concatenate([
        labels.numpy()
        for images, labels in dataset
    ])

    # Preserve original image paths
    image_paths = dataset.file_paths

    # Model predictions
    probabilities = model.predict(
        dataset,
        verbose=1
    )

    # Class 1 = PNEUMONIA
    pneumonia_scores = probabilities[:, 1]

    # Check that predictions and paths match
    if not (
        len(y_true) ==
        len(pneumonia_scores) ==
        len(image_paths)
    ):
        raise ValueError(
            "Mismatch between labels, predictions and image paths."
        )

    print("\nMODEL OUTPUT ANALYSIS")

    print("Number of images:", len(y_true))

    print(
        "Average NORMAL probability:",
        np.mean(probabilities[:, 0])
    )

    print(
        "Average PNEUMONIA probability:",
        np.mean(probabilities[:, 1])
    )

    return y_true, pneumonia_scores, image_paths


# ==================================================
# 5. CALCULATE EVALUATION METRICS
# ==================================================

def calculate_metrics(y_true, scores, threshold):

    y_pred = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0
    )

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0 else 0
    )

    return {
        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "sensitivity": float(sensitivity),

        "specificity": float(specificity),

        "f1_score": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_true, scores)
        ),

        "mcc": float(
            matthews_corrcoef(y_true, y_pred)
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


# ==================================================
# 6. VALIDATION PREDICTIONS
# ==================================================

print("\nGENERATING VALIDATION PREDICTIONS...")

y_val, val_scores, val_paths = get_predictions(
    VAL_DIR
)


# ==================================================
# 7. VALIDATION PROBABILITY ANALYSIS
# ==================================================

print("\nVALIDATION PROBABILITY ANALYSIS")
print("--------------------------------")

print("Minimum:", np.min(val_scores))
print("Maximum:", np.max(val_scores))
print("Mean:", np.mean(val_scores))
print("Standard deviation:", np.std(val_scores))

print("\nProbability distribution:")

print(
    np.percentile(
        val_scores,
        [0, 10, 25, 50, 75, 90, 95, 99, 100]
    )
)

normal_scores = val_scores[y_val == 0]

pneumonia_scores = val_scores[y_val == 1]

print("\nNORMAL IMAGES")

print("Count:", len(normal_scores))
print("Mean:", np.mean(normal_scores))
print("Minimum:", np.min(normal_scores))
print("Maximum:", np.max(normal_scores))

print("\nPNEUMONIA IMAGES")

print("Count:", len(pneumonia_scores))
print("Mean:", np.mean(pneumonia_scores))
print("Minimum:", np.min(pneumonia_scores))
print("Maximum:", np.max(pneumonia_scores))


# ==================================================
# 8. OPTIMIZE THRESHOLD USING VALIDATION DATA
# ==================================================

print("\nTESTING VALIDATION THRESHOLDS...")

thresholds = np.round(
    np.arange(0.01, 1.00, 0.01),
    2
)

results = []

for threshold in thresholds:

    metrics = calculate_metrics(
        y_val,
        val_scores,
        threshold
    )

    results.append(metrics)


results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/custom_cnn_validation_thresholds.csv",
    index=False
)

# Require at least 90% specificity
eligible = results_df[
    results_df["specificity"] >= 0.90
]

if eligible.empty:

    print(
        "\nNo threshold achieved 90% validation specificity."
    )

    print(
        "Maximum specificity:",
        results_df["specificity"].max()
    )

    raise SystemExit(1)


# Select highest sensitivity.
# Break ties using higher specificity and then higher threshold.

best_row = eligible.sort_values(
    by=[
        "sensitivity",
        "specificity",
        "threshold"
    ],
    ascending=[
        False,
        False,
        False
    ]
).iloc[0]


best_threshold = float(
    best_row["threshold"]
)


# ==================================================
# 9. DISPLAY BEST VALIDATION RESULTS
# ==================================================

print("\nBEST VALIDATION THRESHOLD")
print("-------------------------")

print(f"Threshold:   {best_threshold:.2f}")
print(f"Accuracy:    {best_row['accuracy']:.4f}")
print(f"Precision:   {best_row['precision']:.4f}")
print(f"Sensitivity: {best_row['sensitivity']:.4f}")
print(f"Specificity: {best_row['specificity']:.4f}")
print(f"F1-score:    {best_row['f1_score']:.4f}")
print(f"ROC-AUC:     {best_row['roc_auc']:.4f}")
print(f"MCC:         {best_row['mcc']:.4f}")


# ==================================================
# 10. SAVE SELECTED THRESHOLD
# ==================================================

threshold_data = {
    "model": "Custom CNN",

    "selected_threshold": best_threshold,

    "selection_rule": (
        "Highest validation sensitivity among thresholds "
        "with validation specificity >= 0.90"
    ),

    "validation_metrics": {
        key: float(value)
        for key, value in best_row.to_dict().items()
    }
}

with open(
    "results/custom_cnn_best_threshold.json",
    "w"
) as file:

    json.dump(
        threshold_data,
        file,
        indent=4
    )


# ==================================================
# 11. GENERATE INDEPENDENT TEST PREDICTIONS
# ==================================================

print("\nEVALUATING INDEPENDENT TEST DATASET...")

y_test, test_scores, test_paths = get_predictions(
    TEST_DIR
)


# ==================================================
# 12. EVALUATE USING FIXED VALIDATION THRESHOLD
# ==================================================

test_metrics = calculate_metrics(
    y_test,
    test_scores,
    best_threshold
)


print("\nCUSTOM CNN INDEPENDENT TEST RESULTS")
print("-----------------------------------")

for key, value in test_metrics.items():

    print(f"{key}: {value}")


# ==================================================
# 13. SAVE TEST METRICS
# ==================================================

with open(
    "results/custom_cnn_optimized_test_metrics.json",
    "w"
) as file:

    json.dump(
        test_metrics,
        file,
        indent=4
    )


# ==================================================
# 14. SAVE TEST PREDICTIONS WITH IMAGE PATHS
# ==================================================

test_predictions = pd.DataFrame({

    "image_path": test_paths,

    "actual_label": [
        CLASS_NAMES[label]
        for label in y_test
    ],

    "pneumonia_probability": test_scores,

    "predicted_label": [
        "PNEUMONIA"
        if score >= best_threshold
        else "NORMAL"
        for score in test_scores
    ],

    "threshold": best_threshold
})


test_predictions.to_csv(
    "results/custom_cnn_optimized_test_predictions.csv",
    index=False
)


# ==================================================
# 15. COMPLETION MESSAGE
# ==================================================

print("\n====================================")
print("THRESHOLD OPTIMIZATION COMPLETED")
print("====================================")

print("\nFiles saved:")

print("- custom_cnn_best_threshold.json")
print("- custom_cnn_validation_thresholds.csv")
print("- custom_cnn_optimized_test_metrics.json")
print("- custom_cnn_optimized_test_predictions.csv")

print("\nOriginal image paths have been preserved.")
