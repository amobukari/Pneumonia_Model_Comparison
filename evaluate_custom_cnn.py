
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    classification_report
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

TEST_DIR = BASE_DIR / "prepared_dataset" / "test"
MODEL_PATH = BASE_DIR / "models" / "custom_cnn_best.keras"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
PNEUMONIA_INDEX = 1

# ==========================================
# 2. LOAD TEST DATASET
# ==========================================

print("\nLoading independent test dataset...")

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

print("\nLoading Custom CNN...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

# ==========================================
# 4. GENERATE PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

y_true = np.concatenate([
    labels.numpy() for _, labels in test_ds
])

probabilities = model.predict(test_ds, verbose=1)

# Probability of PNEUMONIA
y_scores = probabilities[:, PNEUMONIA_INDEX]

# Standard classification threshold
THRESHOLD = 0.50

y_pred = (y_scores >= THRESHOLD).astype(int)

# ==========================================
# 5. CALCULATE PERFORMANCE METRICS
# ==========================================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred, zero_division=0
)

sensitivity = recall_score(
    y_true, y_pred, zero_division=0
)

cm = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

specificity = tn / (tn + fp) if (tn + fp) else 0

f1 = f1_score(
    y_true, y_pred, zero_division=0
)

roc_auc = roc_auc_score(y_true, y_scores)

mcc = matthews_corrcoef(y_true, y_pred)

# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n======================================")
print("CUSTOM CNN - TEST PERFORMANCE")
print("======================================")

print(f"Accuracy:     {accuracy:.4f}")
print(f"Precision:    {precision:.4f}")
print(f"Sensitivity:  {sensitivity:.4f}")
print(f"Specificity:  {specificity:.4f}")
print(f"F1-score:     {f1:.4f}")
print(f"ROC-AUC:      {roc_auc:.4f}")
print(f"MCC:          {mcc:.4f}")

print("\nCONFUSION MATRIX")
print(cm)

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    zero_division=0
))

# ==========================================
# 7. SAVE TEST PREDICTIONS
# ==========================================

prediction_df = pd.DataFrame({
    "actual_class": [
        CLASS_NAMES[index] for index in y_true
    ],
    "pneumonia_probability": y_scores,
    "predicted_class": [
        CLASS_NAMES[index] for index in y_pred
    ],
    "threshold": THRESHOLD
})

prediction_df.to_csv(
    RESULTS_DIR / "custom_cnn_test_predictions.csv",
    index=False
)

# ==========================================
# 8. SAVE PERFORMANCE METRICS
# ==========================================

metrics = {
    "model": "Custom CNN",
    "threshold": THRESHOLD,
    "accuracy": float(accuracy),
    "precision": float(precision),
    "sensitivity": float(sensitivity),
    "specificity": float(specificity),
    "f1_score": float(f1),
    "roc_auc": float(roc_auc),
    "mcc": float(mcc),
    "true_negative": int(tn),
    "false_positive": int(fp),
    "false_negative": int(fn),
    "true_positive": int(tp)
}

with open(
    RESULTS_DIR / "custom_cnn_test_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

print("\n======================================")
print("EVALUATION COMPLETED")
print("======================================")

print("Predictions saved successfully.")
print("Metrics saved successfully.")
