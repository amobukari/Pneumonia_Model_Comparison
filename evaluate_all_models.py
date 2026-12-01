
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
    roc_auc_score
)

from tensorflow.keras.applications.resnet50 import (
    preprocess_input as resnet_preprocess
)

from tensorflow.keras.applications.densenet import (
    preprocess_input as densenet_preprocess
)

from tensorflow.keras.applications.inception_v3 import (
    preprocess_input as inception_preprocess
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
THRESHOLD = 0.50

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

print("TensorFlow version:", tf.__version__)

# ==========================================
# 2. LOAD TEST DATASET
# ==========================================

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "test",
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

y_true = np.concatenate([
    labels.numpy().ravel()
    for _, labels in test_ds
]).astype(int)

print("\nTest images:", len(y_true))
print("NORMAL:", np.sum(y_true == 0))
print("PNEUMONIA:", np.sum(y_true == 1))

assert len(y_true) == 624, "Unexpected test dataset size."

# ==========================================
# 3. DEFINE MODELS AND PREPROCESSING
# ==========================================

model_configs = {
    "Custom CNN": {
        "file": "custom_cnn_best.keras",
        "preprocess": None
    },

    "VGG16": {
        "file": "vgg16_best.keras",
        "preprocess": None
    },

    "ResNet50": {
        "file": "resnet50_best.keras",
        "preprocess": resnet_preprocess
    },

    "DenseNet121": {
        "file": "densenet121_best.keras",
        "preprocess": densenet_preprocess
    },

    "InceptionV3": {
        "file": "inceptionv3_best.keras",
        "preprocess": inception_preprocess
    }
}

# ==========================================
# 4. EVALUATE EACH MODEL
# ==========================================

all_results = []
all_confusion_matrices = []

for model_name, config in model_configs.items():

    print("\n" + "=" * 55)
    print("EVALUATING:", model_name)
    print("=" * 55)

    model_path = MODEL_DIR / config["file"]

    if not model_path.exists():
        print("Model not found:", model_path)
        continue

    # Load saved model
    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    print("Model loaded:", model_path.name)
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)

    # Apply the correct preprocessing
    if config["preprocess"] is not None:

        evaluation_ds = test_ds.map(
            lambda x, y: (
                config["preprocess"](x),
                y
            ),
            num_parallel_calls=tf.data.AUTOTUNE
        ).prefetch(tf.data.AUTOTUNE)

    else:
        # Custom CNN uses raw pixels.
        # VGG16 has preprocessing inside its saved model.
        evaluation_ds = test_ds

    # Generate predictions
    predictions = model.predict(
        evaluation_ds,
        verbose=1
    )

    # Extract pneumonia probabilities
    if predictions.ndim == 2 and predictions.shape[1] == 2:

        # Softmax models: class 1 = PNEUMONIA
        y_scores = predictions[:, 1]

    elif predictions.ndim == 2 and predictions.shape[1] == 1:

        # Sigmoid models
        y_scores = predictions[:, 0]

    else:
        raise ValueError(
            f"Unexpected output shape for {model_name}: "
            f"{predictions.shape}"
        )

    # Apply threshold
    y_pred = (y_scores >= THRESHOLD).astype(int)

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    sensitivity = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    auc = roc_auc_score(
        y_true,
        y_scores
    )

    # Store model results
    all_results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "F1_Score": f1,
        "AUC": auc,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

    all_confusion_matrices.append({
        "Model": model_name,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

    print("\nCONFUSION MATRIX")
    print(cm)

    print("\nPERFORMANCE METRICS")
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"F1-score:    {f1:.4f}")
    print(f"AUC:         {auc:.4f}")

    # Release model resources
    del model
    tf.keras.backend.clear_session()

# ==========================================
# 5. SAVE COMPARISON RESULTS
# ==========================================

results_df = pd.DataFrame(all_results)

results_path = RESULT_DIR / "five_model_comparison.csv"

results_df.to_csv(
    results_path,
    index=False
)

confusion_df = pd.DataFrame(
    all_confusion_matrices
)

confusion_path = (
    RESULT_DIR / "five_model_confusion_matrices.csv"
)

confusion_df.to_csv(
    confusion_path,
    index=False
)

# ==========================================
# 6. DISPLAY FINAL COMPARISON
# ==========================================

print("\n" + "=" * 75)
print("FINAL FIVE-MODEL COMPARISON")
print("=" * 75)

if not results_df.empty:
    print(
        results_df.round(4).to_string(index=False)
    )

    best_accuracy = results_df.loc[
        results_df["Accuracy"].idxmax()
    ]

    best_auc = results_df.loc[
        results_df["AUC"].idxmax()
    ]

    print("\nBEST MODEL BY ACCURACY:")
    print(best_accuracy["Model"])

    print("\nBEST MODEL BY AUC:")
    print(best_auc["Model"])

print("\nCOMPARISON COMPLETED")

print("Results saved to:", results_path)
print("Confusion matrices saved to:", confusion_path)
