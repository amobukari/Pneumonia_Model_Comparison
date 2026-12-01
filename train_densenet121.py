
import tensorflow as tf
import numpy as np
import csv
from pathlib import Path

from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    CSVLogger
)

# =====================================================
# 1. CONFIGURATION
# =====================================================

SEED = 42
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.0001

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

print("TensorFlow version:", tf.__version__)
print("GPU devices:", tf.config.list_physical_devices("GPU"))
print("Starting DenseNet121 training...")

# =====================================================
# 2. LOAD DATASETS
# =====================================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    color_mode="rgb",
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "val",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    color_mode="rgb",
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    color_mode="rgb",
    shuffle=False
)

class_names = train_ds.class_names
print("Class names:", class_names)

if class_names != ["NORMAL", "PNEUMONIA"]:
    raise ValueError(
        f"Unexpected class order: {class_names}. "
        "Expected NORMAL followed by PNEUMONIA."
    )

# =====================================================
# 3. PREPROCESS DATA
# =====================================================

AUTOTUNE = tf.data.AUTOTUNE

def preprocess_images(images, labels):
    images = preprocess_input(images)
    return images, labels

train_ds = train_ds.map(
    preprocess_images,
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

val_ds = val_ds.map(
    preprocess_images,
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

test_ds = test_ds.map(
    preprocess_images,
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

# =====================================================
# 4. BUILD DENSENET121 MODEL
# =====================================================

base_model = DenseNet121(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained DenseNet121 layers
base_model.trainable = False

inputs = layers.Input(shape=(224, 224, 3))

x = base_model(inputs, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dense(
    128,
    activation="relu",
    kernel_regularizer=tf.keras.regularizers.l2(0.0001)
)(x)

x = layers.Dropout(0.5)(x)

outputs = layers.Dense(
    1,
    activation="sigmoid",
    name="pneumonia_output"
)(x)

model = models.Model(
    inputs=inputs,
    outputs=outputs,
    name="DenseNet121_Pneumonia_Classifier"
)

# =====================================================
# 5. COMPILE MODEL
# =====================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc")
    ]
)

model.summary()

# =====================================================
# 6. CALLBACKS
# =====================================================

checkpoint_path = MODEL_DIR / "densenet121_best.keras"

callbacks = [
    ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=3,
        min_lr=1e-6,
        verbose=1
    ),

    CSVLogger(
        str(RESULTS_DIR / "densenet121_training_history.csv")
    )
]

# =====================================================
# 7. TRAIN MODEL
# =====================================================

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# =====================================================
# 8. SAVE FINAL MODEL
# =====================================================

final_model_path = MODEL_DIR / "densenet121_final.keras"
model.save(final_model_path)

print("Best model:", checkpoint_path)
print("Final model:", final_model_path)

# =====================================================
# 9. EVALUATE ON TEST DATA
# =====================================================

best_model = tf.keras.models.load_model(checkpoint_path)

test_results = best_model.evaluate(
    test_ds,
    return_dict=True,
    verbose=1
)

print("\nTEST RESULTS")

for metric, value in test_results.items():
    print(f"{metric}: {value:.4f}")

# =====================================================
# 10. CONFUSION MATRIX AND ADDITIONAL METRICS
# =====================================================

y_true = np.concatenate([
    labels.numpy().ravel()
    for _, labels in test_ds
]).astype(int)

y_prob = best_model.predict(test_ds, verbose=1).ravel()
y_pred = (y_prob >= 0.5).astype(int)

tn = int(np.sum((y_true == 0) & (y_pred == 0)))
fp = int(np.sum((y_true == 0) & (y_pred == 1)))
fn = int(np.sum((y_true == 1) & (y_pred == 0)))
tp = int(np.sum((y_true == 1) & (y_pred == 1)))

accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
precision = tp / max(tp + fp, 1)
sensitivity = tp / max(tp + fn, 1)
specificity = tn / max(tn + fp, 1)
f1 = 2 * precision * sensitivity / max(
    precision + sensitivity, 1e-12
)

print("\nCONFUSION MATRIX")
print(np.array([[tn, fp], [fn, tp]]))

print("\nFINAL TEST METRICS")
print(f"Accuracy:    {accuracy:.4f}")
print(f"Precision:   {precision:.4f}")
print(f"Sensitivity: {sensitivity:.4f}")
print(f"Specificity: {specificity:.4f}")
print(f"F1-score:    {f1:.4f}")
print(f"AUC:         {test_results['auc']:.4f}")

# =====================================================
# 11. SAVE TEST RESULTS
# =====================================================

results_path = RESULTS_DIR / "densenet121_test_results.csv"

with open(results_path, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Model", "Accuracy", "Precision",
        "Sensitivity", "Specificity",
        "F1_Score", "AUC", "TN", "FP", "FN", "TP"
    ])

    writer.writerow([
        "DenseNet121",
        accuracy,
        precision,
        sensitivity,
        specificity,
        f1,
        test_results["auc"],
        tn, fp, fn, tp
    ])

print("\nDenseNet121 training and evaluation completed.")
print("Results saved to:", results_path)
