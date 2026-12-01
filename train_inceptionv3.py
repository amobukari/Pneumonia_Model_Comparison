
import os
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

from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    CSVLogger
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

SEED = 42
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.0001

tf.keras.utils.set_random_seed(SEED)

print("TensorFlow version:", tf.__version__)
print("InceptionV3 training started...")

# ==========================================
# 2. LOAD DATASET
# ==========================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    color_mode="rgb",
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "val",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    color_mode="rgb",
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    color_mode="rgb",
    shuffle=False
)

class_names = train_ds.class_names

print("Class names:", class_names)

assert class_names == ["NORMAL", "PNEUMONIA"], (
    "Unexpected class order. Check your dataset folders."
)

# ==========================================
# 3. PREPROCESSING
# ==========================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.map(
    lambda x, y: (preprocess_input(x), y),
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

val_ds = val_ds.map(
    lambda x, y: (preprocess_input(x), y),
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

test_ds = test_ds.map(
    lambda x, y: (preprocess_input(x), y),
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

# ==========================================
# 4. BUILD INCEPTIONV3 MODEL
# ==========================================

base_model = InceptionV3(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers
base_model.trainable = False

inputs = layers.Input(shape=(224, 224, 3))

x = base_model(inputs, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dense(
    128,
    activation="relu",
    kernel_regularizer=regularizers.l2(0.0001)
)(x)

x = layers.Dropout(0.5)(x)

outputs = layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = models.Model(inputs, outputs)

# ==========================================
# 5. COMPILE MODEL
# ==========================================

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

# ==========================================
# 6. CALLBACKS
# ==========================================

best_model_path = MODEL_DIR / "inceptionv3_best.keras"
final_model_path = MODEL_DIR / "inceptionv3_final.keras"

callbacks = [
    ModelCheckpoint(
        filepath=str(best_model_path),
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
        min_lr=0.000001,
        verbose=1
    ),

    CSVLogger(
        str(RESULT_DIR / "inceptionv3_training_history.csv")
    )
]

# ==========================================
# 7. TRAIN MODEL
# ==========================================

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# Save final model
model.save(final_model_path)

print("\nBest model:", best_model_path)
print("Final model:", final_model_path)

# ==========================================
# 8. LOAD BEST MODEL
# ==========================================

best_model = tf.keras.models.load_model(best_model_path)

# ==========================================
# 9. EVALUATE ON TEST DATA
# ==========================================

test_results = best_model.evaluate(
    test_ds,
    verbose=1
)

print("\nTEST RESULTS")

for name, value in zip(best_model.metrics_names, test_results):
    print(f"{name}: {value:.4f}")

# ==========================================
# 10. PREDICTIONS
# ==========================================

y_true = np.concatenate([
    labels.numpy().ravel()
    for _, labels in test_ds
]).astype(int)

y_prob = best_model.predict(test_ds, verbose=1).ravel()

# Default classification threshold
y_pred = (y_prob >= 0.5).astype(int)

# ==========================================
# 11. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_true, y_pred)

tn, fp, fn, tp = cm.ravel()

print("\nCONFUSION MATRIX")
print(cm)

# ==========================================
# 12. FINAL TEST METRICS
# ==========================================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred, zero_division=0
)

sensitivity = recall_score(
    y_true, y_pred, zero_division=0
)

specificity = tn / (tn + fp) if (tn + fp) else 0

f1 = f1_score(
    y_true, y_pred, zero_division=0
)

auc = roc_auc_score(y_true, y_prob)

print("\nFINAL TEST METRICS")
print(f"Accuracy:    {accuracy:.4f}")
print(f"Precision:   {precision:.4f}")
print(f"Sensitivity: {sensitivity:.4f}")
print(f"Specificity: {specificity:.4f}")
print(f"F1-score:    {f1:.4f}")
print(f"AUC:         {auc:.4f}")

# ==========================================
# 13. SAVE RESULTS
# ==========================================

results = pd.DataFrame([{
    "Model": "InceptionV3",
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
}])

results.to_csv(
    RESULT_DIR / "inceptionv3_test_results.csv",
    index=False
)

print("\nInceptionV3 training and evaluation completed.")
print(
    "Results saved to:",
    RESULT_DIR / "inceptionv3_test_results.csv"
)
