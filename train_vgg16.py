
import os
import json
import numpy as np
import tensorflow as tf

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    CSVLogger
)

# ==================================================
# 1. CONFIGURATION
# ==================================================

SEED = 42

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30

LEARNING_RATE = 0.0001

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

TRAIN_DIR = Path("prepared_dataset/train")
VAL_DIR = Path("prepared_dataset/val")

MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

print("\nVGG16 TRANSFER LEARNING")
print("=======================")


# ==================================================
# 2. LOAD TRAINING DATASET
# ==================================================

print("\nLoading training dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED
)


# ==================================================
# 3. LOAD VALIDATION DATASET
# ==================================================

print("\nLoading validation dataset...")

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==================================================
# 4. CALCULATE CLASS WEIGHTS
# ==================================================

print("\nCalculating class weights...")

# Extract training labels
train_labels = np.concatenate([
    labels.numpy()
    for images, labels in train_ds
])

# Count images in each class
class_counts = np.bincount(
    train_labels,
    minlength=2
)

# Calculate balanced class weights
class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1]),
    y=train_labels
)

class_weights = {
    0: float(class_weights_array[0]),
    1: float(class_weights_array[1])
}

print("Class mapping:", CLASS_NAMES)
print("Class counts:", class_counts)
print("Class weights:", class_weights)


# ==================================================
# 5. DATA AUGMENTATION
# ==================================================

data_augmentation = models.Sequential([

    layers.RandomFlip("horizontal"),

    layers.RandomRotation(0.05),

    layers.RandomZoom(0.10),

    layers.RandomTranslation(0.05, 0.05)

], name="data_augmentation")


# ==================================================
# 6. BUILD VGG16 MODEL
# ==================================================

print("\nLoading ImageNet-pretrained VGG16...")

base_model = VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained VGG16 layers initially
base_model.trainable = False

inputs = layers.Input(
    shape=(224, 224, 3),
    name="input_image"
)

# Data augmentation
x = data_augmentation(inputs)

# VGG16-specific preprocessing
x = layers.Lambda(
    preprocess_input,
    name="vgg16_preprocessing"
)(x)

# Extract features using pretrained VGG16
x = base_model(
    x,
    training=False
)

# Classification head
x = layers.GlobalAveragePooling2D()(x)

x = layers.Dense(
    256,
    activation="relu"
)(x)

x = layers.Dropout(0.5)(x)

outputs = layers.Dense(
    2,
    activation="softmax",
    name="classification_output"
)(x)

# Create complete model
model = models.Model(
    inputs=inputs,
    outputs=outputs,
    name="VGG16_Pneumonia_Classifier"
)

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nVGG16 MODEL ARCHITECTURE")
model.summary()


# ==================================================
# 7. TRAINING CALLBACKS
# ==================================================

checkpoint_path = MODEL_DIR / "vgg16_best.keras"

callbacks = [

    ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=7,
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
        str(RESULTS_DIR / "vgg16_training_history.csv")
    )
]


# ==================================================
# 8. TRAIN VGG16
# ==================================================

print("\nStarting VGG16 training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)


# ==================================================
# 9. SAVE FINAL MODEL
# ==================================================

final_model_path = MODEL_DIR / "vgg16_final.keras"

model.save(final_model_path)


# ==================================================
# 10. SAVE TRAINING HISTORY
# ==================================================

history_data = {
    key: [float(value) for value in values]
    for key, values in history.history.items()
}

with open(
    RESULTS_DIR / "vgg16_history.json",
    "w"
) as file:

    json.dump(
        history_data,
        file,
        indent=4
    )


# ==================================================
# 11. TRAINING SUMMARY
# ==================================================

print("\n====================================")
print("VGG16 TRAINING COMPLETED")
print("====================================")

print("Best model:", checkpoint_path)

print("Final model:", final_model_path)

print("Training history saved successfully.")

print("\nClass mapping:")
print("0 = NORMAL")
print("1 = PNEUMONIA")

print("\nTraining epochs completed:", len(history.history["loss"]))

print(
    "Best validation accuracy:",
    max(history.history["val_accuracy"])
)

print(
    "Best validation loss:",
    min(history.history["val_loss"])
)
