
import json
import tensorflow as tf
from pathlib import Path

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
    CSVLogger
)
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

TRAIN_DIR = BASE_DIR / "prepared_dataset" / "train"
VAL_DIR = BASE_DIR / "prepared_dataset" / "val"

MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.0001
SEED = 42

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

tf.keras.utils.set_random_seed(SEED)

print("TensorFlow version:", tf.__version__)

# ==========================================
# 2. LOAD TRAINING DATA
# ==========================================

print("\nLoading training dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=SEED
)

print("\nLoading validation dataset...")

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

print("\nClass mapping:")
for index, name in enumerate(train_ds.class_names):
    print(index, "=", name)

# ==========================================
# 3. CALCULATE CLASS WEIGHTS
# ==========================================

class_counts = np.bincount(
    np.concatenate([labels.numpy() for _, labels in train_ds]),
    minlength=2
)

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1]),
    y=np.repeat(
        np.array([0, 1]),
        class_counts
    )
)

class_weights = {
    0: float(class_weights[0]),
    1: float(class_weights[1])
}

print("\nClass counts:", class_counts)
print("Class weights:", class_weights)

with open(RESULTS_DIR / "custom_cnn_class_weights.json", "w") as file:
    json.dump(class_weights, file, indent=4)

# ==========================================
# 4. DATA AUGMENTATION
# ==========================================

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.10),
    layers.RandomTranslation(0.05, 0.05)
], name="data_augmentation")

# ==========================================
# 5. BUILD CUSTOM CNN
# ==========================================

def build_custom_cnn():

    inputs = layers.Input(
        shape=(224, 224, 3),
        name="input_image"
    )

    x = data_augmentation(inputs)

    # Normalize pixels from 0-255 to 0-1
    x = layers.Rescaling(1.0 / 255)(x)

    # Convolution Block 1
    x = layers.Conv2D(
        32, (3, 3), padding="same",
        use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Convolution Block 2
    x = layers.Conv2D(
        64, (3, 3), padding="same",
        use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Convolution Block 3
    x = layers.Conv2D(
        128, (3, 3), padding="same",
        use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Convolution Block 4
    x = layers.Conv2D(
        256, (3, 3), padding="same",
        use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Classification Head
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, activation="relu")(x)

    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(
        2,
        activation="softmax",
        name="classification_output"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="Custom_CNN"
    )

    return model


model = build_custom_cnn()

# ==========================================
# 6. COMPILE MODEL
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nCUSTOM CNN ARCHITECTURE")
model.summary()

# ==========================================
# 7. TRAINING CALLBACKS
# ==========================================

checkpoint_path = MODEL_DIR / "custom_cnn_best.keras"

callbacks = [

    ModelCheckpoint(
        filepath=checkpoint_path,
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
        RESULTS_DIR / "custom_cnn_training_history.csv"
    )
]

# ==========================================
# 8. TRAIN MODEL
# ==========================================

print("\nStarting Custom CNN training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# ==========================================
# 9. SAVE FINAL MODEL
# ==========================================

model.save(MODEL_DIR / "custom_cnn_final.keras")

# ==========================================
# 10. SAVE TRAINING HISTORY
# ==========================================

history_data = {
    key: [float(value) for value in values]
    for key, values in history.history.items()
}

with open(
    RESULTS_DIR / "custom_cnn_history.json",
    "w"
) as file:
    json.dump(history_data, file, indent=4)

# ==========================================
# 11. TRAINING SUMMARY
# ==========================================

print("\n====================================")
print("CUSTOM CNN TRAINING COMPLETED")
print("====================================")

print("Best model:", checkpoint_path)
print("Final model:", MODEL_DIR / "custom_cnn_final.keras")
print("Training history saved successfully.")

print("\nClass mapping:")
print("0 = NORMAL")
print("1 = PNEUMONIA")
