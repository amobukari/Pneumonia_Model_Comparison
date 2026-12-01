
import numpy as np
import tensorflow as tf

MODEL_PATH = "models/custom_cnn_best.keras"
VAL_DIR = "prepared_dataset/val"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

print("Loading best Custom CNN model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Loading validation dataset...")

dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    labels="inferred",
    label_mode="int",
    class_names=["NORMAL", "PNEUMONIA"],
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

y_true = np.concatenate([
    labels.numpy() for images, labels in dataset
])

probabilities = model.predict(dataset, verbose=1)

predictions = np.argmax(probabilities, axis=1)

print("\nMODEL OUTPUT ANALYSIS")
print("---------------------")

print("NORMAL predictions:", np.sum(predictions == 0))
print("PNEUMONIA predictions:", np.sum(predictions == 1))

print("\nAVERAGE CLASS PROBABILITIES")

print("NORMAL probability:",
      np.mean(probabilities[:, 0]))

print("PNEUMONIA probability:",
      np.mean(probabilities[:, 1]))

print("\nAVERAGE PROBABILITIES BY ACTUAL CLASS")

for class_id, class_name in enumerate(
    ["NORMAL", "PNEUMONIA"]
):
    scores = probabilities[y_true == class_id]

    print(
        class_name,
        "-> NORMAL:",
        np.mean(scores[:, 0]),
        "| PNEUMONIA:",
        np.mean(scores[:, 1])
    )

print("\nCOMPLETED.")
