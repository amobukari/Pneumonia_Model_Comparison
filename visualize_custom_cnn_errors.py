
import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# =====================================
# CONFIGURATION
# =====================================

PREDICTIONS_FILE = (
    "results/custom_cnn_optimized_test_predictions.csv"
)

OUTPUT_FILE = (
    "results/custom_cnn_false_positive_visualization.png"
)

NUMBER_OF_IMAGES = 12

# =====================================
# LOAD PREDICTIONS
# =====================================

print("\nLOADING TEST PREDICTIONS...")

df = pd.read_csv(PREDICTIONS_FILE)

# Select false positives
false_positives = df[
    (df["actual_label"] == "NORMAL") &
    (df["predicted_label"] == "PNEUMONIA")
].copy()

# Sort by highest pneumonia probability
false_positives = false_positives.sort_values(
    by="pneumonia_probability",
    ascending=False
)

print("Total false positives:", len(false_positives))

if false_positives.empty:
    raise ValueError("No false-positive images were found.")

# Select images to display
selected = false_positives.head(NUMBER_OF_IMAGES)

# =====================================
# DISPLAY FALSE POSITIVES
# =====================================

fig, axes = plt.subplots(
    3,
    4,
    figsize=(16, 12)
)

axes = axes.flatten()

for i, (_, row) in enumerate(selected.iterrows()):

    image_path = row["image_path"]

    probability = row["pneumonia_probability"]

    if not os.path.exists(image_path):
        print("Image not found:", image_path)
        axes[i].axis("off")
        continue

    try:
        image = Image.open(image_path).convert("RGB")

        axes[i].imshow(image)

        axes[i].set_title(
            f"False Positive\n"
            f"Pneumonia Probability: {probability:.2%}",
            fontsize=10
        )

        axes[i].axis("off")

    except Exception as error:
        print("Could not open image:", image_path)
        print("Error:", error)
        axes[i].axis("off")

# Hide unused positions
for j in range(len(selected), len(axes)):
    axes[j].axis("off")

plt.suptitle(
    "Custom CNN - False Positive Analysis",
    fontsize=16
)

plt.tight_layout()

os.makedirs("results", exist_ok=True)

plt.savefig(
    OUTPUT_FILE,
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("\nVISUALIZATION COMPLETED")
print("Saved to:", OUTPUT_FILE)