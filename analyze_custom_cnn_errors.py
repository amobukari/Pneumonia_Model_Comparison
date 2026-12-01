
import pandas as pd
import os

FILE_PATH = "results/custom_cnn_optimized_test_predictions.csv"

df = pd.read_csv(FILE_PATH)

# Identify false positives and false negatives
false_positives = df[
    (df["actual_label"] == "NORMAL") &
    (df["predicted_label"] == "PNEUMONIA")
]

false_negatives = df[
    (df["actual_label"] == "PNEUMONIA") &
    (df["predicted_label"] == "NORMAL")
]

true_positives = df[
    (df["actual_label"] == "PNEUMONIA") &
    (df["predicted_label"] == "PNEUMONIA")
]

true_negatives = df[
    (df["actual_label"] == "NORMAL") &
    (df["predicted_label"] == "NORMAL")
]

print("\nCUSTOM CNN ERROR ANALYSIS")
print("=========================")

print("False Positives:", len(false_positives))
print("False Negatives:", len(false_negatives))
print("True Positives:", len(true_positives))
print("True Negatives:", len(true_negatives))

print("\nFALSE POSITIVE PROBABILITY ANALYSIS")
print("----------------------------------")

print("Mean:", false_positives["pneumonia_probability"].mean())
print("Minimum:", false_positives["pneumonia_probability"].min())
print("Maximum:", false_positives["pneumonia_probability"].max())

print("\nFALSE NEGATIVES")
print("---------------")

print(false_negatives[
    ["actual_label", "pneumonia_probability", "predicted_label"]
].to_string(index=False))

# Save detailed error records
os.makedirs("results", exist_ok=True)

false_positives.to_csv(
    "results/custom_cnn_false_positives.csv",
    index=False
)

false_negatives.to_csv(
    "results/custom_cnn_false_negatives.csv",
    index=False
)

print("\nError analysis files saved successfully.")
