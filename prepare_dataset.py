
import random
import shutil
import csv
from pathlib import Path

# ==========================================
# 1. PROJECT DIRECTORIES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "prepared_dataset"

CLASSES = ["NORMAL", "PNEUMONIA"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

RANDOM_SEED = 42
VALIDATION_RATIO = 0.20

# ==========================================
# 2. CHECK DATASET DIRECTORIES
# ==========================================

if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"{OUTPUT_DIR} already exists. "
        "Rename or remove it before creating a new split."
    )

for split in ["train", "test"]:
    for class_name in CLASSES:
        folder = DATASET_DIR / split / class_name

        if not folder.exists():
            raise FileNotFoundError(
                f"Dataset folder not found: {folder}"
            )

# ==========================================
# 3. CREATE OUTPUT DIRECTORIES
# ==========================================

for split in ["train", "val", "test"]:
    for class_name in CLASSES:
        (OUTPUT_DIR / split / class_name).mkdir(
            parents=True,
            exist_ok=True
        )

# ==========================================
# 4. STRATIFIED TRAIN/VALIDATION SPLIT
# ==========================================

rng = random.Random(RANDOM_SEED)
manifest = []

print("\nCREATING TRAINING AND VALIDATION SPLITS")

for class_name in CLASSES:

    source_folder = DATASET_DIR / "train" / class_name

    images = sorted([
        path for path in source_folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and not path.name.startswith("._")
    ])

    rng.shuffle(images)

    validation_count = round(
        len(images) * VALIDATION_RATIO
    )

    validation_images = images[:validation_count]
    training_images = images[validation_count:]

    for split_name, image_list in [
        ("train", training_images),
        ("val", validation_images)
    ]:

        destination = OUTPUT_DIR / split_name / class_name

        for image_path in image_list:
            shutil.copy2(
                image_path,
                destination / image_path.name
            )

            manifest.append([
                str(image_path),
                split_name,
                class_name
            ])

    print(f"\n{class_name}")
    print("Training:", len(training_images))
    print("Validation:", len(validation_images))

# ==========================================
# 5. COPY INDEPENDENT TEST DATASET
# ==========================================

print("\nCOPYING INDEPENDENT TEST DATASET")

for class_name in CLASSES:

    source_folder = DATASET_DIR / "test" / class_name
    destination = OUTPUT_DIR / "test" / class_name

    images = [
        path for path in source_folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and not path.name.startswith("._")
    ]

    for image_path in images:
        shutil.copy2(
            image_path,
            destination / image_path.name
        )

        manifest.append([
            str(image_path),
            "test",
            class_name
        ])

    print(f"{class_name}: {len(images)} images")

# ==========================================
# 6. SAVE DATASET MANIFEST
# ==========================================

manifest_path = OUTPUT_DIR / "dataset_manifest.csv"

with open(manifest_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "source_path",
        "split",
        "class"
    ])

    writer.writerows(manifest)

# ==========================================
# 7. FINAL DATASET SUMMARY
# ==========================================

print("\n================================")
print("DATASET PREPARATION COMPLETED")
print("================================")

for split in ["train", "val", "test"]:

    print(f"\n{split.upper()} DATASET")

    total = 0

    for class_name in CLASSES:

        folder = OUTPUT_DIR / split / class_name

        count = sum(
            1 for path in folder.iterdir()
            if path.is_file()
        )

        total += count

        print(f"{class_name}: {count}")

    print("TOTAL:", total)

print("\nPrepared dataset location:")
print(OUTPUT_DIR)
