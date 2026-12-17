
from pathlib import Path
from PIL import Image
from datetime import datetime
import shutil
import random
import hashlib

# Project location
BASE_DIR = Path(r"D:\Corn_Leaf_Project")

SOURCE = BASE_DIR / "dataset" / "Corn_Gray_Spot"

TARGET = BASE_DIR / "processed_dataset"

print("Source folder:", SOURCE)
print("Target folder:", TARGET)

# Check original dataset
if not SOURCE.is_dir():
    raise FileNotFoundError(
        f"Original dataset not found: {SOURCE}"
    )

# Find original images
images = []
seen = set()

augmented = 0
duplicates = 0
invalid = 0

for file in sorted(SOURCE.rglob("*")):

    if not file.is_file():
        continue

    if file.suffix.lower() not in [
        ".jpg", ".jpeg", ".png", ".bmp"
    ]:
        continue

    if file.name.lower().startswith("augmented"):
        augmented += 1
        continue

    try:

        with Image.open(file) as image:

            image = image.convert("RGB")

            image_hash = hashlib.sha256(
                str(image.size).encode()
                + image.tobytes()
            ).hexdigest()

        if image_hash in seen:
            duplicates += 1
            continue

        seen.add(image_hash)
        images.append(file)

    except (OSError, ValueError):
        invalid += 1
        print("Invalid image:", file.name)

print("Valid original images:", len(images))

if len(images) < 10:
    raise ValueError(
        "Not enough images in the original dataset!"
    )

# Backup existing processed dataset
if TARGET.exists():

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup = BASE_DIR / (
        "processed_dataset_backup_" + timestamp
    )

    TARGET.rename(backup)

    print("Previous dataset backed up:", backup)

# Shuffle images
random.Random(42).shuffle(images)

total = len(images)

train_count = round(total * 0.70)
val_count = round(total * 0.15)

train_images = images[:train_count]

val_images = images[
    train_count:train_count + val_count
]

test_images = images[
    train_count + val_count:
]

# Create dataset splits
splits = {
    "train": train_images,
    "validation": val_images,
    "test": test_images
}

for split, files in splits.items():

    folder = TARGET / split / "Corn_Gray_Spot"

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    for index, file in enumerate(files):

        filename = f"{index:04d}_{file.name}"

        shutil.copy2(
            file,
            folder / filename
        )

    print("\nCreated folder:", folder)
    print("Images copied:", len(files))

# Final verification
print("\n" + "=" * 45)

print("DATASET PREPARATION COMPLETED")

print("=" * 45)

print("Original images:", total)
print("Augmented images excluded:", augmented)
print("Duplicates removed:", duplicates)
print("Invalid images:", invalid)

for split in ["train", "validation", "test"]:

    folder = TARGET / split / "Corn_Gray_Spot"

    count = sum(
        1 for file in folder.iterdir()
        if file.is_file()
    )

    print(split, ":", count)

    if count == 0:
        raise ValueError(
            f"No images copied to {folder}"
        )

print("=" * 45)
print("All dataset folders are ready!")
print("You can now run ResNet50.")
