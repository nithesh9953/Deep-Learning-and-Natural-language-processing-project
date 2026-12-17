
from pathlib import Path
from PIL import Image
import shutil

BASE_DIR = Path(__file__).resolve().parent

SOURCE = BASE_DIR / "dataset" / "Corn_Gray_Spot"

TARGET = BASE_DIR / "classification_dataset"

DISEASE = TARGET / "Corn_Gray_Spot"
HEALTHY = TARGET / "Corn_Healthy"

DISEASE.mkdir(parents=True, exist_ok=True)
HEALTHY.mkdir(parents=True, exist_ok=True)

count = 0
skipped = 0

for file in sorted(SOURCE.iterdir()):

    if not file.is_file():
        continue

    if file.suffix.lower() not in [
        ".jpg", ".jpeg", ".png"
    ]:
        continue

    # Skip augmented images
    if file.name.lower().startswith("augmented"):
        skipped += 1
        continue

    try:
        with Image.open(file) as image:
            image.verify()

        shutil.copy2(file, DISEASE / file.name)

        count += 1

    except (OSError, ValueError):
        print("Invalid image:", file.name)

print("=" * 40)
print("CLASSIFICATION DATASET")
print("=" * 40)

print("Original images copied:", count)
print("Augmented images skipped:", skipped)

print("Dataset preparation completed!")
print("=" * 40)
