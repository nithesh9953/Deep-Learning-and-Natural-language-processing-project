from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent

DATASET = BASE_DIR / "dataset" / "Corn_Gray_Spot"

if not DATASET.is_dir():
    print("Dataset folder not found!")
    exit()

original = 0
augmented = 0
invalid = 0

for file in DATASET.iterdir():

    if not file.is_file():
        continue

    if file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
        continue

    try:
        with Image.open(file) as image:
            image.verify()

        if file.name.lower().startswith("augmented"):
            augmented += 1
        else:
            original += 1

    except (OSError, ValueError):
        invalid += 1
        print("Invalid image:", file.name)

print("=" * 40)
print("CORN LEAF DATASET VERIFICATION")
print("=" * 40)
print("Total valid images:", original + augmented)
print("Original images:", original)
print("Augmented images:", augmented)
print("Invalid images:", invalid)
print("=" * 40)