
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent

DATASET = BASE_DIR / "dataset" / "Corn_Gray_Spot"

CHARTS = BASE_DIR / "static" / "charts"


def generate_eda():

    CHARTS.mkdir(parents=True, exist_ok=True)

    files = [
        f for f in DATASET.iterdir()
        if f.is_file()
        and f.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    original = 0
    augmented = 0

    red = []
    green = []
    blue = []
    brightness = []

    for file in files:

        image = Image.open(file).convert("RGB")
        image = image.resize((128, 128))

        data = np.array(image) / 255.0

        if file.name.lower().startswith("augmented"):
            augmented += 1
        else:
            original += 1

        red.append(data[:, :, 0].mean())
        green.append(data[:, :, 1].mean())
        blue.append(data[:, :, 2].mean())

        brightness.append(data.mean())

    if not files:
        raise ValueError("No dataset images found")

    plt.style.use("dark_background")

    # Graph 1: Image Distribution

    plt.figure(figsize=(6, 4))

    plt.bar(
        ["Original", "Augmented"],
        [original, augmented],
        color=["#22d3ee", "#c084fc"]
    )

    plt.title("Image Distribution")
    plt.ylabel("Number of Images")
    plt.tight_layout()

    plt.savefig(CHARTS / "distribution.png")
    plt.close()

    # Graph 2: RGB Distribution

    plt.figure(figsize=(6, 4))

    plt.bar(
        ["Red", "Green", "Blue"],
        [np.mean(red), np.mean(green), np.mean(blue)],
        color=["#ef4444", "#22c55e", "#3b82f6"]
    )

    plt.title("Average RGB Intensity")
    plt.ylim(0, 1)
    plt.tight_layout()

    plt.savefig(CHARTS / "rgb.png")
    plt.close()

    # Graph 3: Brightness Distribution

    plt.figure(figsize=(6, 4))

    plt.hist(
        brightness,
        bins=10,
        range=(0, 1),
        color="#fb923c",
        edgecolor="white"
    )

    plt.title("Image Brightness")
    plt.xlabel("Brightness")
    plt.ylabel("Number of Images")
    plt.tight_layout()

    plt.savefig(CHARTS / "brightness.png")
    plt.close()

    return len(files), original, augmented


if __name__ == "__main__":

    total, original, augmented = generate_eda()

    print("EDA completed successfully!")
    print("Total Images:", total)
    print("Original Images:", original)
    print("Augmented Images:", augmented)
    print("Charts saved successfully!")
