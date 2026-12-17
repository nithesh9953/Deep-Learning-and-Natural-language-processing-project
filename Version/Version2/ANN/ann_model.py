
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from PIL import Image
from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent

DATASET = BASE_DIR.parent / "dataset" / "Corn_Gray_Spot"

images = []

# Load dataset images
for file in sorted(DATASET.iterdir()):

    if file.suffix.lower() in [".jpg", ".jpeg", ".png"]:

        image = Image.open(file).convert("RGB")
        image = image.resize((64, 64))

        image = np.array(image, dtype=np.float32) / 255.0

        images.append(image)

images = np.array(images)

print("Total Images:", len(images))

# Shuffle images
np.random.default_rng(42).shuffle(images)

# ANN architecture
model = models.Sequential([

    layers.Input(shape=(64, 64, 3)),

    layers.Flatten(),

    layers.Dense(256, activation="relu"),

    layers.Dense(64, activation="relu"),

    layers.Dense(256, activation="relu"),

    layers.Dense(64 * 64 * 3, activation="sigmoid"),

    layers.Reshape((64, 64, 3))
])

model.compile(
    optimizer="adam",
    loss="mse"
)

model.summary()

# Train ANN
history = model.fit(
    images,
    images,
    epochs=20,
    batch_size=4,
    validation_split=0.2
)

# Create models folder
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# Save trained model
model.save(MODEL_DIR / "ann_model.keras")

# Save training history
with open(MODEL_DIR / "ann_history.json", "w") as file:
    json.dump(history.history, file)

print("ANN Training Completed!")
print("ANN Model Saved Successfully!")
