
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

# Shuffle dataset
np.random.default_rng(42).shuffle(images)

tf.keras.utils.set_random_seed(42)

# CNN Architecture
model = models.Sequential([

    layers.Input(shape=(64, 64, 3)),

    # Encoder
    layers.Conv2D(
        32, (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.MaxPooling2D(2),

    layers.Conv2D(
        64, (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.MaxPooling2D(2),

    # Decoder
    layers.Conv2D(
        64, (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.UpSampling2D(2),

    layers.Conv2D(
        32, (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.UpSampling2D(2),

    layers.Conv2D(
        3, (3, 3),
        activation="sigmoid",
        padding="same"
    )

])

# Compile model
model.compile(
    optimizer="adam",
    loss="mse"
)

model.summary()

# Train CNN model
history = model.fit(
    images,
    images,
    epochs=20,
    batch_size=4,
    validation_split=0.2
)

# Create model folder
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# Save model
model.save(MODEL_DIR / "cnn_model.keras")

# Save training history
with open(MODEL_DIR / "cnn_history.json", "w") as file:
    json.dump(history.history, file)

print("CNN Training Completed!")
print("CNN Model Saved Successfully!")
