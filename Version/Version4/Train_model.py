
import tensorflow as tf
from tensorflow.keras import layers, models
from load_data import images
import os

model = models.Sequential([

    layers.Input(shape=(128, 128, 3)),

    # Encoder
    layers.Conv2D(32, 3, activation="relu", padding="same"),
    layers.MaxPooling2D(2),

    layers.Conv2D(64, 3, activation="relu", padding="same"),
    layers.MaxPooling2D(2),

    # Decoder
    layers.Conv2D(64, 3, activation="relu", padding="same"),
    layers.UpSampling2D(2),

    layers.Conv2D(32, 3, activation="relu", padding="same"),
    layers.UpSampling2D(2),

    layers.Conv2D(3, 3, activation="sigmoid", padding="same")
])

model.compile(
    optimizer="adam",
    loss="mse"
)

model.summary()

model.fit(
    images,
    images,
    epochs=10,
    batch_size=4,
    validation_split=0.2
)

os.makedirs("models", exist_ok=True)

model.save("models/corn_model.keras")

print("Training completed successfully!")
print("Model saved successfully!")
