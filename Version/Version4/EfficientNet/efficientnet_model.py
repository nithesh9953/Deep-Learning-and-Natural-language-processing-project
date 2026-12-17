
import os

# Use CPU only
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf
import numpy as np
import json
from pathlib import Path

from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

PROJECT_DIR = BASE_DIR.parent

DATASET = PROJECT_DIR / "processed_dataset"

MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 128
BATCH_SIZE = 4
EPOCHS = 30

tf.keras.utils.set_random_seed(42)

print("=" * 50)
print("EFFICIENTNETB0 CORN LEAF MODEL")
print("=" * 50)

print("Training device: CPU")
print("Dataset location:", DATASET)


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_dataset(split, shuffle=False):

    path = DATASET / split

    print("\nLoading dataset:", split)
    print("Folder:", path)

    if not path.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {path}"
        )

    files = [
        str(file)
        for file in sorted(path.rglob("*"))
        if file.is_file()
        and file.suffix.lower() in [
            ".jpg", ".jpeg", ".png", ".bmp"
        ]
    ]

    print("Images found:", len(files))

    if not files:
        raise ValueError(
            f"No images found inside {path}"
        )

    dataset = tf.data.Dataset.from_tensor_slices(
        files
    )

    if shuffle:

        dataset = dataset.shuffle(
            len(files),
            seed=42,
            reshuffle_each_iteration=True
        )

    def read_image(filename):

        image = tf.io.read_file(filename)

        image = tf.io.decode_image(
            image,
            channels=3,
            expand_animations=False
        )

        image.set_shape([None, None, 3])

        image = tf.image.resize(
            image,
            (IMG_SIZE, IMG_SIZE)
        )

        image = tf.cast(
            image,
            tf.float32
        ) / 255.0

        return image

    dataset = dataset.map(
        read_image,
        num_parallel_calls=1
    )

    return dataset.batch(BATCH_SIZE)


# ==========================================
# 3. LOAD DATASET SPLITS
# ==========================================

train_data = load_dataset(
    "train",
    shuffle=True
)

val_data = load_dataset(
    "validation"
)

test_data = load_dataset(
    "test"
)

print("\nAll datasets loaded successfully!")


# ==========================================
# 4. DATA AUGMENTATION
# ==========================================

augmentation = models.Sequential([

    layers.RandomFlip("horizontal"),

    layers.RandomRotation(0.1),

    layers.RandomZoom(0.1),

    layers.RandomContrast(0.1)

], name="Data_Augmentation")


def augment_images(images):

    images = augmentation(
        images,
        training=True
    )

    images = tf.clip_by_value(
        images,
        0.0, 1.0
    )

    return images, images


train_data = train_data.map(
    augment_images,
    num_parallel_calls=1
)

val_data = val_data.map(
    lambda x: (x, x)
)

test_data = test_data.map(
    lambda x: (x, x)
)

# CPU-friendly memory settings

train_data = train_data.prefetch(1)

val_data = val_data.prefetch(1)

test_data = test_data.prefetch(1)


# ==========================================
# 5. EFFICIENTNETB0 ENCODER
# ==========================================

encoder = EfficientNetB0(

    weights=None,

    include_top=False,

    input_shape=(
        IMG_SIZE,
        IMG_SIZE,
        3
    )
)

encoder.trainable = True

inputs = layers.Input(
    shape=(IMG_SIZE, IMG_SIZE, 3)
)

# EfficientNet expects pixel values 0-255
# Our dataset contains values 0-1

x = layers.Rescaling(255.0)(inputs)

x = encoder(x)


# ==========================================
# 6. IMAGE DECODER
# ==========================================

x = layers.Conv2D(
    128,
    1,
    activation="relu"
)(x)

for filters in [128, 64, 32, 16, 8]:

    x = layers.UpSampling2D(
        size=(2, 2)
    )(x)

    x = layers.Conv2D(
        filters,
        kernel_size=3,
        activation="relu",
        padding="same"
    )(x)

outputs = layers.Conv2D(

    3,

    kernel_size=3,

    activation="sigmoid",

    padding="same"

)(x)

model = models.Model(

    inputs=inputs,

    outputs=outputs,

    name="EfficientNetB0_Autoencoder"
)


# ==========================================
# 7. COMPILE MODEL
# ==========================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),

    loss="mse",

    metrics=[

        tf.keras.metrics.MeanAbsoluteError(
            name="mae"
        )

    ],

    jit_compile=False
)

model.summary()


# ==========================================
# 8. TRAINING CALLBACKS
# ==========================================

callbacks = [

    tf.keras.callbacks.EarlyStopping(

        monitor="val_loss",

        patience=7,

        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=3,

        min_lr=0.000001
    ),

    tf.keras.callbacks.ModelCheckpoint(

        filepath=str(
            MODEL_DIR / "efficientnet_model.keras"
        ),

        monitor="val_loss",

        save_best_only=True
    ),

    tf.keras.callbacks.CSVLogger(

        str(
            MODEL_DIR / "efficientnet_training_log.csv"
        )
    )

]


# ==========================================
# 9. TRAIN EFFICIENTNETB0
# ==========================================

print("\nStarting EfficientNetB0 training...")

history = model.fit(

    train_data,

    validation_data=val_data,

    epochs=EPOCHS,

    callbacks=callbacks
)

print("\nTraining completed!")


# ==========================================
# 10. LOAD BEST TRAINED MODEL
# ==========================================

model = tf.keras.models.load_model(

    str(
        MODEL_DIR / "efficientnet_model.keras"
    )

)


# ==========================================
# 11. TEST MODEL
# ==========================================

print("\nEvaluating test dataset...")

test_loss, test_mae = model.evaluate(

    test_data,

    verbose=1
)


# ==========================================
# 12. CALCULATE RECONSTRUCTION ERRORS
# ==========================================

def calculate_errors(dataset):

    errors = []

    for images, targets in dataset:

        predictions = model(
            images,
            training=False
        )

        mse = tf.reduce_mean(

            tf.square(
                targets - predictions
            ),

            axis=[1, 2, 3]
        )

        errors.extend(
            mse.numpy().tolist()
        )

    return np.array(errors)


# Calculate validation errors

validation_errors = calculate_errors(
    val_data
)

# Determine threshold using validation only

threshold = float(

    np.percentile(
        validation_errors,
        95
    )
)

# Evaluate held-out testing images

test_errors = calculate_errors(
    test_data
)

accepted_images = int(

    np.sum(
        test_errors <= threshold
    )

)

total_test_images = len(test_errors)

acceptance_rate = float(

    accepted_images / total_test_images * 100

)


# ==========================================
# 13. SAVE PERFORMANCE RESULTS
# ==========================================

results = {

    "model": "EfficientNetB0",

    "image_size": IMG_SIZE,

    "epochs": len(history.history["loss"]),

    "training_loss": float(
        history.history["loss"][-1]
    ),

    "validation_loss": float(
        history.history["val_loss"][-1]
    ),

    "best_validation_loss": float(
        min(history.history["val_loss"])
    ),

    "test_loss": float(test_loss),

    "test_mae": float(test_mae),

    "threshold": threshold,

    "total_test_images": total_test_images,

    "accepted_images": accepted_images,

    "acceptance_rate": acceptance_rate

}

with open(

    MODEL_DIR / "efficientnet_results.json",

    "w"

) as file:

    json.dump(
        results,
        file,
        indent=4
    )


# ==========================================
# 14. SAVE TRAINING HISTORY
# ==========================================

training_history = {

    key: [float(value) for value in values]

    for key, values in history.history.items()

}

with open(

    MODEL_DIR / "efficientnet_history.json",

    "w"

) as file:

    json.dump(
        training_history,
        file,
        indent=4
    )


# ==========================================
# 15. TRAINING PERFORMANCE GRAPH
# ==========================================

plt.style.use("dark_background")

epochs = range(

    1,

    len(history.history["loss"]) + 1

)

plt.figure(figsize=(10, 5))

plt.plot(

    epochs,

    history.history["loss"],

    color="#34d399",

    label="Training Loss"
)

plt.plot(

    epochs,

    history.history["val_loss"],

    color="#22d3ee",

    label="Validation Loss"
)

plt.title("EfficientNetB0 Training Performance")

plt.xlabel("Epoch")

plt.ylabel("Reconstruction Loss (MSE)")

plt.legend()

plt.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(

    MODEL_DIR / "efficientnet_training.png",

    dpi=150
)

plt.close()


# ==========================================
# 16. RECONSTRUCTION ERROR GRAPH
# ==========================================

plt.figure(figsize=(10, 5))

plt.hist(

    test_errors,

    bins=20,

    color="#34d399",

    edgecolor="white"
)

plt.axvline(

    threshold,

    color="#ef4444",

    linestyle="--",

    label="Validation Threshold"
)

plt.title(
    "EfficientNetB0 Reconstruction Errors"
)

plt.xlabel("Reconstruction Error")

plt.ylabel("Number of Images")

plt.legend()

plt.tight_layout()

plt.savefig(

    MODEL_DIR / "efficientnet_errors.png",

    dpi=150
)

plt.close()


# ==========================================
# 17. FINAL RESULTS
# ==========================================

print("\n" + "=" * 50)

print("EFFICIENTNETB0 TRAINING COMPLETED")

print("=" * 50)

print(
    "Training Loss:",
    round(results["training_loss"], 6)
)

print(
    "Validation Loss:",
    round(results["validation_loss"], 6)
)

print(
    "Best Validation Loss:",
    round(results["best_validation_loss"], 6)
)

print(
    "Test Loss:",
    round(test_loss, 6)
)

print(
    "Test MAE:",
    round(test_mae, 6)
)

print(
    "Reconstruction Threshold:",
    round(threshold, 6)
)

print(
    "Total Test Images:",
    total_test_images
)

print(
    "Accepted Images:",
    accepted_images
)

print(
    "Test Acceptance Rate:",
    round(acceptance_rate, 2),
    "%"
)

print("\nModel saved successfully!")

print("Saved location:", MODEL_DIR)

print("=" * 50)
