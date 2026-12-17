
import os

# Use CPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf
import numpy as np
import json
from pathlib import Path

from tensorflow.keras import layers, models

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
RNN_UNITS = 128

tf.keras.utils.set_random_seed(42)

print("=" * 60)
print("RNN CORN LEAF MODEL")
print("=" * 60)

print("Training Device: CPU")
print("Dataset Location:", DATASET)


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_dataset(split, shuffle=False):

    path = DATASET / split

    if not path.is_dir():

        raise FileNotFoundError(
            f"Dataset folder missing: {path}"
        )

    files = [

        str(file)

        for file in sorted(path.rglob("*"))

        if file.is_file()

        and file.suffix.lower() in [
            ".jpg", ".jpeg", ".png", ".bmp"
        ]

    ]

    print(f"\nLoading {split} dataset")

    print("Images found:", len(files))

    if not files:

        raise ValueError(
            f"No images found in {path}"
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
# 3. TRAIN VALIDATION AND TEST DATA
# ==========================================

train_data = load_dataset(
    "train",
    shuffle=True
)

val_data = load_dataset("validation")

test_data = load_dataset("test")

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
        0.0,
        1.0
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

# Limit memory consumption

train_data = train_data.prefetch(1)

val_data = val_data.prefetch(1)

test_data = test_data.prefetch(1)


# ==========================================
# 5. BUILD RNN AUTOENCODER
# ==========================================

inputs = layers.Input(

    shape=(IMG_SIZE, IMG_SIZE, 3),

    name="Input_Image"

)

# Convert image into sequential pixel rows

x = layers.Reshape(

    (IMG_SIZE, IMG_SIZE * 3),

    name="Image_To_Sequence"

)(inputs)


# ==========================================
# 6. RNN ENCODER
# ==========================================

encoded = layers.SimpleRNN(

    RNN_UNITS,

    activation="tanh",

    return_sequences=False,

    name="RNN_Encoder"

)(x)


# ==========================================
# 7. RNN DECODER
# ==========================================

x = layers.RepeatVector(

    IMG_SIZE,

    name="Repeat_Encoded_Vector"

)(encoded)

x = layers.SimpleRNN(

    RNN_UNITS,

    activation="tanh",

    return_sequences=True,

    name="RNN_Decoder"

)(x)

x = layers.Dense(

    IMG_SIZE * 3,

    activation="sigmoid",

    name="Pixel_Reconstruction"

)(x)


# Convert sequence back into image

outputs = layers.Reshape(

    (IMG_SIZE, IMG_SIZE, 3),

    name="Reconstructed_Image"

)(x)

model = models.Model(

    inputs=inputs,

    outputs=outputs,

    name="RNN_Autoencoder"

)


# ==========================================
# 8. COMPILE MODEL
# ==========================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(

        learning_rate=0.0001,

        clipnorm=1.0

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
# 9. TRAINING CALLBACKS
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
            MODEL_DIR / "rnn_model.keras"
        ),

        monitor="val_loss",

        save_best_only=True

    ),

    tf.keras.callbacks.CSVLogger(

        str(
            MODEL_DIR / "rnn_training_log.csv"
        )

    ),

    tf.keras.callbacks.TerminateOnNaN()

]


# ==========================================
# 10. TRAIN RNN MODEL
# ==========================================

print("\nStarting RNN training...")

history = model.fit(

    train_data,

    validation_data=val_data,

    epochs=EPOCHS,

    callbacks=callbacks

)

print("\nTraining completed!")

if not np.all(
    np.isfinite(history.history["loss"])
):

    raise ValueError(
        "Training produced invalid loss values."
    )


# ==========================================
# 11. LOAD BEST MODEL
# ==========================================

model = tf.keras.models.load_model(

    str(MODEL_DIR / "rnn_model.keras")

)


# ==========================================
# 12. TEST MODEL
# ==========================================

print("\nEvaluating RNN test dataset...")

test_loss, test_mae = model.evaluate(

    test_data,

    verbose=1

)


# ==========================================
# 13. RECONSTRUCTION ERRORS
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

    errors = np.array(errors)

    if not np.all(np.isfinite(errors)):

        raise ValueError(
            "Invalid reconstruction errors."
        )

    return errors


# Calculate threshold using validation data

validation_errors = calculate_errors(
    val_data
)

threshold = float(

    np.percentile(
        validation_errors,
        95
    )

)


# Evaluate held-out test images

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
# 14. SAVE MODEL RESULTS
# ==========================================

results = {

    "model": "RNN",

    "image_size": IMG_SIZE,

    "epochs": len(
        history.history["loss"]
    ),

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

    "rejected_images":
        total_test_images - accepted_images,

    "acceptance_rate": acceptance_rate

}

with open(

    MODEL_DIR / "rnn_results.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        results,
        file,
        indent=4
    )


# ==========================================
# 15. SAVE TRAINING HISTORY
# ==========================================

training_history = {

    key: [
        float(value)
        for value in values
    ]

    for key, values
    in history.history.items()

}

with open(

    MODEL_DIR / "rnn_history.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        training_history,

        file,

        indent=4

    )


# ==========================================
# 16. TRAINING PERFORMANCE GRAPH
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

    color="#fbbf24",

    linewidth=2,

    label="Training Loss"

)

plt.plot(

    epochs,

    history.history["val_loss"],

    color="#22d3ee",

    linewidth=2,

    label="Validation Loss"

)

plt.title("RNN Training Performance")

plt.xlabel("Epoch")

plt.ylabel("Reconstruction Loss (MSE)")

plt.legend()

plt.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(

    MODEL_DIR / "rnn_training.png",

    dpi=150

)

plt.close()


# ==========================================
# 17. RECONSTRUCTION ERROR GRAPH
# ==========================================

plt.figure(figsize=(10, 5))

plt.hist(

    test_errors,

    bins=20,

    color="#fbbf24",

    edgecolor="white"

)

plt.axvline(

    threshold,

    color="#ef4444",

    linestyle="--",

    label="Validation Threshold"

)

plt.title("RNN Reconstruction Errors")

plt.xlabel("Reconstruction Error")

plt.ylabel("Number of Images")

plt.legend()

plt.tight_layout()

plt.savefig(

    MODEL_DIR / "rnn_errors.png",

    dpi=150

)

plt.close()


# ==========================================
# 18. FINAL TRAINING RESULTS
# ==========================================

print("\n" + "=" * 60)

print("RNN TRAINING COMPLETED")

print("=" * 60)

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

    "Rejected Images:",

    total_test_images - accepted_images

)

print(

    "Test Acceptance Rate:",

    round(acceptance_rate, 2),

    "%"

)

if acceptance_rate >= 90:

    print("90% ACCEPTANCE TARGET ACHIEVED")

else:

    print("ACCEPTANCE RATE BELOW TARGET")

print("\nModel saved successfully!")

print("Saved Location:", MODEL_DIR)

print("=" * 60)
