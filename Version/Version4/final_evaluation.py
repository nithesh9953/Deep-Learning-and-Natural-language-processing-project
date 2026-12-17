
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf
import numpy as np
import json
import csv
import gc
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET = BASE_DIR / "processed_dataset"

OUTPUT = BASE_DIR / "static" / "final_evaluation"

OUTPUT.mkdir(parents=True, exist_ok=True)

COMMON_SIZE = 64
BATCH_SIZE = 4
TARGET = 90.0

plt.style.use("dark_background")


# ==========================================
# 2. MODEL CONFIGURATIONS
# ==========================================

MODEL_INFO = {

    "ANN": {
        "folder": "ANN",
        "file": "ann_model.keras",
        "size": 64,
        "color": "#f472b6"
    },

    "CNN": {
        "folder": "CNN",
        "file": "cnn_model.keras",
        "size": 64,
        "color": "#34d399"
    },

    "RNN": {
        "folder": "RNN",
        "file": "rnn_model.keras",
        "size": 128,
        "color": "#fbbf24"
    },

    "ResNet50": {
        "folder": "ResNet",
        "file": "resnet_model.keras",
        "size": 128,
        "color": "#22d3ee"
    },

    "ConvNeXtTiny": {
        "folder": "ConvNeXt",
        "file": "convnext_model.keras",
        "size": 128,
        "color": "#c084fc"
    },

    "EfficientNetB0": {
        "folder": "EfficientNet",
        "file": "efficientnet_model.keras",
        "size": 128,
        "color": "#fb923c"
    }

}


# ==========================================
# 3. CHECK TRAINED MODEL FILES
# ==========================================

for name, info in MODEL_INFO.items():

    model_path = (
        BASE_DIR
        / info["folder"]
        / "models"
        / info["file"]
    )

    if not model_path.is_file():

        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

print("All six trained models found!")


# ==========================================
# 4. LOAD DATASET
# ==========================================

def get_files(split):

    folder = DATASET / split

    files = [
        str(file)
        for file in sorted(folder.rglob("*"))
        if file.is_file()
        and file.suffix.lower() in [
            ".jpg", ".jpeg", ".png", ".bmp"
        ]
    ]

    if not files:

        raise FileNotFoundError(
            f"No images found in {folder}"
        )

    return files


validation_files = get_files("validation")

test_files = get_files("test")

print("=" * 60)
print("FINAL SIX MODEL EVALUATION")
print("=" * 60)

print("Dataset: Bercak Daun")
print("Device: CPU")
print("Validation images:", len(validation_files))
print("Test images:", len(test_files))


# ==========================================
# 5. IMAGE PREPROCESSING
# ==========================================

def create_dataset(files, size):

    dataset = tf.data.Dataset.from_tensor_slices(
        files
    )

    def read_image(filename):

        image = tf.io.read_file(filename)

        image = tf.io.decode_image(
            image,
            channels=3,
            expand_animations=False
        )

        image.set_shape([None, None, 3])

        image = tf.cast(
            image,
            tf.float32
        ) / 255.0

        model_input = tf.image.resize(
            image,
            (size, size)
        )

        reference = tf.image.resize(
            image,
            (COMMON_SIZE, COMMON_SIZE)
        )

        return model_input, reference

    dataset = dataset.map(
        read_image,
        num_parallel_calls=1
    )

    dataset = dataset.batch(BATCH_SIZE)

    return dataset.prefetch(1)


# ==========================================
# 6. CALCULATE RECONSTRUCTION ERRORS
# ==========================================

def calculate_errors(model, dataset, size):

    mse_errors = []
    mae_errors = []

    for images, references in dataset:

        # Support flattened ANN input

        if len(model.input_shape) == 2:

            model_inputs = tf.reshape(
                images,
                (tf.shape(images)[0], -1)
            )

        else:

            model_inputs = images

        predictions = model(
            model_inputs,
            training=False
        )

        # Convert flattened output to image

        if len(predictions.shape) == 2:

            predictions = tf.reshape(
                predictions,
                (-1, size, size, 3)
            )

        predictions = tf.image.resize(
            predictions,
            (COMMON_SIZE, COMMON_SIZE)
        )

        predictions = tf.cast(
            predictions,
            tf.float32
        )

        difference = references - predictions

        mse = tf.reduce_mean(
            tf.square(difference),
            axis=[1, 2, 3]
        )

        mae = tf.reduce_mean(
            tf.abs(difference),
            axis=[1, 2, 3]
        )

        mse_errors.extend(
            mse.numpy().tolist()
        )

        mae_errors.extend(
            mae.numpy().tolist()
        )

    mse_errors = np.array(mse_errors)
    mae_errors = np.array(mae_errors)

    if not np.all(np.isfinite(mse_errors)):

        raise ValueError("Invalid MSE values")

    if not np.all(np.isfinite(mae_errors)):

        raise ValueError("Invalid MAE values")

    return mse_errors, mae_errors


# ==========================================
# 7. EVALUATE ALL SIX MODELS
# ==========================================

results = {}

for name, info in MODEL_INFO.items():

    print("\n" + "=" * 60)
    print("Evaluating:", name)

    model_path = (
        BASE_DIR
        / info["folder"]
        / "models"
        / info["file"]
    )

    model = tf.keras.models.load_model(
        str(model_path),
        compile=False
    )

    size = info["size"]

    validation_data = create_dataset(
        validation_files,
        size
    )

    testing_data = create_dataset(
        test_files,
        size
    )

    # Validation reconstruction errors

    val_mse, val_mae = calculate_errors(
        model,
        validation_data,
        size
    )

    # Calculate threshold from validation data

    threshold = float(
        np.percentile(val_mse, 95)
    )

    # Calculate testing errors

    test_mse, test_mae = calculate_errors(
        model,
        testing_data,
        size
    )

    accepted = int(
        np.sum(test_mse <= threshold)
    )

    total = len(test_mse)

    rejected = total - accepted

    acceptance_rate = float(
        accepted / total * 100
    )

    results[name] = {

        "model": name,

        "input_size": size,

        "evaluation_size": COMMON_SIZE,

        "parameters": int(
            model.count_params()
        ),

        "validation_mse": float(
            np.mean(val_mse)
        ),

        "test_mse": float(
            np.mean(test_mse)
        ),

        "test_mae": float(
            np.mean(test_mae)
        ),

        "threshold": threshold,

        "total_test_images": total,

        "accepted_images": accepted,

        "rejected_images": rejected,

        "acceptance_rate": acceptance_rate,

        "target_achieved": (
            acceptance_rate >= TARGET
        ),

        "evaluation_status": (
            "Preliminary - earlier training split"
            if name in ["ANN", "CNN"]
            else "Current dataset test split"
        )

    }

    print(
        "Test MSE:",
        round(results[name]["test_mse"], 6)
    )

    print(
        "Test MAE:",
        round(results[name]["test_mae"], 6)
    )

    print("Accepted Images:", accepted)
    print("Rejected Images:", rejected)

    print(
        "Acceptance Rate:",
        round(acceptance_rate, 2),
        "%"
    )

    # Release CPU memory

    del model
    del validation_data
    del testing_data

    tf.keras.backend.clear_session()

    gc.collect()


# ==========================================
# 8. SELECT BEST COMPARABLE MODEL
# ==========================================

comparable_models = [

    "RNN",
    "ResNet50",
    "ConvNeXtTiny",
    "EfficientNetB0"

]

selected_model = min(

    comparable_models,

    key=lambda name:
        results[name]["validation_mse"]

)

lowest_test_mse = min(

    comparable_models,

    key=lambda name:
        results[name]["test_mse"]

)

lowest_test_mae = min(

    comparable_models,

    key=lambda name:
        results[name]["test_mae"]

)

highest_acceptance = max(

    comparable_models,

    key=lambda name:
        results[name]["acceptance_rate"]

)

smallest_model = min(

    results,

    key=lambda name:
        results[name]["parameters"]

)


# ==========================================
# 9. SAVE JSON RESULTS
# ==========================================

final_report = {

    "dataset": "Bercak Daun",

    "total_models": len(results),

    "evaluation_resolution": COMMON_SIZE,

    "acceptance_target": TARGET,

    "models": results,

    "advanced_model_selected_by_validation":
        selected_model,

    "advanced_model_lowest_test_mse":
        lowest_test_mse,

    "advanced_model_lowest_test_mae":
        lowest_test_mae,

    "advanced_model_highest_acceptance":
        highest_acceptance,

    "smallest_model":
        smallest_model,

    "limitations": [

        "ANN and CNN used an earlier training dataset.",

        "ANN and CNN test independence is not verified.",

        "The dataset contains only Corn Gray Spot images.",

        "Acceptance rate is not classification accuracy.",

        "Near-duplicate image independence is not verified.",

        "All reconstruction outputs are evaluated at 64 x 64 resolution."

    ]

}

with open(
    OUTPUT / "final_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        final_report,
        file,
        indent=4
    )


# ==========================================
# 10. SAVE CSV REPORT
# ==========================================

with open(
    OUTPUT / "final_report.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(
            next(iter(results.values())).keys()
        )
    )

    writer.writeheader()

    writer.writerows(results.values())


# ==========================================
# 11. CREATE COMPARISON GRAPHS
# ==========================================

def create_graph(
        metric,
        title,
        ylabel,
        filename,
        percentage=False
):

    names = list(results.keys())

    labels = [

        name + "*"

        if name in ["ANN", "CNN"]

        else name

        for name in names

    ]

    values = [
        results[name][metric]
        for name in names
    ]

    colors = [
        MODEL_INFO[name]["color"]
        for name in names
    ]

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    bars = ax.bar(
        labels,
        values,
        color=colors,
        width=0.55
    )

    for bar, value in zip(bars, values):

        if percentage:

            label = f"{value:.2f}%"

        elif metric == "parameters":

            label = f"{value / 1000000:.2f}M"

        elif metric == "rejected_images":

            label = str(value)

        else:

            label = f"{value:.6f}"

        ax.annotate(

            label,

            xy=(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height()
            ),

            xytext=(0, 5),

            textcoords="offset points",

            ha="center"

        )

    ax.set_title(title)

    ax.set_ylabel(ylabel)

    ax.grid(
        axis="y",
        alpha=0.2
    )

    if percentage:

        ax.set_ylim(0, 110)

        ax.axhline(
            TARGET,
            color="#ffffff",
            linestyle="--",
            label="90% Acceptance Target"
        )

        ax.legend()

    else:

        ax.set_ylim(
            0,
            max(max(values) * 1.25, 0.000001)
        )

    fig.text(
        0.5,
        0.02,
        "* ANN and CNN: preliminary evaluation",
        ha="center"
    )

    fig.tight_layout(
        rect=[0, 0.05, 1, 1]
    )

    fig.savefig(
        OUTPUT / filename,
        dpi=150
    )

    plt.close(fig)


# ==========================================
# 12. GENERATE SIX GRAPHS
# ==========================================

create_graph(
    "test_mse",
    "Six Model Reconstruction Loss",
    "Mean Squared Error",
    "final_mse.png"
)

create_graph(
    "test_mae",
    "Six Model Mean Absolute Error",
    "Mean Absolute Error",
    "final_mae.png"
)

create_graph(
    "acceptance_rate",
    "Six Model Acceptance Rate",
    "Acceptance Rate (%)",
    "final_acceptance.png",
    percentage=True
)

create_graph(
    "validation_mse",
    "Validation Loss Comparison",
    "Validation MSE",
    "final_validation.png"
)

create_graph(
    "parameters",
    "Model Parameter Comparison",
    "Total Parameters",
    "final_parameters.png"
)

create_graph(
    "rejected_images",
    "Rejected Image Comparison",
    "Rejected Images",
    "final_rejected.png"
)


# ==========================================
# 13. DISPLAY FINAL RESULTS
# ==========================================

print("\n" + "=" * 75)

print("FINAL SIX MODEL EVALUATION REPORT")

print("=" * 75)

print(
    f"{'Model':<20}"
    f"{'MSE':<15}"
    f"{'MAE':<15}"
    f"{'Acceptance':<15}"
)

print("-" * 75)

for name, data in results.items():

    print(
        f"{name:<20}"
        f"{data['test_mse']:<15.6f}"
        f"{data['test_mae']:<15.6f}"
        f"{data['acceptance_rate']:.2f}%"
    )

print("=" * 75)

print("Selected Model:", selected_model)

print("Lowest Test MSE:", lowest_test_mse)

print("Lowest Test MAE:", lowest_test_mae)

print("Highest Acceptance:", highest_acceptance)

print("Smallest Model:", smallest_model)

print("\nEvaluation completed successfully!")

print("Results saved in:", OUTPUT)

print("=" * 75)
