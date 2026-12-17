
from flask import Flask, render_template, request
from flask import send_from_directory
from pathlib import Path

import numpy as np
import json
import io
import base64

from PIL import Image

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Import separate model files
from Perceptron.And_perceptron import predict_and
from Perceptron.Or_perceptron import predict_or
from MLp.xor_mlp import predict_xor

from Disease_Explore import generate_eda


app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

BASE_DIR = Path(__file__).resolve().parent

DATASET_FOLDER = BASE_DIR / "dataset" / "Corn_Gray_Spot"

ANN_MODEL = BASE_DIR / "ANN/models/ann_model.keras"
CNN_MODEL = BASE_DIR / "CNN/models/cnn_model.keras"

ANN_HISTORY = BASE_DIR / "ANN/models/ann_history.json"
CNN_HISTORY = BASE_DIR / "CNN/models/cnn_history.json"

plt.style.use("dark_background")


# ==========================================
# HOME DASHBOARD
# ==========================================

@app.route("/")
def home():
    return render_template("index.html")


# ==========================================
# PERCEPTRON AND GATE
# ==========================================

@app.route("/and", methods=["GET", "POST"])
def and_gate():

    result = None

    if request.method == "POST":

        a = int(request.form["x1"])
        b = int(request.form["x2"])

        result = predict_and(a, b)

    return render_template(
        "gate.html",
        gate="AND",
        result=result,
        truth_table=[
            [0, 0, 0],
            [0, 1, 0],
            [1, 0, 0],
            [1, 1, 1]
        ]
    )


# ==========================================
# PERCEPTRON OR GATE
# ==========================================

@app.route("/or", methods=["GET", "POST"])
def or_gate():

    result = None

    if request.method == "POST":

        a = int(request.form["x1"])
        b = int(request.form["x2"])

        result = predict_or(a, b)

    return render_template(
        "gate.html",
        gate="OR",
        result=result,
        truth_table=[
            [0, 0, 0],
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 1]
        ]
    )


# ==========================================
# MLP XOR GATE
# ==========================================

@app.route("/mlp", methods=["GET", "POST"])
def mlp_gate():

    result = None

    if request.method == "POST":

        a = int(request.form["x1"])
        b = int(request.form["x2"])

        result = predict_xor(a, b)

    return render_template(
        "gate.html",
        gate="XOR",
        result=result,
        truth_table=[
            [0, 0, 0],
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0]
        ]
    )


# ==========================================
# LOAD DATASET
# ==========================================

@app.route("/dataset")
def dataset():

    if not DATASET_FOLDER.is_dir():
        return "Dataset folder not found!", 404

    images = sorted([
        file.name
        for file in DATASET_FOLDER.iterdir()
        if file.is_file()
        and file.suffix.lower() in [
            ".jpg", ".jpeg", ".png"
        ]
    ])

    return render_template(
        "dataset.html",
        images=images,
        total=len(images)
    )


@app.route("/dataset_image/<filename>")
def dataset_image(filename):

    return send_from_directory(
        str(DATASET_FOLDER),
        filename
    )


# ==========================================
# EDA ANALYSIS
# ==========================================

@app.route("/eda")
def eda():

    if not DATASET_FOLDER.is_dir():
        return "Dataset folder not found!", 404

    try:
        total, original, augmented = generate_eda()

    except (ValueError, OSError) as error:
        return str(error), 400

    return render_template(
        "eda.html",
        total=total,
        original=original,
        augmented=augmented
    )


# ==========================================
# COMMON IMAGE FUNCTIONS
# ==========================================

def encode_image(array):

    image = Image.fromarray(
        (np.clip(array, 0, 1) * 255).astype("uint8")
    )

    buffer = io.BytesIO()

    image.save(buffer, format="PNG")

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


def prepare_image(file):

    with Image.open(file.stream) as image:

        image = image.convert("RGB")

        image = image.resize((64, 64))

        return np.array(
            image,
            dtype=np.float32
        ) / 255.0


def encode_chart(fig):

    buffer = io.BytesIO()

    fig.savefig(
        buffer,
        format="png",
        bbox_inches="tight"
    )

    plt.close(fig)

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


def read_history(path):

    with open(path, "r") as file:
        return json.load(file)


# ==========================================
# TRAINING LOSS GRAPH
# ==========================================

def training_chart(history, name, color):

    fig, ax = plt.subplots(figsize=(9, 4))

    epochs = range(
        1,
        len(history["loss"]) + 1
    )

    ax.plot(
        epochs,
        history["loss"],
        color=color,
        label="Training Loss"
    )

    ax.plot(
        epochs,
        history["val_loss"],
        color="#22d3ee",
        label="Validation Loss"
    )

    ax.set_title(name + " Training Performance")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")

    ax.legend()
    ax.grid(alpha=0.2)

    return encode_chart(fig)


# ==========================================
# COMMON ANN AND CNN PROCESSING
# ==========================================

def run_model_page(
        model_path,
        history_path,
        template,
        name,
        color
):

    if not model_path.exists():

        return (
            "Please train the " + name +
            " model first!"
        ), 404

    chart = None

    if history_path.exists():

        history = read_history(history_path)

        chart = training_chart(
            history,
            name,
            color
        )

    context = {
        "chart": chart
    }

    if request.method == "POST":

        file = request.files.get("file")

        if not file or not file.filename:

            context["message"] = (
                "Please select an image."
            )

            return render_template(
                template,
                **context
            )

        try:
            image = prepare_image(file)

        except (OSError, ValueError):

            context["message"] = (
                "Please upload a valid image."
            )

            return render_template(
                template,
                **context
            )

        from tensorflow.keras.models import load_model

        model = load_model(
            model_path,
            compile=False
        )

        result = model.predict(
            np.expand_dims(image, axis=0),
            verbose=0
        )[0]

        error = float(
            np.mean((image - result) ** 2)
        )

        context.update({

            "original": encode_image(image),

            "reconstructed": encode_image(result),

            "error": round(error, 6)

        })

    return render_template(
        template,
        **context
    )


# ==========================================
# ANN MODEL
# ==========================================

@app.route("/ann", methods=["GET", "POST"])
def ann():

    return run_model_page(
        ANN_MODEL,
        ANN_HISTORY,
        "ann.html",
        "ANN",
        "#f472b6"
    )


# ==========================================
# CNN MODEL
# ==========================================

@app.route("/cnn", methods=["GET", "POST"])
def cnn():

    return run_model_page(
        CNN_MODEL,
        CNN_HISTORY,
        "cnn.html",
        "CNN",
        "#34d399"
    )


# ==========================================
# MODEL COMPARISON
# ==========================================

@app.route("/testing", methods=["GET", "POST"])
def testing():

    required_files = [
        ANN_MODEL,
        CNN_MODEL,
        ANN_HISTORY,
        CNN_HISTORY
    ]

    if not all(
        path.exists()
        for path in required_files
    ):

        return "Please train ANN and CNN first!", 404

    ann_history = read_history(ANN_HISTORY)

    cnn_history = read_history(CNN_HISTORY)

    ann_loss = ann_history["loss"][-1]

    cnn_loss = cnn_history["loss"][-1]

    ann_val = ann_history["val_loss"][-1]

    cnn_val = cnn_history["val_loss"][-1]

    if ann_val < cnn_val:

        best_model = "ANN"

    elif cnn_val < ann_val:

        best_model = "CNN"

    else:

        best_model = "Both Models Equal"

    # Create comparison graphs

    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 5)
    )

    ann_epochs = range(
        1,
        len(ann_history["loss"]) + 1
    )

    cnn_epochs = range(
        1,
        len(cnn_history["loss"]) + 1
    )

    # Training Loss

    axes[0].plot(
        ann_epochs,
        ann_history["loss"],
        color="#f472b6",
        label="ANN"
    )

    axes[0].plot(
        cnn_epochs,
        cnn_history["loss"],
        color="#34d399",
        label="CNN"
    )

    axes[0].set_title("Training Loss")

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")

    axes[0].legend()
    axes[0].grid(alpha=0.2)

    # Validation Loss

    axes[1].plot(
        ann_epochs,
        ann_history["val_loss"],
        color="#c084fc",
        label="ANN"
    )

    axes[1].plot(
        cnn_epochs,
        cnn_history["val_loss"],
        color="#22d3ee",
        label="CNN"
    )

    axes[1].set_title("Validation Loss")

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE")

    axes[1].legend()
    axes[1].grid(alpha=0.2)

    # Final Validation Loss

    axes[2].bar(
        ["ANN", "CNN"],
        [ann_val, cnn_val],
        color=["#f472b6", "#34d399"]
    )

    axes[2].set_title("Final Validation Loss")

    axes[2].set_ylabel("MSE")

    fig.tight_layout()

    chart = encode_chart(fig)

    context = {

        "ann_loss": round(ann_loss, 6),

        "cnn_loss": round(cnn_loss, 6),

        "ann_val": round(ann_val, 6),

        "cnn_val": round(cnn_val, 6),

        "best_model": best_model,

        "chart": chart

    }

    # Compare uploaded image

    if request.method == "POST":

        file = request.files.get("file")

        if not file or not file.filename:

            context["message"] = (
                "Please select an image."
            )

            return render_template(
                "testing.html",
                **context
            )

        try:

            image = prepare_image(file)

        except (OSError, ValueError):

            context["message"] = (
                "Please upload a valid image."
            )

            return render_template(
                "testing.html",
                **context
            )

        from tensorflow.keras.models import load_model

        ann_model = load_model(
            ANN_MODEL,
            compile=False
        )

        cnn_model = load_model(
            CNN_MODEL,
            compile=False
        )

        input_image = np.expand_dims(
            image,
            axis=0
        )

        ann_result = ann_model.predict(
            input_image,
            verbose=0
        )[0]

        cnn_result = cnn_model.predict(
            input_image,
            verbose=0
        )[0]

        ann_error = float(
            np.mean((image - ann_result) ** 2)
        )

        cnn_error = float(
            np.mean((image - cnn_result) ** 2)
        )

        if ann_error < cnn_error:

            image_winner = "ANN"

        elif cnn_error < ann_error:

            image_winner = "CNN"

        else:

            image_winner = "Both Models Equal"

        context.update({

            "original": encode_image(image),

            "ann_image": encode_image(ann_result),

            "cnn_image": encode_image(cnn_result),

            "ann_error": round(ann_error, 6),

            "cnn_error": round(cnn_error, 6),

            "image_winner": image_winner

        })

    return render_template(
        "testing.html",
        **context
    )


# ==========================================
# ADVANCED DEEP LEARNING MODELS
# ==========================================

ADVANCED_MODELS = {

    "resnet": {

        "name": "ResNet50",

        "folder": "ResNet",

        "prefix": "resnet",

        "color": "#22d3ee",

        "description":
            "Residual Neural Network Autoencoder"

    },

    "convnext": {

        "name": "ConvNeXtTiny",

        "folder": "ConvNeXt",

        "prefix": "convnext",

        "color": "#c084fc",

        "description":
            "Modern Convolutional Neural Network Autoencoder"

    },

    "efficientnet": {

        "name": "EfficientNetB0",

        "folder": "EfficientNet",

        "prefix": "efficientnet",

        "color": "#34d399",

        "description":
            "Efficient Deep Learning Autoencoder"

    }

}


# ==========================================
# COMMON ADVANCED MODEL FUNCTION
# ==========================================

def advanced_model_page(model_key):

    import numpy as np
    import json

    from PIL import Image
    from tensorflow.keras.models import load_model

    info = ADVANCED_MODELS[model_key]

    folder = (
        BASE_DIR
        / info["folder"]
        / "models"
    )

    model_path = folder / (
        info["prefix"] + "_model.keras"
    )

    results_path = folder / (
        info["prefix"] + "_results.json"
    )

    # Check whether training is complete

    if not model_path.is_file():

        return (
            "Please train "
            + info["name"]
            + " first!"
        ), 404

    if not results_path.is_file():

        return (
            "Training results not found for "
            + info["name"]
        ), 404

    # Load saved training results

    with open(results_path, "r") as file:

        results = json.load(file)

    context = {

        "model_key": model_key,

        "model_name": info["name"],

        "description": info["description"],

        "color": info["color"],

        "results": results

    }

    # Process uploaded image

    if request.method == "POST":

        file = request.files.get("file")

        if not file or not file.filename:

            context["message"] = (
                "Please select an image."
            )

            return render_template(
                "advanced_model.html",
                **context
            )

        image_size = int(
            results["image_size"]
        )

        try:

            with Image.open(file.stream) as image:

                image = image.convert("RGB")

                image = image.resize(
                    (image_size, image_size),
                    Image.Resampling.BILINEAR
                )

                image = np.array(
                    image,
                    dtype=np.float32
                ) / 255.0

        except (OSError, ValueError):

            context["message"] = (
                "Please upload a valid image."
            )

            return render_template(
                "advanced_model.html",
                **context
            )

        # Load trained model

        model = load_model(
            str(model_path),
            compile=False
        )

        input_image = np.expand_dims(
            image,
            axis=0
        )

        prediction = model.predict(
            input_image,
            verbose=0
        )[0]

        # Calculate reconstruction error

        error = float(

            np.mean(
                (image - prediction) ** 2
            )

        )

        threshold = float(
            results["threshold"]
        )

        # One-class acceptance decision

        if error <= threshold:

            status = "Within Learned Image Pattern"

            status_color = "#34d399"

        else:

            status = "Outside Learned Image Pattern"

            status_color = "#fb923c"

        context.update({

            "original": encode_image(image),

            "reconstructed":
                encode_image(prediction),

            "error": error,

            "status": status,

            "status_color": status_color

        })

    return render_template(
        "advanced_model.html",
        **context
    )


# ==========================================
# RESNET50 ROUTE
# ==========================================

@app.route("/resnet", methods=["GET", "POST"])
def resnet():

    return advanced_model_page("resnet")


# ==========================================
# CONVNEXTTINY ROUTE
# ==========================================

@app.route("/convnext", methods=["GET", "POST"])
def convnext():

    return advanced_model_page("convnext")


# ==========================================
# EFFICIENTNETB0 ROUTE
# ==========================================

@app.route("/efficientnet", methods=["GET", "POST"])
def efficientnet():

    return advanced_model_page("efficientnet")


# ==========================================
# DISPLAY SAVED MODEL GRAPHS
# ==========================================

@app.route("/advanced_graph/<model_key>/<graph>")
def advanced_graph(model_key, graph):

    if model_key not in ADVANCED_MODELS:

        return "Model not found", 404

    if graph not in ["training", "errors"]:

        return "Graph not found", 404

    info = ADVANCED_MODELS[model_key]

    folder = (
        BASE_DIR
        / info["folder"]
        / "models"
    )

    filename = (
        info["prefix"]
        + "_"
        + graph
        + ".png"
    )

    return send_from_directory(
        str(folder),
        filename
    )

# ==========================================
# ADVANCED MODEL COMPARISON DASHBOARD
# ==========================================

@app.route("/comparison")
def comparison():

    import json

    result_file = (
        BASE_DIR
        / "static"
        / "comparison"
        / "comparison_results.json"
    )

    if not result_file.is_file():

        return (
            "Comparison results not found. "
            "Please run compare_models.py first!"
        ), 404

    with open(result_file, "r") as file:

        comparison_data = json.load(file)

    graphs = [

        (
            "Training Loss Comparison",
            "training_loss.png"
        ),

        (
            "Validation Loss Comparison",
            "validation_loss.png"
        ),

        (
            "Test Reconstruction Loss",
            "test_loss.png"
        ),

        (
            "Mean Absolute Error",
            "mae_comparison.png"
        ),

        (
            "Acceptance Rate Comparison",
            "acceptance_comparison.png"
        ),

        (
            "Best Validation Loss",
            "best_validation_loss.png"
        )

    ]

    return render_template(

        "comparison.html",

        comparison=comparison_data,

        graphs=graphs

    )


# ==========================================
# FINAL FIVE MODEL EVALUATION DASHBOARD
# ==========================================

@app.route("/final_evaluation")
def final_evaluation():

    import json
    from pathlib import Path

    project_dir = Path(__file__).resolve().parent

    result_file = (

        project_dir

        / "static"

        / "final_evaluation"

        / "final_results.json"

    )

    if not result_file.is_file():

        return (

            "Final evaluation results not found. "
            "Please run final_evaluation.py first."

        ), 404

    with open(
        result_file,
        "r",
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    graphs = [

        (
            "Reconstruction Loss Comparison",
            "final_mse.png"
        ),

        (
            "Mean Absolute Error Comparison",
            "final_mae.png"
        ),

        (
            "Acceptance Rate Comparison",
            "final_acceptance.png"
        )

    ]

    return render_template(

        "final_evaluation.html",

        report=report,

        graphs=graphs

    )

# ==========================================
# START FLASK SERVER
# ==========================================

if __name__ == "__main__":

    print("Corn Leaf Intelligence Dashboard")

    print("Server: http://127.0.0.1:5000")

    app.run(port=5000, threaded=False)
