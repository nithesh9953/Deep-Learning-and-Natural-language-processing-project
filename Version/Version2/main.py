
import os
import io
import base64
import numpy as np

from flask import Flask, render_template, request
from pathlib import Path
from PIL import Image
from collections import Counter


app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = Path(
    os.environ.get(
        "CORN_DATASET_DIR",
        str(BASE_DIR / "dataset" / "Corn_Gray_Spot")
    )
)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}


# ==========================================
# HOME DASHBOARD
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================
# PERCEPTRON AND GATE
# ==========================================

def and_gate(x1, x2):

    weights = np.array([1, 1])

    inputs = np.array([x1, x2])

    bias = -1.5

    value = np.dot(inputs, weights) + bias

    return int(value >= 0)


@app.route("/and", methods=["GET", "POST"])
def and_page():

    return gate_page("AND", and_gate)


# ==========================================
# PERCEPTRON OR GATE
# ==========================================

def or_gate(x1, x2):

    weights = np.array([1, 1])

    inputs = np.array([x1, x2])

    bias = -0.5

    value = np.dot(inputs, weights) + bias

    return int(value >= 0)


@app.route("/or", methods=["GET", "POST"])
def or_page():

    return gate_page("OR", or_gate)


# ==========================================
# MLP XOR GATE
# ==========================================

def step(value):

    return int(value >= 0)


def xor_gate(x1, x2):

    # Hidden layer

    h1 = step(x1 + x2 - 0.5)

    h2 = step(-x1 - x2 + 1.5)

    # Output layer

    return step(h1 + h2 - 1.5)


@app.route("/mlp", methods=["GET", "POST"])
def mlp_page():

    return gate_page("XOR", xor_gate)


# ==========================================
# COMMON GATE FUNCTION
# ==========================================

def gate_page(gate_name, gate_function):

    result = None
    error = None

    x1 = 0
    x2 = 0

    if request.method == "POST":

        try:

            x1 = int(request.form.get("x1", 0))
            x2 = int(request.form.get("x2", 0))

            if x1 not in [0, 1] or x2 not in [0, 1]:

                raise ValueError()

            result = gate_function(x1, x2)

        except ValueError:

            error = "Please enter only 0 or 1."

    truth_table = [

        {
            "x1": a,
            "x2": b,
            "output": gate_function(a, b)
        }

        for a, b in [
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1)
        ]

    ]

    return render_template(

        "gate.html",

        gate_name=gate_name,

        result=result,

        x1=x1,

        x2=x2,

        error=error,

        truth_table=truth_table

    )


# ==========================================
# LOAD DATASET IMAGES
# ==========================================

def get_images():

    if not DATASET_DIR.is_dir():

        return []

    return [

        file

        for file in sorted(DATASET_DIR.rglob("*"))

        if file.is_file()

        and file.suffix.lower() in IMAGE_EXTENSIONS

    ]


# ==========================================
# IMAGE ENCODING
# ==========================================

def encode_image(image):

    buffer = io.BytesIO()

    image.save(buffer, format="PNG")

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


# ==========================================
# DATASET PAGE
# ==========================================

@app.route("/dataset")
def dataset_page():

    files = get_images()

    samples = []

    for file in files[:24]:

        try:

            with Image.open(file) as image:

                image = image.convert("RGB")

                image.thumbnail((200, 200))

                samples.append({

                    "name": file.name,

                    "image": encode_image(image)

                })

        except (OSError, ValueError):

            continue

    return render_template(

        "dataset.html",

        total_images=len(files),

        samples=samples,

        dataset_name="Bercak Daun",

        class_name="Corn Gray Spot",

        dataset_available=DATASET_DIR.is_dir()

    )


# ==========================================
# EXPLORATORY DATA ANALYSIS
# ==========================================

@app.route("/eda")
def eda_page():

    files = get_images()

    widths = []
    heights = []

    formats = Counter()

    rgb_means = []

    original_images = 0
    augmented_images = 0
    corrupt_images = 0

    for file in files:

        try:

            with Image.open(file) as image:

                image_format = image.format or "Unknown"

                image = image.convert("RGB")

                width, height = image.size

                pixels = np.asarray(

                    image.resize((64, 64)),

                    dtype=np.float32

                )

                rgb_means.append(
                    pixels.mean(axis=(0, 1))
                )

                widths.append(width)
                heights.append(height)

                formats[image_format] += 1

                if file.stem.lower().startswith(
                    "corn_gray_spot ("
                ):

                    original_images += 1

                elif "aug" in file.stem.lower():

                    augmented_images += 1

        except (OSError, ValueError):

            corrupt_images += 1

    if rgb_means:

        mean_colors = np.mean(
            rgb_means,
            axis=0
        ).tolist()

    else:

        mean_colors = [0, 0, 0]

    stats = {

        "total_images": len(files),

        "valid_images": len(widths),

        "corrupt_images": corrupt_images,

        "original_images": original_images,

        "augmented_images": augmented_images,

        "unclassified_images": (
            len(widths)
            - original_images
            - augmented_images
        ),

        "classes": 1 if widths else 0,

        "average_width": round(
            float(np.mean(widths)), 2
        ) if widths else 0,

        "average_height": round(
            float(np.mean(heights)), 2
        ) if heights else 0,

        "minimum_width": min(widths) if widths else 0,

        "maximum_width": max(widths) if widths else 0,

        "minimum_height": min(heights) if heights else 0,

        "maximum_height": max(heights) if heights else 0,

        "formats": dict(formats),

        "mean_red": round(mean_colors[0], 2),

        "mean_green": round(mean_colors[1], 2),

        "mean_blue": round(mean_colors[2], 2)

    }

    return render_template(

        "eda.html",

        stats=stats,

        dataset_name="Bercak Daun"

    )


# ==========================================
# RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":

    print("=" * 50)

    print("CORN LEAF INTELLIGENCE")

    print("VERSION 1.0")

    print("=" * 50)

    print("1. Home Dashboard")

    print("2. Load Dataset")

    print("3. EDA Analysis")

    print("4. Perceptron AND Gate")

    print("5. Perceptron OR Gate")

    print("6. MLP XOR Gate")

    print("=" * 50)

    print("Dataset:", DATASET_DIR)

    print("http://127.0.0.1:5000")

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=False

    )
