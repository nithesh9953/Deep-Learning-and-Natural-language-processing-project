
import json
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT = BASE_DIR / "static" / "comparison"

OUTPUT.mkdir(parents=True, exist_ok=True)

MODEL_INFO = {

    "ResNet50": {
        "folder": "ResNet",
        "prefix": "resnet",
        "color": "#22d3ee"
    },

    "ConvNeXtTiny": {
        "folder": "ConvNeXt",
        "prefix": "convnext",
        "color": "#c084fc"
    },

    "EfficientNetB0": {
        "folder": "EfficientNet",
        "prefix": "efficientnet",
        "color": "#34d399"
    }

}

results = {}
histories = {}

plt.style.use("dark_background")


# ==========================================
# 2. LOAD MODEL RESULTS
# ==========================================

print("=" * 60)
print("ADVANCED MODEL PERFORMANCE COMPARISON")
print("=" * 60)

for name, info in MODEL_INFO.items():

    folder = BASE_DIR / info["folder"] / "models"

    result_file = folder / (
        info["prefix"] + "_results.json"
    )

    history_file = folder / (
        info["prefix"] + "_history.json"
    )

    if not result_file.exists():
        raise FileNotFoundError(
            f"Missing results: {result_file}\n"
            f"Complete {name} training first."
        )

    if not history_file.exists():
        raise FileNotFoundError(
            f"Missing history: {history_file}"
        )

    with open(result_file, "r") as file:

        results[name] = json.load(file)

    with open(history_file, "r") as file:

        histories[name] = json.load(file)

    print(name, "- Results loaded successfully")


names = list(results.keys())

colors = [
    MODEL_INFO[name]["color"]
    for name in names
]


# ==========================================
# 3. TRAINING LOSS COMPARISON
# ==========================================

plt.figure(figsize=(10, 6))

for name in names:

    loss = histories[name]["loss"]

    epochs = range(1, len(loss) + 1)

    plt.plot(
        epochs,
        loss,
        label=name,
        color=MODEL_INFO[name]["color"],
        linewidth=2
    )

plt.title("Training Loss Comparison")

plt.xlabel("Epoch")
plt.ylabel("MSE")

plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT / "training_loss.png",
    dpi=150
)

plt.close()


# ==========================================
# 4. VALIDATION LOSS COMPARISON
# ==========================================

plt.figure(figsize=(10, 6))

for name in names:

    loss = histories[name]["val_loss"]

    epochs = range(1, len(loss) + 1)

    plt.plot(
        epochs,
        loss,
        label=name,
        color=MODEL_INFO[name]["color"],
        linewidth=2
    )

plt.title("Validation Loss Comparison")

plt.xlabel("Epoch")
plt.ylabel("Validation MSE")

plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT / "validation_loss.png",
    dpi=150
)

plt.close()


# ==========================================
# 5. FUNCTION FOR BAR CHARTS
# ==========================================

def create_bar_chart(
        metric,
        title,
        ylabel,
        filename,
        percentage=False
):

    values = [
        results[name][metric]
        for name in names
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        names,
        values,
        color=colors,
        width=0.5
    )

    for bar, value in zip(bars, values):

        if percentage:
            label = f"{value:.2f}%"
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

    ax.grid(axis="y", alpha=0.2)

    if percentage:

        ax.set_ylim(0, 110)

        ax.axhline(
            90,
            color="#fbbf24",
            linestyle="--",
            label="90% Acceptance Target"
        )

        ax.legend()

    else:

        ax.set_ylim(
            0,
            max(max(values) * 1.2, 0.000001)
        )

    fig.tight_layout()

    fig.savefig(
        OUTPUT / filename,
        dpi=150
    )

    plt.close(fig)


# ==========================================
# 6. TEST LOSS GRAPH
# ==========================================

create_bar_chart(

    metric="test_loss",

    title="Test Reconstruction Loss",

    ylabel="Mean Squared Error",

    filename="test_loss.png"

)


# ==========================================
# 7. MAE GRAPH
# ==========================================

create_bar_chart(

    metric="test_mae",

    title="Mean Absolute Error Comparison",

    ylabel="MAE",

    filename="mae_comparison.png"

)


# ==========================================
# 8. ACCEPTANCE RATE GRAPH
# ==========================================

create_bar_chart(

    metric="acceptance_rate",

    title="Test Acceptance Rate Comparison",

    ylabel="Acceptance Rate (%)",

    filename="acceptance_comparison.png",

    percentage=True

)


# ==========================================
# 9. BEST VALIDATION LOSS
# ==========================================

create_bar_chart(

    metric="best_validation_loss",

    title="Best Validation Loss Comparison",

    ylabel="Validation MSE",

    filename="best_validation_loss.png"

)


# ==========================================
# 10. IDENTIFY BEST MODELS
# ==========================================

best_reconstruction = min(

    names,

    key=lambda name:
    results[name]["test_loss"]

)

best_mae = min(

    names,

    key=lambda name:
    results[name]["test_mae"]

)

best_acceptance = max(

    names,

    key=lambda name:
    results[name]["acceptance_rate"]

)

best_validation = min(

    names,

    key=lambda name:
    results[name]["best_validation_loss"]

)


# ==========================================
# 11. SAVE COMPARISON RESULTS
# ==========================================

comparison = {

    "models": results,

    "best_reconstruction_model":
        best_reconstruction,

    "best_mae_model":
        best_mae,

    "highest_acceptance_model":
        best_acceptance,

    "best_validation_model":
        best_validation

}

with open(

    OUTPUT / "comparison_results.json",

    "w"

) as file:

    json.dump(
        comparison,
        file,
        indent=4
    )


# ==========================================
# 12. SAVE CSV REPORT
# ==========================================

with open(

    OUTPUT / "model_comparison.csv",

    "w",

    newline=""

) as file:

    writer = csv.writer(file)

    writer.writerow([

        "Model",

        "Epochs",

        "Training Loss",

        "Validation Loss",

        "Best Validation Loss",

        "Test Loss",

        "Test MAE",

        "Acceptance Rate (%)"

    ])

    for name in names:

        data = results[name]

        writer.writerow([

            name,

            data["epochs"],

            data["training_loss"],

            data["validation_loss"],

            data["best_validation_loss"],

            data["test_loss"],

            data["test_mae"],

            data["acceptance_rate"]

        ])


# ==========================================
# 13. PRINT FINAL COMPARISON
# ==========================================

print("\n" + "=" * 70)

print("FINAL MODEL COMPARISON")

print("=" * 70)

print(

    f"{'Model':<20}"

    f"{'Test MSE':<15}"

    f"{'Test MAE':<15}"

    f"{'Acceptance':<15}"

)

print("-" * 70)

for name in names:

    data = results[name]

    print(

        f"{name:<20}"

        f"{data['test_loss']:<15.6f}"

        f"{data['test_mae']:<15.6f}"

        f"{data['acceptance_rate']:.2f}%"

    )

print("=" * 70)

print(
    "Lowest Test Reconstruction Loss:",
    best_reconstruction
)

print(
    "Lowest MAE:",
    best_mae
)

print(
    "Highest Acceptance Rate:",
    best_acceptance
)

print(
    "Lowest Validation Loss:",
    best_validation
)

print("\n90% ACCEPTANCE TARGET")

for name in names:

    rate = results[name]["acceptance_rate"]

    status = (
        "TARGET ACHIEVED"
        if rate >= 90
        else "BELOW TARGET"
    )

    print(
        f"{name}: {rate:.2f}% - {status}"
    )

print("\nComparison completed successfully!")

print("Results saved in:", OUTPUT)

print("=" * 70)
