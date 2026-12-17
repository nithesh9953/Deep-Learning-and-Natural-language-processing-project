
from pathlib import Path

from main_previous import app
from main_previous import ADVANCED_MODELS
from main_previous import advanced_model_page


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent


# ==========================================
# ALL ADVANCED MODEL CONFIGURATIONS
# ==========================================

ADVANCED_MODELS.update({

    "rnn": {
        "name": "RNN",
        "folder": "RNN",
        "prefix": "rnn",
        "color": "#fbbf24",
        "description":
            "Recurrent Neural Network Autoencoder"
    },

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

})


# ==========================================
# RNN MODEL ROUTE
# ==========================================

def rnn_page():

    return advanced_model_page("rnn")


# Register RNN only if it does not exist

if not any(
    rule.rule == "/rnn"
    for rule in app.url_map.iter_rules()
):

    app.add_url_rule(

        "/rnn",

        endpoint="rnn",

        view_func=rnn_page,

        methods=["GET", "POST"]

    )


# ==========================================
# RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":

    print("=" * 60)

    print("CORN LEAF INTELLIGENCE")

    print("Deep Learning Laboratory")

    print("=" * 60)

    print("Available Modules:")

    print("1. Perceptron AND Gate")
    print("2. Perceptron OR Gate")
    print("3. MLP XOR Gate")
    print("4. Load Dataset")
    print("5. EDA Analysis")
    print("6. ANN Model")
    print("7. CNN Model")
    print("8. RNN Model")
    print("9. ResNet50")
    print("10. ConvNeXtTiny")
    print("11. EfficientNetB0")
    print("12. Model Testing")
    print("13. Advanced Comparison")
    print("14. Final Evaluation")

    print("=" * 60)

    print("Server: http://127.0.0.1:5000")

    print("=" * 60)

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=False,

        threaded=False

    )
