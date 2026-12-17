
from flask import Flask, render_template

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/perceptron")
def perceptron():
    return render_template("perceptron.html")


@app.route("/mlp")
def mlp():
    return render_template("mlp.html")


@app.route("/ann")
def ann():
    return render_template("ann.html")


@app.route("/cnn")
def cnn():
    return render_template("cnn.html")


if __name__ == "__main__":
    app.run(port=5000)
