# Corn Leaf Intelligence Dashboard

A deep learning educational web application developed using Python, Flask and TensorFlow for corn leaf image analysis.

## Project Modules

- Perceptron AND Gate
- Perceptron OR Gate
- MLP XOR Gate
- Dataset Visualization
- Exploratory Data Analysis
- Artificial Neural Network
- Convolutional Neural Network
- ANN vs CNN Model Comparison

## Technologies Used

- Python
- Flask
- TensorFlow and Keras
- NumPy
- Matplotlib
- HTML and CSS
- PyCharm

## Dataset

Bercak Daun – Corn Gray Spot leaf images.

## Installation

1. Install the dependencies using `pip install -r requirements.txt`.
2. Place the dataset images inside `dataset/Corn_Gray_Spot/`.
3. Train ANN using `python ANN/ann_model.py`.
4. Train CNN using `python CNN/cnn_model.py`.
5. Start the application using `python main.py`.
6. Open http://127.0.0.1:5000/ in your browser.

## Model Evaluation

The ANN and CNN autoencoders are evaluated using training loss, validation loss and mean squared reconstruction error.

The project demonstrates image reconstruction rather than disease classification because the dataset contains a single disease category.
