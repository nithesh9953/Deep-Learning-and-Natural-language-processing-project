
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from load_data import images

# Load trained model
model = load_model(
    "models/corn_model.keras",
    compile=False
)

# Select the last image
original = images[-1]

# Prepare image
input_image = np.expand_dims(original, axis=0)

# Reconstruct image
result = model.predict(input_image, verbose=0)

# Calculate reconstruction error
error = np.mean((original - result[0]) ** 2)

print("Model testing successful!")
print("Reconstruction error:", error)

# Display original image
plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.imshow(original)
plt.title("Original Image")
plt.axis("off")

# Display reconstructed image
plt.subplot(1, 2, 2)
plt.imshow(result[0])
plt.title("Reconstructed Image")
plt.axis("off")

plt.tight_layout()
plt.show()
