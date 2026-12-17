
import os
import numpy as np
from PIL import Image

folder = "dataset/Corn_Gray_Spot"

images = []

for filename in os.listdir(folder):

    if filename.lower().endswith((".jpg", ".jpeg", ".png")):

        path = os.path.join(folder, filename)

        image = Image.open(path).convert("RGB")

        image = image.resize((128, 128))

        image = np.array(image) / 255.0

        images.append(image)

images = np.array(images)

print("Preprocessing successful!")
print("Total images:", len(images))
print("Dataset shape:", images.shape)
