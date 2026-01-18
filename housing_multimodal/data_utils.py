import cv2
import numpy as np
import pandas as pd
import os

def load_house_images(df, image_path):
    images = []
    for i in df.index:
        # Assumes images are named by their index (e.g., "0.jpg")
        base_path = os.path.join(image_path, f"{i}.jpg")
        image = cv2.imread(base_path)
        image = cv2.resize(image, (64, 64))
        images.append(image)
    return np.array(images) / 255.0 # Normalize pixels