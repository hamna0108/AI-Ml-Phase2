import pandas as pd
from sklearn.model_selection import train_test_split
from data_utils import load_house_images
from model_builder import build_multimodal_model
import numpy as np
from sklearn.metrics import mean_absolute_error

# Load CSV
df = pd.read_csv("data/houses.csv")

# Load and Sync Images
images = load_house_images(df, "data/images/")
X_tab = df.drop("price", axis=1).values
y = df["price"].values

# Split
(trainX, testX, trainImages, testImages, trainY, testY) = train_test_split(
    X_tab, images, y, test_size=0.2, random_state=42)

# Build and Train
model = build_multimodal_model(trainX.shape[1])
model.compile(optimizer='adam', loss='mean_absolute_error')

print("Starting multimodal training...")
model.fit(x=[trainX, trainImages], y=trainY, 
          validation_data=([testX, testImages], testY),
          epochs=30, batch_size=8)

# Evaluate
preds = model.predict([testX, testImages])
mae = mean_absolute_error(testY, preds)
rmse = np.sqrt(np.mean((testY - preds.flatten())**2))

print(f"Results -> MAE: ${mae:,.2f} | RMSE: ${rmse:,.2f}")
model.save("housing_multimodal_model.h5")