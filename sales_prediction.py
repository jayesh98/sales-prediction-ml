import joblib
import numpy as np

model = joblib.load("model/sales_model.pkl")
scaler = joblib.load("model/scaler.pkl")

sample = [[150, 20, 30]]

sample_scaled = scaler.transform(sample)
prediction = model.predict(sample_scaled)

print("Predicted Sales:", round(prediction[0], 2))
