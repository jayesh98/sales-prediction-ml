import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import os


data = pd.read_csv("data/sales.csv")

X = data[['TV', 'Radio', 'Newspaper']]
y = data['Sales']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

score = r2_score(y_test, y_pred)
print("R2 Score:", score)

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/sales_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

print("Sales prediction model saved successfully!")
