import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv("weather_prediction_dataset.csv")

features = [
    "TOURS_humidity",
    "TOURS_pressure",
    "TOURS_wind_speed",
    "TOURS_global_radiation"
]

target = "TOURS_temp_mean"

data = df[features + [target]].dropna()

X = data[features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

score = r2_score(y_test, predictions)

print("R² Score:", score)
import os
os.makedirs("outputs", exist_ok=True)
plt.figure(figsize=(8,5))
plt.scatter(y_test, predictions)
plt.xlabel("Actual Temperature")
plt.ylabel("Predicted Temperature")
plt.title("Actual vs Predicted Temperature")
plt.savefig("outputs/temperature_prediction.png")

import joblib
import os

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/weather_model.pkl")

print("Model saved successfully!")
plt.show()
