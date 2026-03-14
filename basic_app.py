import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# -------------------------------------------------
# STEP 1: Check current directory and files
# -------------------------------------------------
print("Current working directory:")
print(os.getcwd())

print("\nFiles in this directory:")
print(os.listdir())

# -------------------------------------------------
# STEP 2: Load Excel dataset
# -------------------------------------------------
file_name = "greenhouse.xlsx"   # make sure this file exists here

df = pd.read_excel(file_name)

print("\nDataset loaded successfully!")
print(df.head())
print("\nColumns:")
print(df.columns)

# -------------------------------------------------
# STEP 3: Feature Engineering
# Target = average inside temperature
# -------------------------------------------------
df["Inside_Temp"] = (df["Tin1"] + df["Tin2"]) / 2

# Input features
X = df[["Tout", "Hout", "Irr", "Wv"]]
y = df["Inside_Temp"]

# Handle missing values
X = X.fillna(X.mean())
y = y.fillna(y.mean())

# -------------------------------------------------
# STEP 4: Train-test split
# -------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------------------------
# STEP 5: Train Linear Regression model
# -------------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -------------------------------------------------
# STEP 6: Prediction
# -------------------------------------------------
y_pred = model.predict(X_test)

# -------------------------------------------------
# STEP 7: Evaluation
# -------------------------------------------------
print("\nModel Evaluation:")
print("Mean Squared Error (MSE):", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

print("\nModel Coefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature}: {coef}")

print("Intercept:", model.intercept_)

# -------------------------------------------------
# STEP 8: Predict a new sample
# -------------------------------------------------
# Example: Tout, Hout, Irr, Wv
new_sample = np.array([[11.0, 61.5, 0.0, 0.53]])
predicted_temp = model.predict(new_sample)

print("\nPredicted Inside Greenhouse Temperature:")
print(predicted_temp[0])

# -------------------------------------------------
# STEP 9: Visualization
# -------------------------------------------------
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Inside Temperature")
plt.ylabel("Predicted Inside Temperature")
plt.title("Greenhouse Temperature Prediction (Linear Regression)")
plt.show()
