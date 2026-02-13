# UPI Fraud Detection Training

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

# Load dataset
data = pd.read_csv("dataset.csv")

print("Dataset loaded:")
print(data.head())

# Features & label
X = data.drop("Class", axis=1)
y = data["Class"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Evaluate
pred = model.predict(X_test)
print("\nModel Performance:\n")
print(classification_report(y_test, pred))

# Save model
joblib.dump(model, "fraud_model.pkl")

print("\nModel saved as fraud_model.pkl")
