import pandas as pd
import numpy as np

np.random.seed(42)

n = 5000

amount = np.random.randint(1, 50000, n)
hour = np.random.randint(0, 24, n)
device_score = np.random.rand(n)
location_score = np.random.rand(n)

# Fraud logic
fraud = (
    (amount > 30000) &
    (hour < 6) &
    (device_score < 0.3) &
    (location_score < 0.3)
)

Class = fraud.astype(int)

df = pd.DataFrame({
    "amount": amount,
    "hour": hour,
    "device_score": device_score,
    "location_score": location_score,
    "Class": Class
})

df.to_csv("dataset.csv", index=False)

print("Smart dataset created!")
