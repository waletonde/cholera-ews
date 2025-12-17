import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
data = pd.read_csv("../data/cholera.csv")

# Features and target
X = data[['rainfall', 'pop_density']]
y = data['cholera_cases'].apply(
    lambda x: 0 if x < 5 else (1 if x < 20 else 2)
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X, y)

# Save trained model
joblib.dump(model, "cholera_model.pkl")

print("✔ Model trained and saved successfully")
