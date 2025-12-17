import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
import folium

# Force matplotlib to non-GUI backend (IMPORTANT for servers)
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc

# -------------------------------
# Flask App Setup
# -------------------------------
app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

os.makedirs(STATIC_DIR, exist_ok=True)

# -------------------------------
# Load Model (Safe)
# -------------------------------
model = None
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

# -------------------------------
# Home Route
# -------------------------------
@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    accuracy = None
    map_file = None

    if request.method == "POST":

        # -------------------------------
        # User Inputs
        # -------------------------------
        rainfall = float(request.form.get("rainfall", 0))
        cases = int(request.form.get("cases", 0))
        ward = request.form.get("ward", "Budiriro")

        X = np.array([[rainfall, cases]])

        # -------------------------------
        # Prediction
        # -------------------------------
        if model:
            prediction = int(model.predict(X)[0])
        else:
            prediction = "Model not loaded"

        # -------------------------------
        # Dummy evaluation data (Chapter 4)
        # Replace with real MoHCC data later
        # -------------------------------
        y_true = np.array([0, 0, 1, 1, 1])
        y_pred = np.array([0, 1, 1, 1, 0])

        accuracy = accuracy_score(y_true, y_pred)

        # -------------------------------
        # Confusion Matrix
        # -------------------------------
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(5, 4))
        plt.imshow(cm)
        plt.title("Confusion Matrix")
        plt.colorbar()
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.savefig(os.path.join(STATIC_DIR, "confusion_matrix.png"))
        plt.close()

        # -------------------------------
        # ROC Curve
        # -------------------------------
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        roc_auc = auc(fpr, tpr)

        plt.figure()
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.savefig(os.path.join(STATIC_DIR, "roc_curve.png"))
        plt.close()

        # -------------------------------
        # Weekly Case Bar Chart (Safe)
        # -------------------------------
        weekly_counts = pd.Series([2, 4, 6, 3], index=["W1", "W2", "W3", "W4"])

        if not weekly_counts.empty:
            plt.figure(figsize=(6, 4))
            weekly_counts.plot(kind="bar")
            plt.title("Weekly Cholera Cases")
            plt.savefig(os.path.join(STATIC_DIR, "weekly_cases.png"))
            plt.close()

        # -------------------------------
        # Folium Map
        # -------------------------------
        m = folium.Map(location=[-17.83, 31.02], zoom_start=12)

        folium.Marker(
            [-17.83, 31.02],
            popup=f"{ward} - Cases: {cases}",
            icon=folium.Icon(color="red" if cases > 5 else "green")
        ).add_to(m)

        map_file = "map.html"
        m.save(os.path.join(STATIC_DIR, map_file))

    return render_template(
        "index.html",
        prediction=prediction,
        accuracy=accuracy,
        map_file=map_file
    )

# -------------------------------
# Run App (Railway / Render Safe)
# -------------------------------
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=True
    )
