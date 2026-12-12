"""Rebuild the explainer artifacts used by the app.

Creates:
  models/lime_train.joblib  - training features used as LIME's background distribution
  models/background.joblib  - 100 training rows used as SHAP's background sample

This script does NOT train or overwrite the model (models/model.joblib).
Run from the project root:  python src/build_explainer_artifacts.py
"""
import joblib
import pandas as pd

train = pd.read_csv("data/train.csv")
X = train.drop(columns="default")

joblib.dump(X, "models/lime_train.joblib", compress=3)
joblib.dump(X.sample(100, random_state=42), "models/background.joblib")
print("Saved LIME training data and SHAP background sample in models/")
