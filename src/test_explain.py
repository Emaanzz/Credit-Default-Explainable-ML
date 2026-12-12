import joblib, pandas as pd
from src.explain import (build_lime_explainer, build_shap_explainer,
                         lime_explain, shap_explain, agreement)

model = joblib.load("models/model.joblib")
X_train = joblib.load("models/lime_train.joblib")
background = joblib.load("models/background.joblib")
x = pd.read_csv("data/train.csv").drop(columns="default").iloc[0]

l = lime_explain(build_lime_explainer(X_train, seed=42), model, x)
s = shap_explain(build_shap_explainer(model, background), model, x)
a = agreement(l["weights"], s["values"])

print("Model probability:", round(l["model_pred"], 4))
print("LIME R2:", round(l["r2"], 4), "| LIME surrogate pred:", round(l["local_pred"], 4))
print("SHAP base:", round(s["base"], 4), "| reconstructed:", round(s["reconstructed"], 4),
      "| abs error:", round(s["abs_error"], 6))
print("Top-3 LIME:", a["top_lime"])
print("Top-3 SHAP:", a["top_shap"])
print("Agreement:", a["top3_agreement"], "| Directional:", a["directional_agreement"])