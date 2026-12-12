import joblib
import pandas as pd
from src.explain import (build_lime_explainer, build_shap_explainer,
                         lime_explain, shap_explain)

model = joblib.load("models/model.joblib")
X_train = joblib.load("models/lime_train.joblib")
background = joblib.load("models/background.joblib")
X_test = pd.read_csv("data/test.csv").drop(columns="default")
cases = pd.read_csv("experiments/eval_cases.csv", index_col=0)

lime_exp = build_lime_explainer(X_train, seed=42)
shap_exp = build_shap_explainer(model, background)

for name, row in cases.iterrows():
    x = X_test.loc[int(row["test_index"])]
    l = lime_explain(lime_exp, model, x)
    s = shap_explain(shap_exp, model, x)
    df = pd.DataFrame({"value": x,
                       "lime_weight": pd.Series(l["weights"]),
                       "shap_value": pd.Series(s["values"])})
    df["biggest"] = df[["lime_weight", "shap_value"]].abs().max(axis=1)
    print(f"\n=== {name} | test_index {int(row['test_index'])} | model prob {l['model_pred']:.3f} "
          f"| LIME R2 {l['r2']:.3f}")
    print(df.sort_values("biggest", ascending=False).head(8).drop(columns="biggest").round(4))