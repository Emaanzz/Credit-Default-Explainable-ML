import joblib
import pandas as pd
from xgboost import XGBClassifier

train = pd.read_csv("data/train.csv")
X = train.drop(columns="default")
y = train["default"]

model = XGBClassifier(
    n_estimators=200, max_depth=3, learning_rate=0.1,
    random_state=42, eval_metric="logloss",
)
model.fit(X, y)

joblib.dump(model, "models/model.joblib")
joblib.dump(X, "models/lime_train.joblib", compress=3)                    # LIME background data
joblib.dump(X.sample(100, random_state=42), "models/background.joblib")  # SHAP background data
print("Saved artifacts in models/")