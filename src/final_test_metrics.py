import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             precision_score, recall_score, confusion_matrix)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
Xtr, ytr = train.drop(columns="default"), train["default"]
Xte, yte = test.drop(columns="default"), test["default"]

rf = joblib.load("models/model.joblib")

cat = ["sex", "education", "marriage"]
num = [c for c in Xtr.columns if c not in cat]
lr = Pipeline([
    ("pre", ColumnTransformer([("num", StandardScaler(), num),
                               ("cat", OneHotEncoder(drop="first"), cat)])),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
]).fit(Xtr, ytr)

rows = []
for name, m in [("LogisticRegression_baseline", lr), ("RandomForest_final", rf)]:
    p = m.predict_proba(Xte)[:, 1]
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    rows.append(dict(model=name,
                     test_roc_auc=roc_auc_score(yte, p),
                     test_pr_auc=average_precision_score(yte, p),
                     test_f1=f1_score(yte, pred),
                     precision=precision_score(yte, pred),
                     recall=recall_score(yte, pred),
                     tn=tn, fp=fp, fn=fn, tp=tp))

out = pd.DataFrame(rows)
out.to_csv("experiments/final_test_metrics.csv", index=False)
print(out.round(4).T)