import joblib
import itertools
import numpy as np
import pandas as pd
from src.explain import (build_lime_explainer, build_shap_explainer,
                         lime_explain, shap_explain, agreement)

N_OBS = 30
SEED = 42

model = joblib.load("models/model.joblib")
X_train = joblib.load("models/lime_train.joblib")
background = joblib.load("models/background.joblib")
X_test = pd.read_csv("data/test.csv").drop(columns="default")

lime_exp = build_lime_explainer(X_train, seed=SEED)
shap_exp = build_shap_explainer(model, background)

# ---------- 1. Evaluate 50 random test observations ----------
sample = X_test.sample(N_OBS, random_state=SEED)
rows = []
for n, (idx, x) in enumerate(sample.iterrows(), 1):
    l = lime_explain(lime_exp, model, x)
    s = shap_explain(shap_exp, model, x)
    a = agreement(l["weights"], s["values"])
    rows.append({
        "test_index": idx,
        "model_prob": l["model_pred"],
        "lime_r2": l["r2"],
        "lime_surrogate_pred": l["local_pred"],
        "shap_base": s["base"],
        "shap_abs_error": s["abs_error"],
        "top3_agreement": a["top3_agreement"],
        "directional_agreement": a["directional_agreement"],
        "top3_lime": ", ".join(a["top_lime"]),
        "top3_shap": ", ".join(a["top_shap"]),
    })
    print(f"done {n}/{N_OBS}", end="\r")

res = pd.DataFrame(rows)
res["directional_agreement"] = pd.to_numeric(res["directional_agreement"])
res.to_csv("experiments/eval_50_observations.csv", index=False)

metrics = ["lime_r2", "shap_abs_error", "top3_agreement", "directional_agreement"]
summary = res[metrics].agg(["mean", "median", "std", "min", "max"]).T
summary.to_csv("experiments/eval_50_summary.csv")
print("\n\n=== Summary over", N_OBS, "test observations ===")
print(summary.round(4))
print(summary.round(4).to_string())
print("Observations with no shared top-3 features (directional undefined):",
      int(res["directional_agreement"].isna().sum()))

# ---------- 2. Pick the three representative cases ----------
strong = res[(res["top3_agreement"] >= 2 / 3) & (res["directional_agreement"] == 1)]
case1 = (strong if len(strong) else res).sort_values("lime_r2", ascending=False).iloc[0]
case2 = res.sort_values("lime_r2").iloc[0]
others = res[~res["test_index"].isin([case1["test_index"], case2["test_index"]])]
case3 = others.sort_values(["top3_agreement", "lime_r2"]).iloc[0]

cases = pd.DataFrame({
    "case1_high_fidelity_high_agreement": case1,
    "case2_low_fidelity": case2,
    "case3_lime_shap_disagreement": case3,
}).T
cases.to_csv("experiments/eval_cases.csv")
print("\n=== Three cases ===")
print(cases[["test_index", "model_prob", "lime_r2", "top3_agreement",
             "directional_agreement", "top3_lime", "top3_shap"]].to_string())

# ---------- 3. Seed stability for LIME ----------
SEEDS = [0, 1, 2, 3, 4]


def stability(test_index, label):
    x = X_test.loc[int(test_index)]
    tops, r2s = [], []
    freq = {}
    for sd in SEEDS:
        l = lime_explain(build_lime_explainer(X_train, seed=sd), model, x)
        ranked = sorted(l["weights"].items(), key=lambda kv: abs(kv[1]), reverse=True)
        top3 = [f for f, _ in ranked[:3]]
        tops.append(top3)
        r2s.append(l["r2"])
        for f in top3:
            freq[f] = freq.get(f, 0) + 1
        print(f"  seed {sd}: top-3 = {top3} | R2 = {l['r2']:.3f}")
    pair = [len(set(a) & set(b)) / 3 for a, b in itertools.combinations(tops, 2)]
    print(f"  mean pairwise top-3 overlap = {np.mean(pair):.2f} | R2 range = "
          f"{min(r2s):.3f} to {max(r2s):.3f}")
    print("  how many of 5 seeds each feature was in the top 3:", dict(sorted(freq.items(), key=lambda kv: -kv[1])))
    pd.DataFrame({"seed": SEEDS, "top3": [", ".join(t) for t in tops], "lime_r2": r2s}) \
        .to_csv(f"experiments/seed_stability_{label}.csv", index=False)


print("\n=== Seed stability: case 1 (high fidelity) ===")
stability(case1["test_index"], "case1")
print("\n=== Seed stability: case 2 (low fidelity) ===")
stability(case2["test_index"], "case2")