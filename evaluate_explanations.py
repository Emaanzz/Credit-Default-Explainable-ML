"""
Evaluation of the explanation pipeline (Section 3 of the assignment).

Run from the repo root, e.g.
  python evaluate_explanations.py --model models/rf_model.joblib --train data/train.csv --test data/test.csv

Outputs (in --out, default outputs/):
  eval_30obs.csv          per-observation metrics
  eval_summary.csv        mean / median / std / min / max
  eval_cases.txt          the three representative cases, picked automatically
  seed_stability.csv      LIME weights for one observation over 5 seeds
  seed_stability.txt      readable summary
  fig_case_*.png          LIME + SHAP plots for each representative case
  explainers.joblib       SHAP explainer + background (for the app; LIME is rebuilt from train.csv)
"""
import argparse, itertools, os
import numpy as np, pandas as pd, joblib
from explain_utils import (TARGET, build_lime_explainer, build_shap_explainer,
                           explain_all, lime_explain, plot_lime, plot_shap)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/rf_model.joblib")
ap.add_argument("--train", default="data/train.csv")
ap.add_argument("--test", default="data/test.csv")
ap.add_argument("--out", default="outputs")
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--num_samples", type=int, default=5000)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

model = joblib.load(args.model)
train = pd.read_csv(args.train); test = pd.read_csv(args.test)
X_train = train.drop(columns=TARGET); X_test = test.drop(columns=TARGET)
assert list(X_train.columns) == list(model.feature_names_in_), "column order differs from model"

lime_exp = build_lime_explainer(X_train, seed=42)
shap_exp, background = build_shap_explainer(model, X_train, n_background=100, seed=42)
# NOTE: the LIME explainer cannot be pickled (it holds lambdas); the app rebuilds it from train.csv
# with build_lime_explainer(X_train) at startup (takes well under a second).
joblib.dump({"shap_explainer": shap_exp, "background": background},
            os.path.join(args.out, "explainers.joblib"), compress=3)

# ---- 30 random test observations -----------------------------------------
rng = np.random.RandomState(42)
idx = rng.choice(len(X_test), size=args.n, replace=False)
rows = []
for k, i in enumerate(idx):
    x = X_test.iloc[i]
    L, S, A = explain_all(lime_exp, shap_exp, model, x, num_samples=args.num_samples, seed=1000 + k)
    rows.append({
        "test_row": int(i), "true_label": int(test[TARGET].iloc[i]),
        "rf_prob": S["blackbox_pred"],
        "lime_r2": L["r2"], "lime_local_pred": L["local_pred"], "lime_blackbox_pred": L["blackbox_pred"],
        "shap_base": S["base_value"], "shap_reconstructed": S["reconstructed"],
        "shap_abs_error": S["abs_error"],
        "top3_agreement": A["top3_agreement"], "directional_agreement": A["directional_agreement"],
        "n_shared": A["n_shared"],
        "top3_lime": ", ".join(A["top3_lime"]), "top3_shap": ", ".join(A["top3_shap"]),
    })
    print(f"[{k+1}/{args.n}] row {i}: p={S['blackbox_pred']:.3f} R2={L['r2']:.3f} "
          f"agree={A['top3_agreement']:.2f} shap_err={S['abs_error']:.1e}")
ev = pd.DataFrame(rows)
ev.to_csv(os.path.join(args.out, "eval_30obs.csv"), index=False)

metrics = ["lime_r2", "shap_abs_error", "top3_agreement", "directional_agreement"]
summ = ev[metrics].agg(["mean", "median", "std", "min", "max"]).T
summ.to_csv(os.path.join(args.out, "eval_summary.csv"))
print("\nSUMMARY\n", summ.round(4))

# ---- three representative cases ------------------------------------------
cases = {}
good = ev[ev.top3_agreement >= 2 / 3]
cases["1_high_fidelity_strong_agreement"] = (good if len(good) else ev).sort_values(
    ["lime_r2", "top3_agreement"], ascending=False).iloc[0]
cases["2_low_fidelity"] = ev.sort_values("lime_r2").iloc[0]
cases["3_lime_shap_disagreement"] = ev.sort_values(
    ["top3_agreement", "lime_r2"], ascending=[True, False]).iloc[0]

with open(os.path.join(args.out, "eval_cases.txt"), "w") as f:
    for name, r in cases.items():
        x = X_test.iloc[int(r.test_row)]
        L, S, A = explain_all(lime_exp, shap_exp, model, x, num_samples=args.num_samples,
                              seed=1000 + int(np.where(idx == r.test_row)[0][0]))
        f.write(f"=== Case {name} (test row {int(r.test_row)}) ===\n")
        f.write(f"RF P(default)={r.rf_prob:.3f}  true label={int(r.true_label)}\n")
        f.write(f"LIME R2={r.lime_r2:.3f}  local pred={r.lime_local_pred:.3f} vs RF {r.lime_blackbox_pred:.3f}\n")
        f.write(f"SHAP base={r.shap_base:.3f} recon={r.shap_reconstructed:.3f} err={r.shap_abs_error:.1e}\n")
        f.write(f"Top-3 LIME: {r.top3_lime}\nTop-3 SHAP: {r.top3_shap}\n")
        f.write(f"Top-3 agreement={r.top3_agreement:.2f}  directional={r.directional_agreement}\n")
        f.write("Feature values: " + ", ".join(f"{c}={x[c]:g}" for c in sorted(set(A['top3_lime'] + A['top3_shap']))) + "\n")
        f.write("LIME weights: " + L["weights"].round(4).to_dict().__str__() + "\n")
        f.write("SHAP values (top 6): " + S["phi"].reindex(S["phi"].abs().sort_values(ascending=False).index[:6]).round(4).to_dict().__str__() + "\n\n")
        plot_lime(L).savefig(os.path.join(args.out, f"fig_case_{name}_lime.png"), dpi=150)
        plot_shap(S, x).savefig(os.path.join(args.out, f"fig_case_{name}_shap.png"), dpi=150)
print("\nCases written to eval_cases.txt")

# ---- seed stability: one observation, five seeds -------------------------
stab_row = int(cases["1_high_fidelity_strong_agreement"].test_row)
x = X_test.iloc[stab_row]
runs = [lime_explain(lime_exp, model, x, num_samples=args.num_samples, seed=s) for s in [0, 1, 2, 3, 4]]
W = pd.DataFrame([r["weights"] for r in runs], index=[f"seed_{s}" for s in range(5)]).fillna(0.0)
W["lime_r2"] = [r["r2"] for r in runs]
W.to_csv(os.path.join(args.out, "seed_stability.csv"))
Wf = W.drop(columns="lime_r2")
tops = [list(Wf.loc[s].abs().sort_values(ascending=False).index[:3]) for s in Wf.index]
jac = [len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in itertools.combinations(tops, 2)]
signs = {f: max((Wf[f] > 0).sum(), (Wf[f] < 0).sum()) / 5 for f in Wf.columns if (Wf[f] != 0).any()}
with open(os.path.join(args.out, "seed_stability.txt"), "w") as f:
    f.write(f"Observation: test row {stab_row}\nTop-3 per seed:\n")
    for s, t in zip(Wf.index, tops): f.write(f"  {s}: {t}\n")
    f.write(f"Mean pairwise Jaccard overlap of top-3 sets: {np.mean(jac):.2f}\n")
    f.write("Per feature (mean, std over 5 seeds, share of seeds with the same sign):\n")
    for ft in Wf.abs().mean().sort_values(ascending=False).index[:8]:
        f.write(f"  {ft:10s} mean={Wf[ft].mean():+.4f} sd={Wf[ft].std():.4f} sign_consistency={signs[ft]:.1f}\n")
    f.write(f"LIME R2 over seeds: mean={W.lime_r2.mean():.3f} sd={W.lime_r2.std():.3f}\n")
print(open(os.path.join(args.out, "seed_stability.txt")).read())
