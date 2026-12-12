import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

CAT_FEATURES = ["sex", "education", "marriage"]


def build_lime_explainer(X_train, seed=42):
    names = list(X_train.columns)
    cat_idx = [names.index(c) for c in CAT_FEATURES]
    return LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=names,
        class_names=["no default", "default"],
        categorical_features=cat_idx,
        mode="classification",
        discretize_continuous=True,
        random_state=seed,
    )


def build_shap_explainer(model, background):
    # Explains the model's probability output (not log-odds)
    return shap.TreeExplainer(
        model, data=background,
        feature_perturbation="interventional",
        model_output="probability",
    )


def lime_explain(explainer, model, x_row, num_samples=5000):
    names = explainer.feature_names
    predict_fn = lambda a: model.predict_proba(pd.DataFrame(a, columns=names))
    exp = explainer.explain_instance(
        x_row.values.astype(float), predict_fn,
        num_features=len(names), num_samples=num_samples, labels=(1,),
    )
    pairs = exp.local_exp[1]                      # [(feature_index, weight), ...]
    descs = exp.domain_mapper.map_exp_ids(pairs)  # [(readable text, weight), ...]
    weights = {names[i]: w for i, w in pairs}
    desc = {names[i]: d for (i, _), (d, _) in zip(pairs, descs)}

    score = exp.score[1] if isinstance(exp.score, dict) else exp.score
    lp = exp.local_pred[1] if isinstance(exp.local_pred, dict) else exp.local_pred
    model_pred = float(model.predict_proba(pd.DataFrame([x_row.values], columns=names))[0, 1])
    return {
        "weights": weights, "desc": desc,
        "r2": float(score),
        "local_pred": float(np.ravel(lp)[0]),
        "model_pred": model_pred,
    }


def shap_explain(explainer, model, x_row):
    names = list(x_row.index)
    x_df = pd.DataFrame([x_row.values], columns=names)
    vals = explainer.shap_values(x_df, check_additivity=False)
    if isinstance(vals, list):                 # older SHAP: one array per class
        sv = np.asarray(vals[-1])[0]
    else:
        arr = np.asarray(vals)
        sv = arr[0, :, -1] if arr.ndim == 3 else arr[0]   # class 1 for 2-class models
    ev = np.ravel(explainer.expected_value)
    base = float(ev[-1])                       # class 1 baseline
    model_pred = float(model.predict_proba(x_df)[0, 1])
    recon = base + float(sv.sum())
    return {"values": dict(zip(names, sv.astype(float))), "base": base, "reconstructed": recon,
            "model_pred": model_pred, "abs_error": abs(recon - model_pred), "scale": "probability"}


def agreement(lime_weights, shap_values, k=3):
    top = lambda d: [f for f, _ in sorted(d.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]]
    top_l, top_s = top(lime_weights), top(shap_values)
    shared = [f for f in top_l if f in top_s]
    same_sign = [np.sign(lime_weights[f]) == np.sign(shap_values[f]) for f in shared]
    return {
        "top_lime": top_l, "top_shap": top_s, "shared": shared,
        "top3_agreement": len(shared) / k,
        "directional_agreement": (sum(same_sign) / len(shared)) if shared else None,
    }