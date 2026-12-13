"""
LIME + SHAP utilities for the Random Forest credit-default model.
Used by BOTH evaluate_explanations.py and the Streamlit app, so the numbers
shown in the app and in the report come from the same code.

Everything explains the SAME output: P(default = 1) on the PROBABILITY scale,
and everything maps back to the 23 original input features (no encoders).
"""
import numpy as np
import pandas as pd
import shap
from sklearn.utils import check_random_state
from lime.lime_tabular import LimeTabularExplainer

TARGET = "default"
CLASS_NAMES = ["No default", "Default"]

# Readable labels for the integer-coded categoricals (index = code in the data)
CATEGORICAL_NAMES = {
    "sex": ["(unused)", "Male", "Female"],
    "education": ["(other)", "Graduate school", "University", "High school", "Other"],
    "marriage": ["(other)", "Married", "Single", "Other"],
}


def _scalar(v):
    """lime returns floats, arrays or {label: value} dicts depending on version."""
    if isinstance(v, dict):
        v = v[1]
    return float(np.ravel(v)[0])


# --------------------------------------------------------------------------
# Building the explainers (done once; save/load them with joblib for the app)
# --------------------------------------------------------------------------
def build_lime_explainer(X_train: pd.DataFrame, seed: int = 42) -> LimeTabularExplainer:
    cols = list(X_train.columns)
    cat_idx = [cols.index(c) for c in CATEGORICAL_NAMES if c in cols]
    cat_names = {cols.index(c): n for c, n in CATEGORICAL_NAMES.items() if c in cols}
    return LimeTabularExplainer(
        X_train.values.astype(float),
        feature_names=cols,
        class_names=CLASS_NAMES,
        categorical_features=cat_idx,
        categorical_names=cat_names,
        mode="classification",
        discretize_continuous=True,
        random_state=seed,
    )


def build_shap_explainer(model, X_train: pd.DataFrame, n_background: int = 100, seed: int = 42):
    """Interventional TreeSHAP on the probability scale.
    expected value = mean model probability over the background rows."""
    background = X_train.sample(n_background, random_state=seed)
    explainer = shap.TreeExplainer(
        model, data=background,
        feature_perturbation="interventional", model_output="probability",
    )
    return explainer, background


# --------------------------------------------------------------------------
# LIME
# --------------------------------------------------------------------------
def lime_explain(lime_explainer, model, x: pd.Series, num_features=10, num_samples=5000, seed=None):
    """Returns a dict with weights, fidelity and both predictions.
    If `seed` is given the explainer's RNG is reset so runs are reproducible."""
    if seed is not None:
        lime_explainer.random_state = check_random_state(seed)
    cols = list(x.index)
    exp = lime_explainer.explain_instance(
        x.values.astype(float),
        lambda a: model.predict_proba(pd.DataFrame(a, columns=cols)),
        num_features=num_features, num_samples=num_samples, labels=(1,),
    )
    weights = {cols[i]: w for i, w in exp.as_map()[1]}            # original feature -> weight
    return {
        "weights": pd.Series(weights),                              # weight on P(default)
        "rules": exp.as_list(label=1),                              # human-readable bins
        "r2": _scalar(exp.score),                                   # weighted local fidelity R^2
        "local_pred": _scalar(exp.local_pred),                      # surrogate prediction at x
        "blackbox_pred": float(exp.predict_proba[1]),               # RF prediction at x
        "intercept": float(exp.intercept[1]),
        "exp": exp,
    }


# --------------------------------------------------------------------------
# SHAP
# --------------------------------------------------------------------------
def shap_explain(shap_explainer, model, x: pd.Series):
    X1 = pd.DataFrame([x.values], columns=list(x.index))
    sv = shap_explainer.shap_values(X1, check_additivity=False)
    if isinstance(sv, list):                                        # old shap: list per class
        sv = sv[1]
    sv = np.asarray(sv)
    phi = sv[0, :, 1] if sv.ndim == 3 else sv[0]                    # class 1 = default
    ev = np.ravel(shap_explainer.expected_value)[-1]
    f_x = float(model.predict_proba(X1)[0, 1])
    recon = float(ev + phi.sum())
    return {
        "phi": pd.Series(phi, index=x.index),
        "base_value": float(ev),
        "reconstructed": recon,
        "blackbox_pred": f_x,
        "abs_error": abs(recon - f_x),
        "scale": "probability of default (0-1)",
    }


# --------------------------------------------------------------------------
# Agreement
# --------------------------------------------------------------------------
def agreement(lime_w: pd.Series, shap_phi: pd.Series, k: int = 3):
    top_l = list(lime_w.abs().sort_values(ascending=False).index[:k])
    top_s = list(shap_phi.abs().sort_values(ascending=False).index[:k])
    shared = [f for f in top_l if f in top_s]
    same_sign = [f for f in shared if np.sign(lime_w[f]) == np.sign(shap_phi[f])]
    return {
        "top3_lime": top_l,
        "top3_shap": top_s,
        "shared": shared,
        "top3_agreement": len(shared) / k,
        "directional_agreement": (len(same_sign) / len(shared)) if shared else np.nan,
        "n_shared": len(shared),
    }


def explain_all(lime_explainer, shap_explainer, model, x, num_features=10, num_samples=5000, seed=None):
    L = lime_explain(lime_explainer, model, x, num_features, num_samples, seed)
    S = shap_explain(shap_explainer, model, x)
    A = agreement(L["weights"], S["phi"])
    return L, S, A


# --------------------------------------------------------------------------
# Plots (return matplotlib figures; the app can pass them to st.pyplot)
# --------------------------------------------------------------------------
def plot_lime(L, top=10):
    import matplotlib.pyplot as plt
    w = L["weights"].reindex(L["weights"].abs().sort_values().index).tail(top)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(w.index, w.values, color=["#d62728" if v > 0 else "#1f77b4" for v in w.values])
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("LIME weight (red = pushes toward default)")
    ax.set_title("LIME local explanation")
    fig.tight_layout()
    return fig


def plot_shap(S, x, top=10):
    import matplotlib.pyplot as plt
    phi = S["phi"].reindex(S["phi"].abs().sort_values().index).tail(top)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([f"{f} = {x[f]:g}" for f in phi.index], phi.values,
            color=["#d62728" if v > 0 else "#1f77b4" for v in phi.values])
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("SHAP value (change in P(default); red = pushes toward default)")
    ax.set_title(f"SHAP: baseline {S['base_value']:.3f} -> prediction {S['blackbox_pred']:.3f}")
    fig.tight_layout()
    return fig
