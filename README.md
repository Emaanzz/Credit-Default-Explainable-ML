# Explainable Credit Card Default Prediction

A machine learning web application that predicts whether a credit card client will miss next month's payment and explains each prediction with **LIME** and **SHAP**. Built for the Introduction to Machine Learning course (Project 2).

- **Live app:** https://creditdefault-predictor.streamlit.app/
- **Repository:** https://github.com/Emaanzz/Credit-Default-Explainable-ML
- **Task:** binary classification (target `default`, 1 = defaults next month)
- **Final model:** tuned Random Forest (black box), compared against a Logistic Regression baseline and a tuned XGBoost model

## Dataset

Default of Credit Card Clients (Taiwan, April to September 2005): 30,000 clients, 23 input features (credit limit, sex, education, marital status, age, six monthly repayment statuses, bill amounts and payment amounts) and the target. About 22% of clients default.

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H

UCI lists the license as CC BY 4.0 (the Kaggle mirror lists CC0). The CSV used here is `data/UCI_Credit_Card.csv`.

## Results

5-fold stratified cross-validation on the training set (80%, 24,000 rows), `random_state=42`:

| Model | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| Logistic Regression (baseline) | 0.7276 ± 0.0113 | 0.5046 ± 0.0128 | 0.4812 ± 0.0119 |
| XGBoost (tuned) | 0.7855 ± 0.0059 | 0.5631 ± 0.0094 | 0.5423 ± 0.0076 |
| Random Forest (tuned, selected) | 0.7852 ± 0.0045 | 0.5564 ± 0.0107 | 0.5479 ± 0.0063 |

Held-out test set (6,000 rows), threshold 0.5:

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|
| Logistic Regression | 0.7103 | 0.4913 | 0.4647 | 0.3679 | 0.6307 |
| Random Forest | 0.7765 | 0.5521 | 0.5437 | 0.4921 | 0.6074 |

Explanation quality, 30 random test observations (Random Forest, probability scale):

| Metric | Mean | Median |
|---|---|---|
| LIME fidelity (weighted R²) | 0.264 | 0.194 |
| SHAP absolute reconstruction error | < 0.0001 | < 0.0001 |
| Top-3 feature agreement (LIME vs SHAP) | 0.644 | 0.667 |
| Directional agreement (shared features) | 1.000 | 1.000 |

## Repository structure

```
app/streamlit_app.py       Streamlit application (loads saved artifacts, never retrains)
src/
  prepare_data.py          cleaning and the stratified 80/20 split
  explain.py               LIME and SHAP functions, agreement metrics
  build_explainer_artifacts.py   saves the LIME training data and SHAP background sample
  evaluate.py              30-observation explanation evaluation and LIME seed stability
  inspect_cases.py         feature values and weights for the three case studies
  final_test_metrics.py    final test-set metrics (run once, after model selection)
  test_explain.py          quick sanity check of the explanation code
notebooks/
  01_eda_baseline.ipynb    EDA and Logistic Regression baseline
  Random_Forest.ipynb      Random Forest tuning
  02_xgboost_training.ipynb  XGBoost tuning
data/                      raw, cleaned, train and test CSV files
models/
  model.joblib             final Random Forest used by the app
  lime_train.joblib        LIME background data
  background.joblib        SHAP background sample (100 training rows)
  rf_model.joblib, xgb_model.joblib, xgb_model.json   models from the experiments
experiments/               experiment logs, evaluation results, case studies, seed stability
.streamlit/config.toml     app theme
requirements.txt           pinned dependencies
```

## Reproducing the work

Requires Python 3.11.

```
python -m venv venv
venv\Scripts\activate          # Windows;  macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Run from the project root, in this order:

1. `python src/prepare_data.py` creates `data/clean.csv`, `data/train.csv` and `data/test.csv` (stratified 80/20 split, `random_state=42`).
2. Run `notebooks/01_eda_baseline.ipynb` (EDA and baseline, writes `experiments/results.csv`).
3. Run `notebooks/Random_Forest.ipynb` and `notebooks/02_xgboost_training.ipynb` (tuning, logs in `experiments/`). The selected Random Forest is saved as `models/model.joblib`.
4. `python src/build_explainer_artifacts.py` creates `models/lime_train.joblib` and `models/background.joblib`.
5. `python -m src.test_explain` checks that LIME and SHAP run on the saved model.
6. `python -m src.evaluate` and `python -m src.inspect_cases` produce the explanation results in `experiments/`.
7. `python -m src.final_test_metrics` computes the final test-set metrics. Run it once, after the model has been chosen.
8. `streamlit run app/streamlit_app.py` starts the app locally.

## Important notes

- **No retraining in the app.** The app only loads `models/model.joblib`, `models/lime_train.joblib` and `models/background.joblib`.
- **Library versions matter.** `models/model.joblib` was saved with scikit-learn 1.6.1, so keep `scikit-learn==1.6.1` as pinned in `requirements.txt`. Other versions may fail to load it or change its predictions.
- **Same output for both explainers.** LIME and SHAP both explain the predicted probability of default for the original 23 input features.
- **Scores are not calibrated probabilities.** The models were trained with class weighting to catch defaulters, so scores run higher than the real default rate (about 22%). Read them as relative risk scores.
- **No leakage.** The test set was split off first and used only for final evaluation; preprocessing is fitted inside cross-validation folds.
- **Seeds.** Random state 42 is used for the split, cross-validation and sampling.

## Deployment

The app is deployed on Streamlit Community Cloud from the `main` branch (main file `app/streamlit_app.py`, Python 3.11). Every push to `main` redeploys the app.

## Limitations

The model learned from 2005 data from Taiwan and must not be used for real credit decisions. It uses personal attributes (age, sex, marital status), which raises fairness concerns. LIME and SHAP describe how the model behaves, not why a real person misses a payment; LIME's local fit is often weak (median R² 0.19), and the two methods can disagree when inputs are correlated.

## Team

- **Emaan Tariq** (Member 1): data cleaning and split, EDA, Logistic Regression baseline, agreement metrics and explanation evaluation, Streamlit interface and deployment, repository setup.
- **Bareera Rehan**: XGBoost tuning and experiment records.
- **Junaid Iqbal**: Random Forest tuning and experiment records.

## AI tools declaration

An AI assistant (Claude, by Anthropic) was used for guidance on project structure, for drafting and debugging code, and for drafting parts of the report. All code was run and checked by the team, and every member is expected to understand the implementation, results and explanations.
