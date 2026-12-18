import glob
import numpy as np
import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix)

RANDOM_STATE = 42
TARGET = "default"
DROP_COLS = ["applicant_id", "applicant_note", "default"]
AI_COLS = ["sentiment", "risk_level", "customer_segment"]
SKEWED_COLS = ["monthly_income_myr", "loan_amount_myr"]   # right-skewed, log-transformed


def load_data(path=None):
    """Load the featured dataset. Returns a DataFrame."""
    path = path or glob.glob("featured*.csv")[0]
    return pd.read_csv(path)


def get_split(df=None, use_ai_cols=True):
    """Shared stratified 80/20 split. Returns X_train, X_test, y_train, y_test.
    Set use_ai_cols=False to drop sentiment / risk_level / customer_segment."""
    if df is None:
        df = load_data()
    y = (df[TARGET] == "Yes").astype(int)          # Yes = 1, No = 0
    drop = [c for c in DROP_COLS if c in df.columns]
    if not use_ai_cols:
        drop += [c for c in AI_COLS if c in df.columns]
    X = df.drop(columns=drop)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def build_preprocessor(X_train, scale=True):
    """Preprocessing (fit on training data only when used inside a Pipeline).
    scale=True  : median impute -> log1p (skewed cols) -> StandardScaler; one-hot for categories
    scale=False : for tree models, no log or scaling needed"""
    cat_cols = X_train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num_cols = [c for c in X_train.columns if c not in cat_cols]
    skew = [c for c in SKEWED_COLS if c in num_cols]
    other = [c for c in num_cols if c not in skew]

    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    if scale:
        num_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        skew_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ])
        return ColumnTransformer([
            ("skew", skew_pipe, skew),
            ("num", num_pipe, other),
            ("cat", cat_pipe, cat_cols),
        ])

    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median"))])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])

def evaluate_model(name, model, X_test, y_test, save=True, results_dir="results"):
    """Shared evaluation. `model` must be a fitted sklearn estimator/Pipeline.
    Returns a dict of scores; also saves scores + predicted probabilities to results/."""
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    scores = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

    if save:
        os.makedirs(results_dir, exist_ok=True)
        safe = name.lower().replace(" ", "_")
        pd.DataFrame([scores]).to_csv(f"{results_dir}/{safe}_scores.csv", index=False)
        # predicted probabilities, so Option 4 can draw ROC curves for all models
        pd.DataFrame({"y_true": np.asarray(y_test), "y_prob": y_prob}).to_csv(
            f"{results_dir}/{safe}_predictions.csv", index=False)

    print(f"{name}: Accuracy={scores['accuracy']:.3f} | Precision={scores['precision']:.3f} | "
          f"Recall={scores['recall']:.3f} | F1={scores['f1']:.3f} | ROC-AUC={scores['roc_auc']:.3f}")
    print(f"Confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")
    return scores