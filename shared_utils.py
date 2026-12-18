import glob
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer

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