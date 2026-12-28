"""Load, split and preprocess the Telco churn dataset without leakage."""
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PREPROCESSOR_FILE = ROOT / "models" / (
    "preprocessor-py315.joblib" if sys.version_info[:2] == (3, 15)
    else "preprocessor.joblib"
)
SEED = 42
NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


@lru_cache(maxsize=1)
def _prepare():
    df = pd.read_csv(DATA_FILE)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    y = df["Churn"].map({"Yes": 1, "No": 0})
    if y.isna().any():
        raise ValueError("Unexpected target values")
    X = df.drop(columns=["customerID", "Churn"])
    categorical = [c for c in X.columns if c not in NUMERIC]
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.2, random_state=SEED, stratify=y_dev
    )
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ])
    X_train_arr = preprocessor.fit_transform(X_train).astype(np.float32)
    X_val_arr = preprocessor.transform(X_val).astype(np.float32)
    return X_train_arr, y_train, X_val_arr, y_val, X_test, y_test, preprocessor


def _loader(X, y, batch_size, shuffle=False):
    features = torch.tensor(np.asarray(X), dtype=torch.float32)
    targets = torch.tensor(np.asarray(y), dtype=torch.float32).reshape(-1, 1)
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(TensorDataset(features, targets), batch_size=batch_size,
                      shuffle=shuffle, generator=generator, num_workers=0)


def get_loaders(batch_size=64):
    X_train, y_train, X_val, y_val, _, _, _ = _prepare()
    return (_loader(X_train, y_train, batch_size, shuffle=True),
            _loader(X_val, y_val, batch_size), X_train.shape[1])


def save_preprocessor():
    preprocessor = _prepare()[-1]
    PREPROCESSOR_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_FILE)
    return PREPROCESSOR_FILE


def get_test_loader(batch_size=64):
    # Called only after the final model is locked; never from tuning.
    _, _, _, _, X_test, y_test, _ = _prepare()
    preprocessor = joblib.load(PREPROCESSOR_FILE)
    X_test_arr = preprocessor.transform(X_test).astype(np.float32)
    return _loader(X_test_arr, y_test, batch_size)
