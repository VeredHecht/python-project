import re

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer

from .config import TARGET_COL, ID_COL
from .logging_utils import get_logger

logger = get_logger(__name__)


def clean_sleep_duration(df: pd.DataFrame, col: str = "Sleep Duration") -> pd.DataFrame:
    """
    Clean Sleep Duration column:
    - "Less than X" or "< X" -> average between X and 0 => X/2 (e.g., 5 -> 2.5)
    - "More than X" or "> X" -> X + 0.5 (e.g., 8 -> 8.5)
    - "A-B" -> midpoint => (A+B)/2
    - "X hours"/"X" -> X
    Returns df with cleaned numeric float column (unparseable values -> NaN).
    """
    if col not in df.columns:
        logger.warning(f"Column '{col}' not found; skipping sleep cleaning.")
        return df

    df = df.copy()

    def parse_sleep(x):
        if pd.isna(x):
            return np.nan

        s = str(x).strip().lower()

        s = s.strip("'\"")

        # remove common words / units
        s = (
            s.replace("hours", "")
             .replace("hour", "")
             .replace("hrs", "")
             .replace("hr", "")
        ).strip()

        # normalize multiple spaces
        s = re.sub(r"\s+", " ", s)

        # "less than 5" -> 2.5
        m = re.search(r"less than\s*(\d+(\.\d+)?)", s)
        if m:
            val = float(m.group(1))
            return val / 2.0

        # "< 5" -> 2.5
        m = re.search(r"<\s*(\d+(\.\d+)?)", s)
        if m:
            val = float(m.group(1))
            return val / 2.0

        # "more than 8" -> 8.5
        m = re.search(r"more than\s*(\d+(\.\d+)?)", s)
        if m:
            val = float(m.group(1))
            return val + 0.5

        # "> 8" -> 8.5
        m = re.search(r">\s*(\d+(\.\d+)?)", s)
        if m:
            val = float(m.group(1))
            return val + 0.5

        # "6-7" -> 6.5
        m = re.match(r"^\s*(\d+(\.\d+)?)\s*-\s*(\d+(\.\d+)?)\s*$", s)
        if m:
            a = float(m.group(1))
            b = float(m.group(3))
            return (a + b) / 2.0

        # "8" or "8.5" -> 8 / 8.5
        m = re.match(r"^\s*(\d+(\.\d+)?)\s*$", s)
        if m:
            return float(m.group(1))

        # unparseable -> NaN (handled later by imputer)
        return np.nan

    before_dtype = df[col].dtype
    df[col] = df[col].apply(parse_sleep).astype(float)

    logger.info(f"Cleaned '{col}': dtype {before_dtype} -> {df[col].dtype}")
    logger.info(f"'{col}' missing after parse: {df[col].isna().sum()}")

    return df


def split_X_y(df: pd.DataFrame):
    """
    Split the dataset into features (X) and target (y),
    and remove non-informative columns.
    """
    df = df.copy()

    y = df[TARGET_COL].astype(int)

    drop_cols = [TARGET_COL]
    if ID_COL in df.columns:
        drop_cols.append(ID_COL)

    X = df.drop(columns=drop_cols, errors="ignore")

    logger.info(f"Split data into X {X.shape} and y {y.shape}")
    return X, y


def build_preprocess_pipeline(X: pd.DataFrame):
    """
    Build a preprocessing pipeline for numeric and categorical features.
    """
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    logger.info(f"Numeric features: {len(numeric_cols)}")
    logger.info(f"Categorical features: {len(categorical_cols)}")

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("variance", VarianceThreshold(threshold=0.0)),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )

    return preprocessor
