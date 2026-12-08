"""Data cleaning, feature engineering, and preprocessing pipeline for churn prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "churn_data.csv"

NUMERICAL_FEATURES: list[str] = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "avg_monthly_spend",
    "is_month_to_month",
]

CATEGORICAL_FEATURES: list[str] = [
    "Contract",
    "PaymentMethod",
    "InternetService",
    "TechSupport",
    "tenure_group",
]

TENURE_BINS = [-np.inf, 12, 24, 48, np.inf]
TENURE_LABELS = ["0-12m", "13-24m", "25-48m", ">48m"]


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw churn dataset types and encode the binary target if present."""
    cleaned = df.copy()

    if "customerID" in cleaned.columns:
        cleaned = cleaned.drop(columns=["customerID"])

    cleaned["TotalCharges"] = pd.to_numeric(
        cleaned["TotalCharges"].astype(str).str.strip().replace("", np.nan),
        errors="coerce",
    )
    cleaned["tenure"] = pd.to_numeric(cleaned["tenure"], errors="coerce")
    cleaned["MonthlyCharges"] = pd.to_numeric(cleaned["MonthlyCharges"], errors="coerce")

    if "Churn" in cleaned.columns:
        cleaned["Churn"] = cleaned["Churn"].map({"Yes": 1, "No": 0})
        if cleaned["Churn"].isna().any():
            raise ValueError("Unexpected values found in 'Churn' column; expected 'Yes' or 'No'.")
        cleaned["Churn"] = cleaned["Churn"].astype(int)

    return cleaned


def impute_total_charges(
    df: pd.DataFrame,
    median_value: float | None = None,
) -> Tuple[pd.DataFrame, float]:
    """Impute missing TotalCharges values using the provided or computed median."""
    imputed = df.copy()
    if median_value is None:
        median_value = float(imputed["TotalCharges"].median())
    imputed["TotalCharges"] = imputed["TotalCharges"].fillna(median_value)
    return imputed, median_value


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific features for customer churn modeling."""
    featured = df.copy()

    featured["tenure_group"] = pd.cut(
        featured["tenure"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
    ).astype(str)

    featured["avg_monthly_spend"] = featured["TotalCharges"] / (featured["tenure"] + 1)
    featured["is_month_to_month"] = (featured["Contract"] == "Month-to-month").astype(int)

    return featured


def build_preprocessor_pipeline() -> ColumnTransformer:
    """Build the Scikit-Learn ColumnTransformer for numerical and categorical features."""
    numerical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )

    return ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, NUMERICAL_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def load_and_preprocess_data(
    data_path: Path | str = DEFAULT_DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, ColumnTransformer]:
    """Load raw CSV data, clean, split (stratified 80/20), engineer features, and build preprocessor."""
    raw_df = pd.read_csv(data_path)
    cleaned_df = clean_raw_data(raw_df)

    X = cleaned_df.drop(columns=["Churn"])
    y = cleaned_df["Churn"]

    # Split before computing median imputation statistics to prevent test-set data leakage.
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    X_train_imputed, train_total_charges_median = impute_total_charges(X_train_raw)
    X_test_imputed, _ = impute_total_charges(
        X_test_raw,
        median_value=train_total_charges_median,
    )

    X_train = engineer_features(X_train_imputed)
    X_test = engineer_features(X_test_imputed)
    preprocessor_pipeline = build_preprocessor_pipeline()

    return X_train, X_test, y_train, y_test, preprocessor_pipeline


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, preprocessor_pipeline = load_and_preprocess_data()
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")

    X_train_transformed = preprocessor_pipeline.fit_transform(X_train)
    X_test_transformed = preprocessor_pipeline.transform(X_test)
    print(f"Transformed X_train shape: {X_train_transformed.shape}")
    print(f"Transformed X_test shape: {X_test_transformed.shape}")
    print(
        f"Train churn rate: {y_train.mean():.4f} | Test churn rate: {y_test.mean():.4f}"
    )

