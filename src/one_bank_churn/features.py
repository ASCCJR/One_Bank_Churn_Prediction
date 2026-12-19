"""Feature engineering unificado (treino + inferência) e pré-processamento anti-leakage.

Corrige três problemas críticos da v1:
1. Elimina training-serving skew colocando as 5 features derivadas dentro do
   próprio Pipeline (`ChurnFeatureEngineer`).
2. Aplica `StandardScaler` nas variáveis numéricas (essencial para SMOTE e
   Logistic Regression, que antes eram distorcidos pela escala de `balance`).
3. Usa `OneHotEncoder(handle_unknown="ignore")` sem `drop="first"`, evitando
   colisão entre categorias desconhecidas e a categoria de referência.
"""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from one_bank_churn.etl import normalize_column_names

TARGET_COL = "exited"

BASE_NUMERIC_FEATURES = [
    "credit_score",
    "age",
    "tenure",
    "balance",
    "num_of_products",
    "has_cr_card",
    "is_active_member",
    "estimated_salary",
    "satisfaction_score",
    "point_earned",
]

ENGINEERED_NUMERIC_FEATURES = [
    "credit_score_given_age",
    "has_balance",
    "points_per_product",
    "balance_salary_ratio",
    "tenure_by_age",
]

ALL_NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
CATEGORICAL_FEATURES = ["geography", "gender", "card_type"]
RAW_INPUT_FEATURES = BASE_NUMERIC_FEATURES + CATEGORICAL_FEATURES


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Cria as 5 variáveis derivadas de negócio de forma determinística (sem estado)."""

    def __init__(self, epsilon: float = 1e-6) -> None:
        self.epsilon = epsilon

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> ChurnFeatureEngineer:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = normalize_column_names(X)

        for col in ("geography", "gender"):
            if col in df.columns:
                df[col] = df[col].astype("string").str.strip().str.title()
        if "card_type" in df.columns:
            df["card_type"] = df["card_type"].astype("string").str.strip().str.upper()

        missing = [c for c in RAW_INPUT_FEATURES if c not in df.columns]
        if missing:
            raise ValueError(f"Colunas obrigatórias ausentes na entrada: {missing}")

        eps = self.epsilon
        df["credit_score_given_age"] = df["credit_score"] / (df["age"] + eps)
        df["has_balance"] = (df["balance"] > 0).astype("int64")
        df["points_per_product"] = df["point_earned"] / (df["num_of_products"] + eps)
        df["balance_salary_ratio"] = df["balance"] / (df["estimated_salary"] + eps)
        df["tenure_by_age"] = df["tenure"] / (df["age"] + eps)

        return df[ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def build_preprocessor(*, scale_numeric: bool = True) -> ColumnTransformer:
    """Constrói ColumnTransformer ajustado somente no treino dentro do Pipeline."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), ALL_NUMERIC_FEATURES),
            ("cat", Pipeline(steps=cat_steps), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
