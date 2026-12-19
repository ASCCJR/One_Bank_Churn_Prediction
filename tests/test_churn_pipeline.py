"""Testes de integridade do ETL Medalhão, anti-leakage, contabilidade de ROI e inferência."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from one_bank_churn.etl import build_gold, build_silver
from one_bank_churn.features import (
    ALL_NUMERIC_FEATURES,
    ChurnFeatureEngineer,
    build_preprocessor,
)
from one_bank_churn.predict import predict_customer
from one_bank_churn.roi import optimize_threshold_oof, simulate_business_impact


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "RowNumber": 1,
                "CustomerId": 15600001,
                "Surname": "Silva",
                "CreditScore": 620,
                "Geography": " germany ",
                "Gender": "female",
                "Age": 45,
                "Tenure": 3,
                "Balance": 120000.0,
                "NumOfProducts": 1,
                "HasCrCard": 1,
                "IsActiveMember": 0,
                "EstimatedSalary": 80000.0,
                "Exited": 1,
                "Complain": 1,
                "Satisfaction Score": 2,
                "Card Type": "gold",
                "Point Earned": 400,
            },
            {
                "RowNumber": 2,
                "CustomerId": 15600002,
                "Surname": "Costa",
                "CreditScore": 750,
                "Geography": "France",
                "Gender": "Male",
                "Age": 31,
                "Tenure": 7,
                "Balance": 0.0,
                "NumOfProducts": 2,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 95000.0,
                "Exited": 0,
                "Complain": 0,
                "Satisfaction Score": 5,
                "Card Type": "DIAMOND",
                "Point Earned": 720,
            },
        ]
    )


def test_silver_and_gold_remove_ids_and_complain_leakage() -> None:
    raw = pd.concat([_sample_raw_df(), _sample_raw_df().iloc[[0]]], ignore_index=True)
    silver = build_silver(raw)
    gold = build_gold(silver)

    assert len(silver) == 2
    assert "complain" in silver.columns  # Mantida na Silver para auditoria na EDA
    assert silver.loc[0, "geography"] == "Germany"
    assert silver.loc[0, "card_type"] == "GOLD"

    # Gold remove IDs e leakage (`complain`)
    for forbidden in ("row_number", "customer_id", "surname", "complain"):
        assert forbidden not in gold.columns


def test_feature_engineer_eliminates_training_serving_skew() -> None:
    """Confirma que o mesmo transformador produz valores idênticos para CSV e JSON de API."""
    gold = build_gold(build_silver(_sample_raw_df()))
    api_payload = {
        "CreditScore": 620,
        "Geography": "germany",
        "Gender": "female",
        "Age": 45,
        "Tenure": 3,
        "Balance": 120000.0,
        "NumOfProducts": 1,
        "HasCrCard": 1,
        "IsActiveMember": 0,
        "EstimatedSalary": 80000.0,
        "Satisfaction Score": 2,
        "Point Earned": 400,
        "CardType": "gold",  # Alias sem espaço do JSON da API
    }

    fe = ChurnFeatureEngineer()
    from_gold = fe.transform(gold.iloc[[0]]).reset_index(drop=True)
    from_json = fe.transform(pd.DataFrame([api_payload])).reset_index(drop=True)
    pd.testing.assert_frame_equal(from_gold, from_json)


def test_scaler_fits_exclusively_on_train() -> None:
    fe = ChurnFeatureEngineer()
    gold = build_gold(build_silver(_sample_raw_df()))
    X_train = fe.transform(pd.concat([gold] * 5, ignore_index=True))
    X_val = X_train.copy()
    X_val.loc[:, "balance"] = 9_999_999.0

    prep = build_preprocessor(scale_numeric=True)
    prep.fit(X_train)
    balance_idx = ALL_NUMERIC_FEATURES.index("balance")
    learned_mean = prep.named_transformers_["num"].named_steps["scaler"].mean_[balance_idx]

    assert np.isclose(learned_mean, X_train["balance"].mean())
    _ = prep.transform(X_val)
    assert np.isclose(
        prep.named_transformers_["num"].named_steps["scaler"].mean_[balance_idx],
        X_train["balance"].mean(),
    )


def test_roi_accounting_identity_is_exact() -> None:
    """Valida que ambos os cenários estão na mesma base contábil."""
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])  # 4 churners
    y_prob = np.array([0.9, 0.8, 0.2, 0.1, 0.7, 0.2, 0.1, 0.1])  # thr=0.5 -> TP=2, FN=2, FP=1, TN=3

    impact = simulate_business_impact(
        y_true, y_prob, threshold=0.5, ltv=5000.0, retention_cost=150.0, success_rate=0.50
    )
    assert (impact.tn, impact.fp, impact.fn, impact.tp) == (3, 1, 2, 2)
    assert impact.loss_without_model == 20_000.0  # 4 * 5000
    assert impact.residual_churn_loss == 15_000.0  # (2 FN + 2*0.5 TP não salvos) * 5000
    assert impact.campaign_cost == 450.0  # (2 TP + 1 FP) * 150
    assert impact.loss_with_model == 15_450.0
    assert impact.net_savings == 4_550.0
    assert np.isclose(impact.loss_without_model - impact.loss_with_model, impact.net_savings)


def test_oof_threshold_and_predict_customer_consistency() -> None:
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    probs = np.array([0.05, 0.10, 0.15, 0.20, 0.65, 0.75, 0.85, 0.95])
    best_thr, curve = optimize_threshold_oof(y, probs, step=0.05)
    assert 0.20 < best_thr <= 0.65
    assert curve["net_savings"].max() > 0

    gold = pd.concat([build_gold(build_silver(_sample_raw_df()))] * 8, ignore_index=True)
    pipe = Pipeline(
        steps=[
            ("features", ChurnFeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("classifier", XGBClassifier(n_estimators=10, max_depth=2, random_state=42)),
        ]
    )
    pipe.fit(gold, gold["exited"])
    bundle = {"pipeline": pipe, "model_name": "test_xgb", "optimal_threshold": 0.40}

    payload = {
        "CreditScore": 620,
        "Geography": "Germany",
        "Gender": "Female",
        "Age": 45,
        "Tenure": 3,
        "Balance": 120000.0,
        "NumOfProducts": 1,
        "HasCrCard": 1,
        "IsActiveMember": 0,
        "EstimatedSalary": 80000.0,
        "Satisfaction Score": 2,
        "Point Earned": 400,
        "CardType": "GOLD",
    }
    res = predict_customer(payload, bundle=bundle)
    direct_prob = float(pipe.predict_proba(pd.DataFrame([payload]))[0, 1])
    assert np.isclose(res["churn_probability"], round(direct_prob, 4))
