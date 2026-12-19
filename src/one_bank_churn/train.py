"""Treinamento comparativo, otimização de threshold OOF, SHAP e exportação do pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    make_scorer,
    precision_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from one_bank_churn import DATA_DIR, EXPERIMENTS_DIR, MODELS_DIR
from one_bank_churn.etl import run_etl
from one_bank_churn.experiments import log_run
from one_bank_churn.features import (
    ALL_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    RAW_INPUT_FEATURES,
    TARGET_COL,
    ChurnFeatureEngineer,
    build_preprocessor,
)
from one_bank_churn.roi import (
    DEFAULT_LTV,
    DEFAULT_RETENTION_COST,
    DEFAULT_SUCCESS_RATE,
    optimize_threshold_oof,
    simulate_business_impact,
)


def build_candidate_pipelines(y_train: pd.Series, *, random_state: int = 42) -> dict[str, tuple[Pipeline, str]]:
    """Constrói pipelines candidatos com `StandardScaler` e comparação justa com vs. sem SMOTE."""
    neg = int((y_train == 0).sum())
    pos = max(1, int((y_train == 1).sum()))
    scale_pos_weight = round(neg / pos, 3)

    def _base_steps() -> list[tuple[str, object]]:
        return [
            ("features", ChurnFeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=True)),
        ]

    return {
        "dummy_baseline": (
            Pipeline(steps=[*_base_steps(), ("classifier", DummyClassifier(strategy="most_frequent"))]),
            "Baseline majoritário (piso mínimo)",
        ),
        "logistic_regression_scaled": (
            Pipeline(
                steps=[
                    *_base_steps(),
                    (
                        "classifier",
                        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
                    ),
                ]
            ),
            "Logistic Regression com StandardScaler e class_weight='balanced'",
        ),
        "random_forest_balanced": (
            Pipeline(
                steps=[
                    *_base_steps(),
                    (
                        "classifier",
                        RandomForestClassifier(
                            n_estimators=250,
                            max_depth=10,
                            min_samples_leaf=5,
                            class_weight="balanced",
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "Random Forest regularizada com class_weight='balanced'",
        ),
        "xgboost_smote": (
            ImbPipeline(
                steps=[
                    *_base_steps(),
                    ("smote", SMOTE(random_state=random_state)),
                    (
                        "classifier",
                        XGBClassifier(
                            n_estimators=200,
                            learning_rate=0.05,
                            max_depth=5,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            eval_metric="logloss",
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "XGBoost com SMOTE (em features escalonadas)",
        ),
        "xgboost_balanced": (
            Pipeline(
                steps=[
                    *_base_steps(),
                    (
                        "classifier",
                        XGBClassifier(
                            n_estimators=200,
                            learning_rate=0.05,
                            max_depth=5,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            scale_pos_weight=scale_pos_weight,
                            eval_metric="logloss",
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            f"XGBoost sem SMOTE usando scale_pos_weight={scale_pos_weight} (melhor calibração + inferência sem imblearn)",
        ),
        "xgboost_unweighted": (
            Pipeline(
                steps=[
                    *_base_steps(),
                    (
                        "classifier",
                        XGBClassifier(
                            n_estimators=200,
                            learning_rate=0.05,
                            max_depth=5,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            eval_metric="logloss",
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "XGBoost calibrado sem oversampling (decisão de negócio delegada ao threshold OOF)",
        ),
    }


def compute_shap_summary(pipeline: Pipeline, X_sample: pd.DataFrame) -> pd.DataFrame:
    """Extrai importância global SHAP (média de |SHAP|) em tabela legível como texto."""
    engineered = pipeline.named_steps["features"].transform(X_sample)
    transformed = pipeline.named_steps["preprocessor"].transform(engineered)
    ohe = pipeline.named_steps["preprocessor"].named_transformers_["cat"].named_steps["encoder"]
    feature_names = ALL_NUMERIC_FEATURES + list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))

    model = pipeline.named_steps["classifier"]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(transformed)
    if isinstance(shap_values, list):
        shap_arr = np.asarray(shap_values[-1])
    elif np.ndim(shap_values) == 3:
        shap_arr = np.asarray(shap_values[:, :, -1])
    else:
        shap_arr = np.asarray(shap_values)

    mean_abs = np.abs(shap_arr).mean(axis=0)
    total = float(mean_abs.sum()) or 1.0
    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": np.round(mean_abs, 4),
                "share_pct": np.round(mean_abs / total * 100.0, 2),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def train_and_evaluate(
    gold_path: Path | None = None,
    *,
    runs_path: Path | None = None,
    model_path: Path | None = None,
    experiments_dir: Path | None = None,
    random_state: int = 42,
    reset_log: bool = True,
) -> dict:
    """Executa CV honesta, otimiza threshold OOF no treino, avalia 1x no teste e salva artefatos."""
    src = gold_path or (DATA_DIR / "gold" / "churn_modeling.parquet")
    if not src.is_file():
        run_etl(download_if_missing=True)

    exp_dir = experiments_dir or EXPERIMENTS_DIR
    exp_dir.mkdir(parents=True, exist_ok=True)
    runs_file = runs_path or (exp_dir / "runs.jsonl")
    if reset_log and runs_file.exists():
        runs_file.unlink()

    df = pd.read_parquet(src)
    X = df[RAW_INPUT_FEATURES].copy()
    y = df[TARGET_COL].astype(int).copy()

    # 1. Split 80/20 estratificado — X_test fica intocado até a avaliação final
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": make_scorer(f1_score, zero_division=0),
        "recall": "recall",
        "precision": make_scorer(precision_score, zero_division=0),
    }

    candidates = build_candidate_pipelines(y_train, random_state=random_state)
    cv_rows = []
    for name, (pipe, notes) in candidates.items():
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        metrics = {
            "cv_roc_auc": float(scores["test_roc_auc"].mean()),
            "cv_roc_auc_std": float(scores["test_roc_auc"].std()),
            "cv_pr_auc": float(scores["test_pr_auc"].mean()),
            "cv_pr_auc_std": float(scores["test_pr_auc"].std()),
            "cv_f1": float(scores["test_f1"].mean()),
            "cv_recall": float(scores["test_recall"].mean()),
            "cv_precision": float(scores["test_precision"].mean()),
        }
        log_run(
            model=name,
            split=f"5fold_stratified_train8000_seed_{random_state}",
            metrics=metrics,
            notes=notes,
            runs_path=runs_file,
        )
        cv_rows.append({"model": name, **metrics})

    cv_df = pd.DataFrame(cv_rows).sort_values(["cv_pr_auc", "cv_roc_auc"], ascending=False).reset_index(drop=True)
    best_name = str(cv_df.loc[0, "model"])
    best_pipe, best_notes = candidates[best_name]

    # 2. Otimização de threshold EXCLUSIVAMENTE em predições OOF de X_train (zero leakage de teste!)
    oof_probs = cross_val_predict(best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    optimal_threshold, oof_curve_df = optimize_threshold_oof(
        y_train,
        oof_probs,
        ltv=DEFAULT_LTV,
        retention_cost=DEFAULT_RETENTION_COST,
        success_rate=DEFAULT_SUCCESS_RATE,
    )
    oof_impact = simulate_business_impact(y_train, oof_probs, threshold=optimal_threshold)

    # 3. Treino final em X_train completo e avaliação ÚNICA no X_test intocado
    best_pipe.fit(X_train, y_train)
    test_probs = best_pipe.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= optimal_threshold).astype(int)

    test_roc_auc = float(roc_auc_score(y_test, test_probs))
    test_pr_auc = float(average_precision_score(y_test, test_probs))
    test_f1 = float(f1_score(y_test, test_preds, zero_division=0))
    test_impact = simulate_business_impact(y_test, test_probs, threshold=optimal_threshold)
    test_impact_constrained = simulate_business_impact(y_test, test_probs, threshold=0.30)

    # 4. SHAP no conjunto de teste
    shap_df = compute_shap_summary(best_pipe, X_test)

    # 5. Persistência de artefatos reproduzíveis
    dest_model = model_path or (MODELS_DIR / "churn_pipeline_v2.joblib")
    dest_model.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": best_pipe,
        "model_name": best_name,
        "optimal_threshold": optimal_threshold,
        "raw_input_features": RAW_INPUT_FEATURES,
        "business_assumptions": {
            "ltv": DEFAULT_LTV,
            "retention_cost": DEFAULT_RETENTION_COST,
            "success_rate": DEFAULT_SUCCESS_RATE,
        },
    }
    joblib.dump(bundle, dest_model)

    oof_curve_df.to_parquet(exp_dir / "threshold_oof_curve.parquet", index=False)
    shap_df.to_parquet(exp_dir / "shap_summary.parquet", index=False)

    test_pred_df = X_test.copy()
    test_pred_df["y_true"] = y_test.values
    test_pred_df["y_prob"] = test_probs
    test_pred_df["y_pred"] = test_preds
    test_pred_df["model"] = best_name
    test_pred_df["threshold"] = optimal_threshold
    test_pred_df.to_parquet(exp_dir / "test_predictions.parquet", index=False)

    report = {
        "selected_model": best_name,
        "selection_criterion": "Maior CV PR-AUC (desempate por CV ROC-AUC)",
        "model_notes": best_notes,
        "optimal_threshold_oof": optimal_threshold,
        "oof_net_savings_8000": oof_impact.net_savings,
        "test_metrics": {
            "roc_auc": round(test_roc_auc, 4),
            "pr_auc": round(test_pr_auc, 4),
            "f1": round(test_f1, 4),
            "recall": test_impact.recall,
            "precision": test_impact.precision,
        },
        "test_business_impact": test_impact.to_dict(),
        "test_business_impact_thr_030": test_impact_constrained.to_dict(),
        "top_5_shap_features": shap_df.head(5).to_dict(orient="records"),
    }
    (exp_dir / "final_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("=== Comparação 5-Fold CV (ordenado por PR-AUC) ===")
    print(
        cv_df[["model", "cv_pr_auc", "cv_roc_auc", "cv_f1", "cv_recall", "cv_precision"]]
        .round(4)
        .to_string(index=False)
    )
    print(f"\nModelo selecionado: `{best_name}` | Threshold ótimo (OOF): {optimal_threshold:.2f}")
    print(
        f"Teste intocado (n={len(y_test)}): ROC-AUC={test_roc_auc:.4f} | PR-AUC={test_pr_auc:.4f} | "
        f"Recall={test_impact.recall:.4f} | Precision={test_impact.precision:.4f} | F1={test_f1:.4f}"
    )
    print(
        f"Impacto financeiro (mesma base): Sem modelo=-R$ {test_impact.loss_without_model:,.2f} | "
        f"Com modelo=-R$ {test_impact.loss_with_model:,.2f} | "
        f"Economia líquida=+R$ {test_impact.net_savings:,.2f} (ROI campanha={test_impact.campaign_roi_pct:.1f}%)"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina modelos One Bank Churn e grava experimentos.")
    parser.add_argument("--gold", type=Path, default=None, help="Caminho opcional da tabela Gold.")
    parser.add_argument("--append-log", action="store_true", help="Anexa em runs.jsonl sem limpar.")
    args = parser.parse_args()
    train_and_evaluate(args.gold, reset_log=not args.append_log)


if __name__ == "__main__":
    main()
