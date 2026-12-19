# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # 02. Avaliação de Modelos, SHAP, ROI Corrigido e Simulação de Produção
#
# Notebook fino que consome os artefatos produzidos por `src/one_bank_churn/train.py`:
# - Comparação honesta em 5-fold CV (`experiments/runs.jsonl`), incluindo **com vs. sem SMOTE** e `StandardScaler`.
# - Otimização de limiar feita **exclusivamente em predições OOF de `X_train`** (zero leakage do conjunto de teste).
# - Simulação financeira na **mesma base contábil** (Perda Sem Modelo vs. Perda Com Modelo → Economia Líquida Real).
# - Interpretabilidade SHAP global e teste de inferência usando o **mesmo Pipeline** do treino.

# %%
import json

import matplotlib.pyplot as plt
import pandas as pd

from one_bank_churn import ASSETS_DIR, EXPERIMENTS_DIR
from one_bank_churn.experiments import load_runs
from one_bank_churn.predict import predict_customer
from one_bank_churn.roi import BusinessImpact
from one_bank_churn.train import train_and_evaluate
from one_bank_churn.viz import (
    plot_roi_comparison,
    plot_shap_importance,
    plot_threshold_and_confusion,
)

report_path = EXPERIMENTS_DIR / "final_report.json"
if not report_path.is_file():
    train_and_evaluate(reset_log=True)

report = json.loads(report_path.read_text(encoding="utf-8"))
runs_df = load_runs()
oof_curve = pd.read_parquet(EXPERIMENTS_DIR / "threshold_oof_curve.parquet")
shap_df = pd.read_parquet(EXPERIMENTS_DIR / "shap_summary.parquet")
impact = BusinessImpact(**report["test_business_impact"])

print(f"Modelo selecionado: `{report['selected_model']}` ({report['selection_criterion']})")
print(f"Threshold ótimo (OOF em X_train): {report['optimal_threshold_oof']:.2f}")
print(f"Métricas no teste intocado (n={impact.n_clients:,}): {report['test_metrics']}")

# %% [markdown]
# ## 1. Comparação de Modelos em Validação Cruzada (5-Fold Estratificada)

# %%
comp = (
    runs_df[
        [
            "model",
            "metrics_cv_pr_auc",
            "metrics_cv_roc_auc",
            "metrics_cv_f1",
            "metrics_cv_recall",
            "metrics_cv_precision",
        ]
    ]
    .rename(
        columns={
            "metrics_cv_pr_auc": "cv_pr_auc",
            "metrics_cv_roc_auc": "cv_roc_auc",
            "metrics_cv_f1": "cv_f1",
            "metrics_cv_recall": "cv_recall",
            "metrics_cv_precision": "cv_precision",
        }
    )
    .sort_values(["cv_pr_auc", "cv_roc_auc"], ascending=False)
    .reset_index(drop=True)
)

fig, ax = plt.subplots(figsize=(9.0, 4.2))
x = range(len(comp))
ax.bar([i - 0.18 for i in x], comp["cv_roc_auc"], width=0.35, label="CV ROC-AUC", color="#2563EB")
ax.bar([i + 0.18 for i in x], comp["cv_pr_auc"], width=0.35, label="CV PR-AUC", color="#059669")
ax.set_xticks(list(x), labels=comp["model"], rotation=18, ha="right")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Métrica (0–1)")
ax.set_title("Comparação 5-Fold CV (Com vs. Sem SMOTE e Com StandardScaler)")
ax.legend()
ax.yaxis.grid(alpha=0.3, linestyle="--")
ax.set_axisbelow(True)
fig.tight_layout()
plt.show()

best = comp.iloc[0]
smote_row = comp.loc[comp["model"] == "xgboost_smote"].iloc[0]
print(
    f"Descrição calculada: Entre {len(comp)} candidatos em 5-fold CV, `{best['model']}` "
    f"liderou com PR-AUC={best['cv_pr_auc']:.4f} e ROC-AUC={best['cv_roc_auc']:.4f} "
    f"(vs. `xgboost_smote`: PR-AUC={smote_row['cv_pr_auc']:.4f}, ROC-AUC={smote_row['cv_roc_auc']:.4f})."
)
print(comp.to_string(index=False))

# %% [markdown]
# ## 2. Curva de Otimização OOF e Matriz de Confusão no Teste Intocado

# %%
_ = plot_threshold_and_confusion(
    oof_curve,
    impact,
    model_name=report["selected_model"],
    save_path=ASSETS_DIR / "confusion_matrix.png",
)

# %% [markdown]
# ## 3. Impacto Financeiro na Mesma Base Contábil (ROI Corrigido)

# %%
_ = plot_roi_comparison(impact, save_path=ASSETS_DIR / "roi_chart.png")

impact_030 = BusinessImpact(**report["test_business_impact_thr_030"])
scenarios_df = pd.DataFrame(
    [
        {
            "cenario": f"Ótimo OOF irrestrito (thr={impact.threshold:.2f}, ótimo teórico de Bayes)",
            "abordados_n": impact.alerted_clients,
            "abordados_%": round(impact.alerted_clients / impact.n_clients * 100, 1),
            "recall_%": round(impact.recall * 100, 2),
            "precision_%": round(impact.precision * 100, 2),
            "custo_campanha_brl": impact.campaign_cost,
            "economia_liquida_brl": impact.net_savings,
            "roi_campanha_%": impact.campaign_roi_pct,
        },
        {
            "cenario": "Capacidade restrita / contato humano (thr=0.30)",
            "abordados_n": impact_030.alerted_clients,
            "abordados_%": round(impact_030.alerted_clients / impact_030.n_clients * 100, 1),
            "recall_%": round(impact_030.recall * 100, 2),
            "precision_%": round(impact_030.precision * 100, 2),
            "custo_campanha_brl": impact_030.campaign_cost,
            "economia_liquida_brl": impact_030.net_savings,
            "roi_campanha_%": impact_030.campaign_roi_pct,
        },
    ]
)
print("\nComparação operacional (Orçamento irrestrito vs. Capacidade restrita):")
print(scenarios_df.to_string(index=False))

# %% [markdown]
# ## 4. Interpretabilidade Global (SHAP)

# %%
_ = plot_shap_importance(shap_df, top_n=12, save_path=ASSETS_DIR / "shap_importance.png")

# %% [markdown]
# ## 5. Simulação de Produção (sem duplicar Feature Engineering)
#
# `predict_customer` aceita JSON bruto (inclusive com `"CardType"` sem espaço) e passa direto pelo **mesmo Pipeline** salvo no treino.

# %%
cliente_risco = {
    "CreditScore": 350,
    "Geography": "Germany",
    "Gender": "Female",
    "Age": 55,
    "Tenure": 1,
    "Balance": 150000.00,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 0,
    "EstimatedSalary": 50000.00,
    "Satisfaction Score": 1,
    "Point Earned": 200,
    "CardType": "GOLD",
}

cliente_seguro = {
    "CreditScore": 760,
    "Geography": "France",
    "Gender": "Male",
    "Age": 33,
    "Tenure": 6,
    "Balance": 45000.00,
    "NumOfProducts": 2,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 95000.00,
    "Satisfaction Score": 4,
    "Point Earned": 680,
    "Card Type": "DIAMOND",
}

res_risco = predict_customer(cliente_risco)
res_seguro = predict_customer(cliente_seguro)
print("Cliente alto risco :", res_risco)
print("Cliente baixo risco:", res_seguro)
