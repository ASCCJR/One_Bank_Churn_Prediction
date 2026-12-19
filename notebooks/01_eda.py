# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # 01. Análise Exploratória de Dados (EDA) — One Bank Churn
#
# Notebook fino no fluxo **DS-AI Workflow**:
# - Lê a camada **`data/silver/churn_clean.parquet`** (limpeza determinística linha a linha; mantém `complain` apenas para auditar e comprovar o *data leakage*).
# - Todos os gráficos usam `src/one_bank_churn/viz.py` para gerar visualizações auditáveis em texto (**gráfico + resumo calculado + tabela** na mesma célula), sem recorte silencioso de `p99` nos boxplots e com eixos corretos.
# - Audite as saídas em texto limpo com:
#   `uv run .agents/skills/jupytext-notebooks/scripts/read_outputs.py notebooks/01_eda.ipynb`

# %%
import pandas as pd

from one_bank_churn import ASSETS_DIR, DATA_DIR
from one_bank_churn.etl import run_etl
from one_bank_churn.viz import (
    plot_churn_rate_by_category,
    plot_complain_leakage,
    plot_numeric_by_churn,
)

silver_path = DATA_DIR / "silver" / "churn_clean.parquet"
if not silver_path.is_file():
    run_etl(download_if_missing=True)

df = pd.read_parquet(silver_path)
print(f"Base Silver: {df.shape[0]:,} linhas x {df.shape[1]} colunas | Nulos totais: {int(df.isna().sum().sum())}")
print(f"Taxa geral de churn (`exited=1`): {df['exited'].mean() * 100:.2f}% ({int(df['exited'].sum()):,} clientes)")
print("\nCorrelação linear com `exited` (top numéricas):")
num_corr = df.select_dtypes("number").corr()["exited"].drop("exited").sort_values(ascending=False)
print(num_corr.round(4).to_frame("corr_exited").to_string())

# %% [markdown]
# ## 1. Auditoria de Data Leakage (`complain` vs. `exited`)
#
# A variável `complain` registra reclamações quase 1:1 com o cancelamento. Na camada **`data/gold/`** ela é removida antes da modelagem para evitar um modelo artificialmente inflado.

# %%
_ = plot_complain_leakage(df, save_path=ASSETS_DIR / "complain_leakage.png")

# %% [markdown]
# ## 2. Hipótese: Número de Produtos (`num_of_products`) vs. Churn
#
# Na v1 essa bivariada havia ficado de fora da EDA, mas é um dos padrões mais fortes desta base (clientes com 3 ou 4 produtos apresentam taxas extremas de saída).

# %%
_ = plot_churn_rate_by_category(
    df,
    "num_of_products",
    title="Taxa de Churn por Número de Produtos Contratados",
    save_path=ASSETS_DIR / "num_products_churn.png",
)

# %% [markdown]
# ## 3. Hipóteses Categóricas: País, Membro Ativo e Gênero

# %%
_ = plot_churn_rate_by_category(
    df,
    "geography",
    title="Taxa de Churn por Localização Geográfica",
    labels_map={"France": "França", "Germany": "Alemanha", "Spain": "Espanha"},
)

# %%
_ = plot_churn_rate_by_category(
    df,
    "is_active_member",
    title="Taxa de Churn por Status de Membro Ativo",
    labels_map={0: "Inativo (0)", 1: "Ativo (1)"},
)

# %%
_ = plot_churn_rate_by_category(
    df,
    "gender",
    title="Taxa de Churn por Gênero",
    labels_map={"Female": "Feminino", "Male": "Masculino"},
)

# %% [markdown]
# ## 4. Hipóteses Numéricas (distribuição completa, sem recorte de `p99`): Idade e Saldo

# %%
_ = plot_numeric_by_churn(df, "age", unit="anos", title="Distribuição de Idade por Churn")

# %%
_ = plot_numeric_by_churn(df, "balance", unit="R$", title="Distribuição de Saldo em Conta por Churn")

# %% [markdown]
# ## 5. Síntese da EDA
#
# - **Data Leakage confirmado:** `complain` (`r = 0,9957`) é removida em `data/gold/churn_modeling.parquet`.
# - **Principais drivers de risco:** `num_of_products` (3–4 produtos com churn extremo; 2 produtos com menor risco), `age` (clientes mais velhos saem mais), `geography` (Alemanha ~2× o churn de França/Espanha), `is_active_member=0` e `balance` elevado.
# - **Próximo passo:** executar `uv run python -m one_bank_churn.train` e auditar resultados, SHAP e ROI em `notebooks/02_evaluation.ipynb`.
