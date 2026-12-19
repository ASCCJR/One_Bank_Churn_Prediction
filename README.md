# One Bank — Previsão de Churn Bancário

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Package%20Manager-uv-DE5FE9?style=flat-square&logo=astral&logoColor=white" alt="uv">
  <img src="https://img.shields.io/badge/Notebooks-Jupytext%20py%3Apercent-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupytext">
  <img src="https://img.shields.io/badge/Model-XGBoost%20%2B%20SHAP-189FDD?style=flat-square&logo=xgboost&logoColor=white" alt="XGBoost">
  <img src="https://img.shields.io/badge/Tests-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="pytest">
</p>

<p align="center">
  <strong>Medalhão Leve (Bronze → Silver → Gold) · Anti-Leakage · Comparação Com vs. Sem SMOTE · Otimização de Limiar OOF · SHAP · Simulação de ROI · Fluxo Humano + IA (DS-AI Workflow)</strong>
</p>

---

## Resumo Executivo

> O modelo **XGBoost calibrado sem SMOTE** (`xgboost_unweighted`) liderou a validação cruzada estratificada (5-Fold CV: **`PR-AUC = 0,6927`**, **`ROC-AUC = 0,8601`**) e alcançou **`ROC-AUC = 0,8746`** e **`PR-AUC = 0,7245`** no conjunto de teste intocado (`n = 2.000`). Com limiar otimizado **exclusivamente via predições out-of-fold (OOF) no treino** (`thr = 0,06`, convergindo para o ótimo teórico de Bayes `150 / 2500`), a perda esperada cai de **-R$ 2.040.000** para **-R$ 1.263.700** — gerando **+R$ 776.300 em economia líquida** (ROI de **395,7%** sobre a campanha). Em um regime operacional de **capacidade restrita** (`thr = 0,30`, acionando apenas 23,2% da carteira), o modelo gera **+R$ 622.750** de economia líquida com **892,8% de ROI** por real investido.

| Cenário operacional (Teste intocado, `n = 2.000`) | Limiar | Abordados | Recall | Precision | Custo Campanha | Perda Total | Economia Líquida | ROI Campanha |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🔴 Sem modelo (reativo) | — | 0 (0%) | 0,0% | — | R$ 0 | -R$ 2.040.000 | R$ 0 | — |
| 🟢 Ótimo OOF irrestrito (automação digital) | `0.06` | 1.308 (65,4%) | **95,34%** | 29,74% | R$ 196.200 | **-R$ 1.263.700** | **+R$ 776.300** | 395,7% |
| 🔵 Capacidade restrita (contato humano) | `0.30` | 465 (23,2%) | 67,89% | **59,57%** | R$ 69.750 | -R$ 1.417.250 | +R$ 622.750 | **892,8%** |

*Premissas de negócio:* LTV médio = R$ 5.000 · Custo de retenção = R$ 150 · Taxa de sucesso = 50%.

| | |
| :---: | :---: |
| ![Otimização OOF e Matriz de Confusão](assets/confusion_matrix.png) | ![Impacto Financeiro na Mesma Base Contábil](assets/roi_chart.png) |
| Limiar escolhido via OOF no treino (teste preservado intocado) | Comparação na mesma base contábil (Perda Sem vs. Com Modelo) |

---

## Arquitetura do Pipeline

```mermaid
flowchart LR
    K["Kaggle Dataset<br/>(10.000 clientes)"] --> B["data/bronze/<br/>CSV imutável"]
    B --> S["data/silver/<br/>Limpo e tipado (Parquet)<br/>(mantém `complain` p/ auditoria)"]
    S --> G["data/gold/<br/>Sem IDs e sem `complain`<br/>(anti-leakage)"]
    G --> SP["Split 80/20 Estratificado<br/>X_test intocado"]
    SP --> CV["5-Fold CV + Tuning OOF<br/>ChurnFeatureEngineer + StandardScaler"]
    CV --> EXP["experiments/runs.jsonl<br/>+ final_report.json"]
    CV --> INF["src/one_bank_churn/predict.py<br/>Mesmo Pipeline do treino"]

    S -.->|"EDA"| NB1["notebooks/01_eda (.py ↔ .ipynb)"]
    EXP -.->|"Avaliação + SHAP + ROI"| NB2["notebooks/02_evaluation (.py ↔ .ipynb)"]
```

---

## Evolução da Arquitetura: Protótipo (v1) → Produção Modular (v2)

Este projeto começou como um protótipo exploratório em notebook único no Colab e foi refatorado para a arquitetura [**DS-AI Workflow**](https://github.com/ASCCJR/ds-ai-workflow) (fluxo híbrido Humano + IA com Jupytext, skills de auditoria e engenharia reproduzível). Os principais avanços obtidos na v2:

| Dimensão | Protótipo inicial (v1) | Arquitetura modular atual (v2) | Ganho prático |
| :--- | :--- | :--- | :--- |
| **Estrutura e reprodutibilidade** | Notebook monolítico (1,36 MB, 94 células) + `requirements.txt` | Pacote `src/one_bank_churn/`, `pyproject.toml` + `uv`, 2 notebooks finos Jupytext | Setup em 1 comando (`uv sync`), diff limpo no Git e zero duplicação |
| **Qualidade e testes** | Validação manual em células | Suíte `pytest` cobrindo ETL, anti-leakage, ROI e inferência + `ruff` | Proteção automática contra regressões e *data leakage* |
| **Pré-processamento e SMOTE** | `passthrough` numérico + SMOTE em todos os modelos | `StandardScaler` no `ColumnTransformer` + benchmark com vs. sem SMOTE | `LogisticRegression` subiu `+3,8 p.p.` em AUC; **XGBoost sem SMOTE** liderou e dispensou `imblearn` na inferência |
| **Otimização de limiar** | Régua fixa `0.30` avaliada no teste | Otimização **OOF em `X_train`** + tabela de dois regimes operacionais | Zero vazamento de validação e `+R$ 121k` de economia adicional no regime irrestrito |
| **Simulação de ROI** | Comparava perda total vs. ganho incremental | Ambos os cenários na **mesma base contábil** (perda residual + campanha) | Leitura executiva precisa de prejuízo total, economia líquida e ROI |
| **Inferência de produção** | Feature engineering duplicado fora do Pipeline | `ChurnFeatureEngineer` dentro do `Pipeline` salvo (`predict.py`) | Zero *training-serving skew*; aceita JSON bruto (`Card Type` ou `CardType`) |
| **Auditoria de notebooks** | 18 gráficos sem representação textual | Visualizações auditáveis (`viz.py`) + `read_outputs.py` (**0 avisos**) | Gráficos limpos para humanos e tabelas/métricas auditáveis em texto |

---

## Destaques Técnicos

### 1. Detecção de Data Leakage (`complain`) e Driver #1 (`num_of_products`)

Na camada `data/silver/`, `complain` apresenta correlação **`r = 0,9957`** com `exited` (99,51% de churn entre quem reclamou vs. 0,05% entre quem não reclamou), caracterizando registro simultâneo ao cancelamento. A camada `data/gold/` remove `complain` e identificadores antes do split. Além disso, a análise bivariada de `num_of_products` evidencia o padrão mais forte da base: clientes com 2 produtos têm apenas **7,6%** de churn, enquanto clientes com 3–4 produtos saltam para **82,7%–100%**.

| | |
| :---: | :---: |
| ![Auditoria de Data Leakage](assets/complain_leakage.png) | ![Taxa de Churn por Número de Produtos](assets/num_products_churn.png) |
| Evidência quantitativa do leakage em `complain` | Principal driver comportamental confirmado pelo SHAP |

### 2. Comparação de Modelos em 5-Fold CV (`experiments/runs.jsonl`)

Todos os 6 candidatos foram avaliados em uma única passada de `cross_validate` estratificado (`n = 8.000` treino), usando `PR-AUC` como critério principal para base desbalanceada (~20% churn):

| Modelo | CV PR-AUC | CV ROC-AUC | CV F1 | CV Recall | CV Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`xgboost_unweighted`** *(selecionado)* | **0.6927** | **0.8601** | 0.5755 | 0.4687 | **0.7456** |
| `xgboost_smote` | 0.6891 | 0.8576 | **0.6028** | 0.5356 | 0.6897 |
| `xgboost_balanced` | 0.6873 | 0.8571 | 0.6018 | 0.6883 | 0.5348 |
| `random_forest_balanced` | 0.6646 | 0.8517 | 0.6011 | 0.6871 | 0.5343 |
| `logistic_regression_scaled` | 0.5366 | 0.7898 | 0.5082 | **0.7184** | 0.3934 |
| `dummy_baseline` | 0.2037 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |

### 3. Interpretabilidade Global (SHAP)

![SHAP Feature Importance](assets/shap_importance.png)

As 3 variáveis mais influentes concentram **53,4%** da importância global: `num_of_products` (21,6%), `age` (20,6%) e `is_active_member` (11,2%), seguidas por `geography_Germany` (5,9%) e a feature criada `credit_score_given_age` (5,8%).

---

## Estrutura do Projeto

```text
One_Bank_Churn_Prediction/
├── .agents/
│   ├── rules/ds-workflow.md                  # Regras anti-leakage, Medalhão e src/ vs notebooks/
│   └── skills/jupytext-notebooks/
│       ├── SKILL.md                          # Fluxo Jupytext + visualizações auditáveis em texto
│       └── scripts/
│           ├── read_outputs.py               # Auditoria limpa de .ipynb (sem JSON/base64)
│           └── profile_data.py               # Perfilamento rápido de CSV/Parquet
├── assets/                                   # Gráficos exportados pelos notebooks
├── data/                                     # Camadas Medalhão (.gitignore; rebaixável via ETL)
│   ├── bronze/                               # Customer-Churn-Records.csv (imutável)
│   ├── silver/                               # churn_clean.parquet (com `complain` p/ EDA)
│   └── gold/                                 # churn_modeling.parquet (sem IDs e sem `complain`)
├── docs/ENTENDENDO_O_PROJETO.md              # Documentação conceitual detalhada
├── experiments/
│   ├── runs.jsonl                            # Log estruturado das 6 rodadas em CV
│   └── final_report.json                     # Métricas finais, limiar OOF e impacto financeiro
├── notebooks/                                # Notebooks finos pareados (Jupytext py:percent)
│   ├── 01_eda.py / 01_eda.ipynb              # 0 erros · 0 gráficos sem texto
│   └── 02_evaluation.py / 02_evaluation.ipynb
├── src/one_bank_churn/
│   ├── etl.py                                # Download Kaggle + Bronze -> Silver -> Gold
│   ├── features.py                           # ChurnFeatureEngineer + ColumnTransformer
│   ├── roi.py                                # Contabilidade consistente + otimização OOF
│   ├── experiments.py                        # Leitura/escrita de runs.jsonl
│   ├── train.py                              # CV, tuning OOF, avaliação teste, SHAP e exportação
│   ├── predict.py                            # Inferência JSON usando o mesmo Pipeline
│   └── viz.py                                # Visualizações auditáveis (gráfico + resumo + tabela)
├── tests/test_churn_pipeline.py              # Testes de ETL, anti-leakage, ROI e inferência
├── pyproject.toml
└── .python-version
```

---

## Como Reproduzir com `uv`

Dataset público: [Bank Customer Churn — Kaggle](https://www.kaggle.com/datasets/radheshyamkollipara/bank-customer-churn) (baixado automaticamente via `kagglehub`, sem credenciais).

```bash
# 1. Instalar dependências (Python 3.12)
uv sync

# 2. Executar ETL (Bronze -> Silver -> Gold)
uv run python -m one_bank_churn.etl

# 3. Treinar, comparar modelos em CV, otimizar limiar OOF e gerar relatórios
uv run python -m one_bank_churn.train

# 4. Executar notebooks em kernel limpo e auditar saídas
uv run jupytext --from py:percent --to notebook --set-kernel python3 --execute notebooks/01_eda.py
uv run jupytext --from py:percent --to notebook --set-kernel python3 --execute notebooks/02_evaluation.py
uv run .agents/skills/jupytext-notebooks/scripts/read_outputs.py notebooks

# 5. Rodar testes e lint
uv run pytest -v
uv run ruff check src tests notebooks
```

### Exemplo de Inferência (Produção)

```python
from one_bank_churn.predict import predict_customer

cliente = {
    "CreditScore": 350, "Geography": "Germany", "Gender": "Female",
    "Age": 55, "Tenure": 1, "Balance": 150000.00, "NumOfProducts": 1,
    "HasCrCard": 1, "IsActiveMember": 0, "EstimatedSalary": 50000.00,
    "Satisfaction Score": 1, "Point Earned": 200, "CardType": "GOLD",
}
print(predict_customer(cliente))
# {'model': 'xgboost_unweighted', 'churn_probability': 0.91, 'threshold': 0.06, 'alert': True, 'decision': 'ALERTA: RISCO DE CHURN'}
```

---

## Documentação Complementar

- [docs/ENTENDENDO_O_PROJETO.md](docs/ENTENDENDO_O_PROJETO.md) — guia conceitual das etapas de negócio e modelagem
- [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) — análise exploratória e auditoria de leakage
- [notebooks/02_evaluation.ipynb](notebooks/02_evaluation.ipynb) — comparação de modelos, OOF, ROI e SHAP

---

## Autores

- **Antonio Sergio Castro de Carvalho Junior** ([@ASCCJR](https://github.com/ASCCJR))
- **Pedro Camargo** ([@Pdrnho](https://github.com/Pdrnho))
