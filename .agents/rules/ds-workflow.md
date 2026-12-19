# Regras do Projeto de Ciência de Dados (DS-AI Workflow)

1. **Dados e Medalhão leve:**
   - Nunca altere arquivos em `data/bronze/` (dados brutos imutáveis).
   - Use `data/silver/` (Parquet) apenas para limpeza **determinística linha a linha** (tipos, datas/fuso, nomes de colunas, deduplicação, joins seguros).
   - Use `data/gold/` (Parquet) para agregações *point-in-time* (sem olhar o futuro) e consolidação no grão da modelagem.
   - Em projetos simples de 1 único CSV limpo, leia direto de `data/bronze/` sem criar camadas artificiais.

2. **Fronteira anti-leakage (obrigatório em ML):**
   - Nunca faça imputação por média/mediana, scaling, encoding, seleção de features ou rebalanceamento antes do `train_test_split` (ou corte temporal).
   - Toda transformação que aprende parâmetros dos dados fica em `Pipeline` / `ColumnTransformer` dentro de `src/one_bank_churn/features.py`, com `fit()` **exclusivamente no treino**.
   - A otimização de limiar de decisão (threshold tuning) deve usar **predições out-of-fold (OOF) de `X_train`**, nunca `X_test`.

3. **Notebooks finos vs. `src/`:**
   - Toda lógica reutilizável (ETL, features, ROI, treino, inferência e helpers de visualização) vai em `src/one_bank_churn/` com testes em `tests/`.
   - Notebooks em `notebooks/` servem apenas para EDA, narrativa e avaliação, sempre seguindo a skill `jupytext-notebooks` (`.py` pareado com `.ipynb` e gráficos acompanhados de descrição calculada + tabela).

4. **Rastreamento estruturado de experimentos:**
   - Toda rodada de modelagem em `src/one_bank_churn/train.py` registra timestamp, modelo, conjunto de features, estratégia de split e métricas de CV/validação em `experiments/runs.jsonl`.

5. **Reprodutibilidade e segurança:**
   - Gerencie dependências via `pyproject.toml` e rode comandos com `uv run` / `uvx`.
   - Nunca commite dados (`data/`) nem segredos (`.env`).
