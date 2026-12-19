---
name: jupytext-notebooks
description: >-
  Crie, edite, sincronize, execute ou audite notebooks Python/Colab usando
  Jupytext (py:percent), scripts/read_outputs.py e scripts/profile_data.py. Use
  em análises exploratórias (EDA), experimentos de ML e relatórios reproduzíveis
  locais (uv/python) ou no Google Colab, garantindo visualizações e saídas
  auditáveis em texto.
---

# Notebooks com Jupytext e Auditoria de Saídas

## 1. Ambiente (`uv`, Python local ou Colab)

Não assuma que `python` está no `PATH` (especialmente no Windows com `uv`). Prefira o ambiente do projeto:

- **No projeto com `uv`:** `uv run jupytext ...` e `uv run python ...`
- **Sem venv instalado:** `uvx jupytext ...` e `uv run ...`
- **Com venv / Python local:** `python -m jupytext ...` e `python ...`

## 2. Fluxo `.py` (IA) ↔ `.ipynb` (Humano / Colab)

A IA sempre edita o `.py` em `py:percent` (`# %%` código, `# %% [markdown]` narrativa) e sincroniza o `.ipynb` para visualização e gráficos.

- **Notebooks finos:** lógica reutilizável (ETL, features, métricas, treino, helpers de gráfico) fica em `src/`. O notebook importa de `src/`, gera visualizações e documenta decisões.
- **Execução local (padrão para dados tabulares):**
  ```text
  uv run jupytext --from py:percent --to notebook --set-kernel python3 --execute notebooks/01_eda.py
  ```
- **Notebook no Google Colab (extensão da IDE ou Web):**
  - Sincronize preservando outputs/metadados (nunca use `--to notebook` puro quando quiser preservar outputs do Colab):
    ```text
    uv run jupytext --sync notebooks/01_eda.py
    ```
  - Para segredos no Colab, resolva em cascata: `os.environ` → `.env` local → `google.colab.userdata` (Colab Web) → `getpass.getpass()` gravando apenas em `os.environ` (fallback para a extensão do Colab na IDE, que não lê `.env` local e pode dar `TimeoutException` em `userdata.get()`).
- **Auditoria obrigatória após executar:** rode [`scripts/read_outputs.py`](./scripts/read_outputs.py) para verificar erros, resultados e garantir 0 células visuais sem descrição textual.

## 3. Scripts auxiliares da skill

### Auditar outputs de `.ipynb` — [`scripts/read_outputs.py`](./scripts/read_outputs.py)
Lê outputs, limpa códigos ANSI e detecta gráficos sem descrição textual — sem abrir JSON grande nem imagens base64:
```text
uv run .agents/skills/jupytext-notebooks/scripts/read_outputs.py notebooks/01_eda.ipynb
uv run .agents/skills/jupytext-notebooks/scripts/read_outputs.py notebooks/ --errors-only
uv run .agents/skills/jupytext-notebooks/scripts/read_outputs.py notebooks/01_eda.ipynb --cell 2,5 --with-code
```

### Perfilar dataset antes da EDA — [`scripts/profile_data.py`](./scripts/profile_data.py)
Inspeciona CSV ou Parquet no terminal em segundos (`shape`, dtypes, nulos, duplicatas, alertas de ID/constante, resumo numérico e balanço da variável alvo):
```text
uv run .agents/skills/jupytext-notebooks/scripts/profile_data.py data/silver/churn_clean.parquet --target churn
```

## 4. Visualizações auditáveis em texto (gráfico + resumo + tabela)

### Quando o notebook gerar gráficos ou figuras

Derive o gráfico, a descrição e a tabela da mesma seleção/agregação e exiba-os na mesma célula, nessa ordem (use os helpers de `src/one_bank_churn/viz.py` sempre que possível):

- **Gráfico:** eixos, unidades, título e legenda claros.
- **Descrição calculada:** principais comparações, valores, recorte e denominador formatados em execução (`print` ou `IPython.display.Markdown`).
- **Tabela gerada:** valores que sustentam a leitura do gráfico em formato textual (para séries longas, mostre resumo/amostra e indique como acessar o todo).

Se `read_outputs.py` reportar `[AVISO]` de célula visual sem texto, complete a célula antes de concluir.
