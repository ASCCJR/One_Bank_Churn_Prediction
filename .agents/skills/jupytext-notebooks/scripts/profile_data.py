#!/usr/bin/env python3
"""Perfilamento rápido de CSV/Parquet em texto limpo para auditoria da IA.

Exibe dimensões, duplicatas, tipos, nulos, cardinalidade, alertas automáticos
(colunas constantes, possíveis IDs, muitos nulos), resumo numérico e balanço
da variável alvo — sem abrir notebook só para inspecionar o arquivo.

Exemplo:
    uv run .agents/skills/jupytext-notebooks/scripts/profile_data.py data/silver/churn_clean.parquet --target churn
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def load_dataset(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    raise ValueError(f"Formato não suportado: {suffix!r}. Use .csv, .parquet, .json ou .jsonl.")


def profile_dataframe(df: pd.DataFrame, *, source: Path, target: str | None = None, top_k: int = 5) -> None:
    n_rows, n_cols = df.shape
    size_kb = source.stat().st_size / 1024
    dup_rows = int(df.duplicated().sum())
    dup_pct = (dup_rows / n_rows * 100) if n_rows else 0.0

    print("=" * 80)
    print(f"DATASET: {source} ({size_kb:.1f} KB)")
    print("=" * 80)
    print(f"Dimensões : {n_rows:,} linhas x {n_cols} colunas")
    print(f"Duplicatas: {dup_rows:,} ({dup_pct:.2f}%)")

    rows = []
    for col in df.columns:
        series = df[col]
        nulls = int(series.isna().sum())
        null_pct = (nulls / n_rows * 100) if n_rows else 0.0
        n_unique = int(series.nunique(dropna=True))

        flags: list[str] = []
        if nulls == n_rows and n_rows > 0:
            flags.append("ALL_NULL")
        elif null_pct >= 30.0:
            flags.append("HIGH_NULLS")
        if n_unique <= 1 and n_rows > 0:
            flags.append("CONSTANT")
        elif n_rows >= 20 and n_unique == n_rows - nulls and not pd.api.types.is_float_dtype(series):
            flags.append("POSSIBLE_ID")

        rows.append(
            {
                "coluna": col,
                "dtype": str(series.dtype),
                "nulos": nulls,
                "nulos_%": round(null_pct, 1),
                "unicos": n_unique,
                "alertas": ", ".join(flags) if flags else "-",
            }
        )

    schema_df = pd.DataFrame(rows)
    print("\n--- Schema e qualidade ---")
    print(schema_df.to_string(index=False))

    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if num_cols:
        desc = df[num_cols].describe(percentiles=[0.25, 0.5, 0.75]).T[
            ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
        ]
        print("\n--- Resumo numérico ---")
        print(desc.round(3).to_string())

    cat_cols = [c for c in df.columns if c not in num_cols]
    if cat_cols:
        print(f"\n--- Top {top_k} valores (colunas não numéricas) ---")
        for col in cat_cols:
            vc = df[col].value_counts(dropna=False).head(top_k)
            formatted = ", ".join(
                f"{idx!r}: {cnt} ({cnt / n_rows * 100:.1f}%)" for idx, cnt in vc.items()
            )
            print(f"  {col}: {formatted}")

    if target:
        print(f"\n--- Balanço da variável alvo: `{target}` ---")
        if target not in df.columns:
            print(f"[ERRO] Coluna alvo '{target}' não encontrada no dataset.")
        else:
            vc = df[target].value_counts(dropna=False)
            target_df = pd.DataFrame(
                {
                    "valor": vc.index,
                    "contagem": vc.values,
                    "proporcao_%": (vc.values / n_rows * 100).round(2) if n_rows else 0.0,
                }
            )
            print(target_df.to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass

    parser = argparse.ArgumentParser(description="Perfilamento rápido de dataset em texto para IA.")
    parser.add_argument("path", help="Caminho do arquivo .csv, .parquet, .json ou .jsonl.")
    parser.add_argument("--target", default=None, help="Nome da coluna alvo para checar desbalanceamento.")
    parser.add_argument("--top-k", type=int, default=5, help="Número de categorias exibidas por coluna.")
    args = parser.parse_args(argv)

    source = Path(args.path)
    if not source.is_file():
        print(f"[ERRO] Arquivo não encontrado: {source}")
        return 1

    df = load_dataset(source)
    profile_dataframe(df, source=source, target=args.target, top_k=args.top_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
