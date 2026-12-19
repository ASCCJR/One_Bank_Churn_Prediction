"""ETL determinístico (Medalhão leve: Bronze -> Silver -> Gold) para o One Bank Churn.

- Bronze (`data/bronze/Customer-Churn-Records.csv`): cópia imutável do dataset público do Kaggle.
- Silver (`data/silver/churn_clean.parquet`): limpeza linha a linha, nomes padronizados em
  snake_case e tipos consistentes. Mantém `complain` apenas para auditoria de data leakage na EDA.
- Gold (`data/gold/churn_modeling.parquet`): tabela pronta para modelagem sem IDs e sem `complain`
  (leakage com correlação 0,9957 com `exited`).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import kagglehub
import pandas as pd

from one_bank_churn import DATA_DIR

KAGGLE_DATASET_SLUG = "radheshyamkollipara/bank-customer-churn"
RAW_FILENAME = "Customer-Churn-Records.csv"

COLUMN_RENAME_MAP = {
    "RowNumber": "row_number",
    "CustomerId": "customer_id",
    "Surname": "surname",
    "CreditScore": "credit_score",
    "Geography": "geography",
    "Gender": "gender",
    "Age": "age",
    "Tenure": "tenure",
    "Balance": "balance",
    "NumOfProducts": "num_of_products",
    "HasCrCard": "has_cr_card",
    "IsActiveMember": "is_active_member",
    "EstimatedSalary": "estimated_salary",
    "Exited": "exited",
    "Complain": "complain",
    "Satisfaction Score": "satisfaction_score",
    "Card Type": "card_type",
    "CardType": "card_type",
    "Point Earned": "point_earned",
}

DROP_FOR_MODELING = ["row_number", "customer_id", "surname", "complain"]


def download_bronze(dest_path: Path | None = None, *, force: bool = False) -> Path:
    """Baixa o dataset público do Kaggle via `kagglehub` para `data/bronze/`."""
    target = dest_path or (DATA_DIR / "bronze" / RAW_FILENAME)
    if target.is_file() and not force:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    cached_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET_SLUG))
    source_csv = cached_dir / RAW_FILENAME
    if not source_csv.is_file():
        raise FileNotFoundError(f"Arquivo esperado não encontrado no cache Kaggle: {source_csv}")

    shutil.copy2(source_csv, target)
    return target


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza nomes das colunas originais (inclusive aliases de JSON) para snake_case."""
    out = df.copy()
    renamed = {}
    for col in out.columns:
        stripped = str(col).strip()
        if stripped in COLUMN_RENAME_MAP:
            renamed[col] = COLUMN_RENAME_MAP[stripped]
        else:
            renamed[col] = stripped.lower().replace(" ", "_").replace("-", "_")
    return out.rename(columns=renamed)


def build_silver(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Limpeza determinística linha a linha (sem estatísticas globais)."""
    df = normalize_column_names(raw_df)

    for col in ("geography", "gender"):
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip().str.title()

    if "card_type" in df.columns:
        df["card_type"] = df["card_type"].astype("string").str.strip().str.upper()

    for col in ("balance", "estimated_salary"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    int_cols = [
        "row_number",
        "customer_id",
        "credit_score",
        "age",
        "tenure",
        "num_of_products",
        "has_cr_card",
        "is_active_member",
        "exited",
        "complain",
        "satisfaction_score",
        "point_earned",
    ]
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.drop_duplicates().reset_index(drop=True)


def build_gold(silver_df: pd.DataFrame) -> pd.DataFrame:
    """Remove identificadores e `complain` (data leakage) deixando a base pronta para split/ML."""
    drop_present = [col for col in DROP_FOR_MODELING if col in silver_df.columns]
    return silver_df.drop(columns=drop_present).reset_index(drop=True)


def run_etl(
    bronze_path: Path | None = None,
    *,
    silver_path: Path | None = None,
    gold_path: Path | None = None,
    download_if_missing: bool = True,
) -> dict[str, Path | int]:
    """Executa Bronze -> Silver -> Gold salvando camadas limpas em Parquet."""
    src = bronze_path or (DATA_DIR / "bronze" / RAW_FILENAME)
    if not src.is_file():
        if download_if_missing:
            download_bronze(src)
        else:
            raise FileNotFoundError(f"Arquivo Bronze não encontrado: {src}")

    silver_dest = silver_path or (DATA_DIR / "silver" / "churn_clean.parquet")
    gold_dest = gold_path or (DATA_DIR / "gold" / "churn_modeling.parquet")
    silver_dest.parent.mkdir(parents=True, exist_ok=True)
    gold_dest.parent.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(src)
    silver_df = build_silver(raw_df)
    gold_df = build_gold(silver_df)

    silver_df.to_parquet(silver_dest, index=False)
    gold_df.to_parquet(gold_dest, index=False)

    complain_corr = (
        float(silver_df["complain"].corr(silver_df["exited"]))
        if {"complain", "exited"}.issubset(silver_df.columns)
        else None
    )
    summary: dict[str, Path | int] = {
        "bronze_rows": len(raw_df),
        "silver_rows": len(silver_df),
        "gold_rows": len(gold_df),
        "gold_cols": gold_df.shape[1],
        "silver_path": silver_dest,
        "gold_path": gold_dest,
    }
    corr_msg = f" | correlação `complain` removida={complain_corr:.4f}" if complain_corr is not None else ""
    print(
        f"ETL concluído | Bronze: {len(raw_df):,} -> Silver: {len(silver_df):,} -> "
        f"Gold: {len(gold_df):,} linhas x {gold_df.shape[1]} colunas{corr_msg}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Executa ETL Bronze -> Silver -> Gold (One Bank Churn).")
    parser.add_argument("--bronze", type=Path, default=None, help="Caminho opcional do CSV bruto.")
    parser.add_argument("--no-download", action="store_true", help="Não baixa automaticamente do Kaggle.")
    args = parser.parse_args()
    run_etl(args.bronze, download_if_missing=not args.no_download)


if __name__ == "__main__":
    main()
