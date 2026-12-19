"""Inferência de produção usando exatamente o mesmo Pipeline e limiar do treino."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from one_bank_churn import MODELS_DIR


def load_model_bundle(model_path: Path | None = None) -> dict[str, Any]:
    """Carrega o bundle salvo (pipeline + limiar ótimo OOF + metadados)."""
    path = model_path or (MODELS_DIR / "churn_pipeline_v2.joblib")
    if not path.is_file():
        raise FileNotFoundError(
            f"Artefato de modelo não encontrado em {path}. Execute `uv run python -m one_bank_churn.train`."
        )
    return joblib.load(path)


def predict_customer(
    payload: dict[str, Any],
    *,
    bundle: dict[str, Any] | None = None,
    model_path: Path | None = None,
    threshold_override: float | None = None,
) -> dict[str, Any]:
    """Recebe JSON bruto (aceita nomes originais ou snake_case) e retorna probabilidade e alerta."""
    loaded = bundle if bundle is not None else load_model_bundle(model_path)
    pipeline = loaded["pipeline"]
    threshold = float(threshold_override if threshold_override is not None else loaded["optimal_threshold"])

    df_input = pd.DataFrame([payload])
    prob = float(pipeline.predict_proba(df_input)[0, 1])
    is_risk = prob >= threshold
    return {
        "model": loaded["model_name"],
        "churn_probability": round(prob, 4),
        "threshold": round(threshold, 4),
        "alert": is_risk,
        "decision": "ALERTA: RISCO DE CHURN" if is_risk else "Cliente Seguro",
    }
