"""Registro e leitura estruturada de experimentos em `experiments/runs.jsonl`."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from one_bank_churn import EXPERIMENTS_DIR


def log_run(
    *,
    model: str,
    split: str,
    metrics: dict[str, float],
    params: dict[str, Any] | None = None,
    notes: str = "",
    runs_path: Path | None = None,
) -> dict[str, Any]:
    """Grava 1 linha JSON com os resultados de um experimento em `experiments/runs.jsonl`."""
    dest = runs_path or (EXPERIMENTS_DIR / "runs.jsonl")
    dest.parent.mkdir(parents=True, exist_ok=True)

    record: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model,
        "split": split,
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "params": params or {},
        "notes": notes,
    }
    with dest.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_runs(runs_path: Path | None = None) -> pd.DataFrame:
    """Lê `experiments/runs.jsonl` em um DataFrame normalizado."""
    src = runs_path or (EXPERIMENTS_DIR / "runs.jsonl")
    if not src.is_file():
        return pd.DataFrame()

    rows = [
        json.loads(line)
        for line in src.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        return pd.DataFrame()
    return pd.json_normalize(rows, sep="_")
