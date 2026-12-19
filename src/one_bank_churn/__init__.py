"""One Bank Churn Prediction — arquitetura modular DS-AI Workflow."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"

__all__ = ["ASSETS_DIR", "DATA_DIR", "EXPERIMENTS_DIR", "MODELS_DIR", "PROJECT_ROOT"]
