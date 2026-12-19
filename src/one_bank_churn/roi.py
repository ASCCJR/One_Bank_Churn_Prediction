"""Simulação financeira (ROI) com contabilidade consistente e tuning de limiar OOF.

Corrige o erro contábil da v1: ambos os cenários (Sem Modelo vs. Com Modelo)
agora são expressos na MESMA base financeira:
- Perda Sem Modelo: -(TP + FN) * LTV
- Perda Com Modelo: -(FN * LTV + TP * (1 - taxa_sucesso) * LTV + (TP + FP) * custo_campanha)
- Economia Líquida Gerada (ganho incremental): Perda Com Modelo - Perda Sem Modelo
  = TP * taxa_sucesso * LTV - (TP + FP) * custo_campanha
- ROI da Campanha (%): (Economia Líquida / Custo da Campanha) * 100
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

DEFAULT_LTV = 5000.0
DEFAULT_RETENTION_COST = 150.0
DEFAULT_SUCCESS_RATE = 0.50


@dataclass(frozen=True)
class BusinessImpact:
    n_clients: int
    threshold: float
    tn: int
    fp: int
    fn: int
    tp: int
    recall: float
    precision: float
    f1: float
    alerted_clients: int
    expected_saved_clients: float
    loss_without_model: float
    residual_churn_loss: float
    campaign_cost: float
    loss_with_model: float
    net_savings: float
    campaign_roi_pct: float

    def to_dict(self) -> dict:
        return asdict(self)


def simulate_business_impact(
    y_true: pd.Series | np.ndarray,
    y_prob: pd.Series | np.ndarray,
    *,
    threshold: float,
    ltv: float = DEFAULT_LTV,
    retention_cost: float = DEFAULT_RETENTION_COST,
    success_rate: float = DEFAULT_SUCCESS_RATE,
) -> BusinessImpact:
    """Calcula impacto financeiro consistente na mesma base contábil."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    y_hat = (y_p >= threshold).astype(int)

    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_t, y_hat, labels=[0, 1]).ravel())

    alerted = tp + fp
    expected_saved = tp * success_rate

    # Cenário A (inerte): perde 100% dos churners (TP + FN)
    loss_without_model = (tp + fn) * ltv

    # Cenário B (com modelo): perde FN + parcela não retida dos TP + custo da campanha
    residual_churn_loss = (fn + tp * (1.0 - success_rate)) * ltv
    campaign_cost = alerted * retention_cost
    loss_with_model = residual_churn_loss + campaign_cost

    # Ganho incremental líquido = redução real do prejuízo
    net_savings = loss_without_model - loss_with_model
    campaign_roi_pct = (net_savings / campaign_cost * 100.0) if campaign_cost > 0 else 0.0

    return BusinessImpact(
        n_clients=len(y_t),
        threshold=round(float(threshold), 4),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        recall=round(float(recall_score(y_t, y_hat, zero_division=0)), 4),
        precision=round(float(precision_score(y_t, y_hat, zero_division=0)), 4),
        f1=round(float(f1_score(y_t, y_hat, zero_division=0)), 4),
        alerted_clients=alerted,
        expected_saved_clients=round(expected_saved, 2),
        loss_without_model=round(loss_without_model, 2),
        residual_churn_loss=round(residual_churn_loss, 2),
        campaign_cost=round(campaign_cost, 2),
        loss_with_model=round(loss_with_model, 2),
        net_savings=round(net_savings, 2),
        campaign_roi_pct=round(campaign_roi_pct, 2),
    )


def optimize_threshold_oof(
    y_train: pd.Series | np.ndarray,
    oof_probs: pd.Series | np.ndarray,
    *,
    ltv: float = DEFAULT_LTV,
    retention_cost: float = DEFAULT_RETENTION_COST,
    success_rate: float = DEFAULT_SUCCESS_RATE,
    min_threshold: float = 0.05,
    max_threshold: float = 0.85,
    step: float = 0.01,
) -> tuple[float, pd.DataFrame]:
    """Otimiza o limiar que maximiza `net_savings` usando EXCLUSIVAMENTE predições OOF do treino."""
    thresholds = np.round(np.arange(min_threshold, max_threshold + 1e-9, step), 2)
    rows = []
    for thr in thresholds:
        impact = simulate_business_impact(
            y_train,
            oof_probs,
            threshold=float(thr),
            ltv=ltv,
            retention_cost=retention_cost,
            success_rate=success_rate,
        )
        rows.append(
            {
                "threshold": impact.threshold,
                "recall": impact.recall,
                "precision": impact.precision,
                "f1": impact.f1,
                "alerted_clients": impact.alerted_clients,
                "campaign_cost": impact.campaign_cost,
                "net_savings": impact.net_savings,
                "campaign_roi_pct": impact.campaign_roi_pct,
            }
        )

    curve_df = pd.DataFrame(rows)
    best_idx = int(curve_df["net_savings"].idxmax())
    best_threshold = float(curve_df.loc[best_idx, "threshold"])
    return best_threshold, curve_df
