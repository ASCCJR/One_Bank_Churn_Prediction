"""Helpers de visualização no padrão 'pra IA ver': gráfico + descrição + tabela.

Todas as funções derivam a figura, o resumo textual calculado e a tabela da
MESMA agregação, exibindo-os juntos na mesma célula para auditoria via
`scripts/read_outputs.py` e exportando PNGs limpos opcionais para `assets/`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from one_bank_churn.roi import BusinessImpact

PALETTE = {
    "primary": "#2563EB",
    "danger": "#DC2626",
    "success": "#059669",
    "warning": "#D97706",
    "muted": "#64748B",
}


def _emit_markdown_and_table(description_md: str, table: pd.DataFrame) -> None:
    try:
        from IPython.display import Markdown, display

        if "ipykernel" in sys.modules:
            display(Markdown(description_md))
            display(table)
            return
    except ImportError:
        pass
    print(description_md)
    print(table.to_string(index=False))


def _save_if_requested(fig: plt.Figure, save_path: Path | None) -> None:
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")


def plot_complain_leakage(df: pd.DataFrame, *, save_path: Path | None = None) -> pd.DataFrame:
    """Plota matriz Complain x Exited comprovando o data leakage (r ~ 0,9957)."""
    ct = pd.crosstab(df["complain"], df["exited"])
    corr = float(df["complain"].corr(df["exited"]))

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    sns.heatmap(ct, annot=True, fmt="d", cmap="Reds", cbar=False, ax=ax)
    ax.set_title(f"Data Leakage: Complain vs. Exited (r = {corr:.4f})")
    ax.set_xlabel("Exited (0 = Ficou, 1 = Churn)")
    ax.set_ylabel("Complain (0 = Não, 1 = Sim)")
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    plt.show()

    table = ct.reset_index().rename(columns={0: "ficou_0", 1: "churn_1"})
    table["taxa_churn_%"] = (table["churn_1"] / (table["ficou_0"] + table["churn_1"]) * 100.0).round(2)
    desc = (
        f"**Descrição calculada (Auditoria de Data Leakage):** `complain` tem correlação de "
        f"**{corr:.4f}** com `exited`. Entre clientes com `complain=1`, **{table.loc[1, 'taxa_churn_%']:.2f}%** "
        f"saíram (`{int(table.loc[1, 'churn_1'])}` de `{int(table.loc[1, 'ficou_0'] + table.loc[1, 'churn_1'])}`); "
        f"entre `complain=0`, apenas **{table.loc[0, 'taxa_churn_%']:.2f}%** saíram. "
        "Por registrar o evento simultaneamente ao cancelamento, `complain` é removida na camada Gold."
    )
    _emit_markdown_and_table(desc, table)
    return table


def plot_churn_rate_by_category(
    df: pd.DataFrame,
    category_col: str,
    *,
    target_col: str = "exited",
    title: str | None = None,
    labels_map: dict | None = None,
    save_path: Path | None = None,
) -> pd.DataFrame:
    """Plota taxa de churn (%) por categoria + linha de média geral + descrição + tabela."""
    work = df[[category_col, target_col]].dropna().copy()
    if labels_map:
        work[category_col] = work[category_col].map(labels_map).fillna(work[category_col])

    overall = float(work[target_col].mean()) * 100.0
    agg = (
        work.groupby(category_col, observed=False)[target_col]
        .agg(n="count", churn="sum", taxa="mean")
        .reset_index()
        .sort_values("taxa", ascending=False)
    )
    agg["taxa_churn_%"] = (agg["taxa"] * 100.0).round(2)
    table = agg[[category_col, "n", "churn", "taxa_churn_%"]].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    bars = ax.barh(table[category_col].astype(str), table["taxa_churn_%"], color=PALETTE["primary"])
    ax.axvline(overall, color=PALETTE["danger"], linestyle="--", linewidth=1.5, label=f"Média geral ({overall:.1f}%)")
    ax.invert_yaxis()
    ax.set_xlim(0, float(table["taxa_churn_%"].max()) * 1.18)
    ax.set_xlabel("Taxa de Churn (%)")
    ax.set_ylabel(category_col)
    ax.set_title(title or f"Taxa de Churn por {category_col} (n={len(work):,})")
    ax.legend(loc="lower right")
    for bar, val in zip(bars, table["taxa_churn_%"]):
        ax.text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    plt.show()

    top, bottom = table.iloc[0], table.iloc[-1]
    gap = float(top["taxa_churn_%"] - bottom["taxa_churn_%"])
    desc = (
        f"**Descrição calculada ({category_col} vs. churn):** Em `n={len(work):,}` clientes "
        f"(taxa média **{overall:.2f}%**), o maior churn ocorre em **{top[category_col]}** "
        f"(**{top['taxa_churn_%']:.2f}%**, `n={int(top['n'])}`) e o menor em **{bottom[category_col]}** "
        f"(**{bottom['taxa_churn_%']:.2f}%**, `n={int(bottom['n'])}`) — amplitude de **{gap:.2f} p.p.**"
    )
    _emit_markdown_and_table(desc, table)
    return table


def plot_numeric_by_churn(
    df: pd.DataFrame,
    numeric_col: str,
    *,
    target_col: str = "exited",
    unit: str = "",
    title: str | None = None,
    save_path: Path | None = None,
) -> pd.DataFrame:
    """Plota distribuição numérica completa (sem cortar p99!) por churn + descrição + tabela."""
    work = df[[numeric_col, target_col]].dropna()
    rows = []
    for cls, label in ((0, "Ficou (0)"), (1, "Churn (1)")):
        vals = work.loc[work[target_col] == cls, numeric_col]
        q1, q3 = float(vals.quantile(0.25)), float(vals.quantile(0.75))
        iqr = q3 - q1
        outliers = int(((vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)).sum())
        rows.append(
            {
                "grupo": label,
                "n": len(vals),
                "media": round(float(vals.mean()), 2),
                "mediana": round(float(vals.median()), 2),
                "p25": round(q1, 2),
                "p75": round(q3, 2),
                "max": round(float(vals.max()), 2),
                "outliers_iqr": outliers,
            }
        )
    table = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    sns.boxplot(
        data=work.assign(status=work[target_col].map({0: "Ficou (0)", 1: "Churn (1)"})),
        x="status",
        y=numeric_col,
        hue="status",
        palette=[PALETTE["primary"], PALETTE["warning"]],
        legend=False,
        ax=ax,
    )
    unit_lbl = f" ({unit})" if unit else ""
    ax.set_xlabel("")
    ax.set_ylabel(f"{numeric_col}{unit_lbl}")
    ax.set_title(title or f"Distribuição completa de {numeric_col} por Churn (n={len(work):,})")
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    plt.show()

    r0, r1 = table.iloc[0], table.iloc[1]
    diff = float(r1["mediana"] - r0["mediana"])
    suffix = f" {unit}" if unit else ""
    desc = (
        f"**Descrição calculada ({numeric_col} por churn, sem recorte de p99):** "
        f"Mediana em `Ficou`: **{r0['mediana']:.2f}{suffix}** (IQR {r0['p25']:.2f}–{r0['p75']:.2f}); "
        f"em `Churn`: **{r1['mediana']:.2f}{suffix}** (IQR {r1['p25']:.2f}–{r1['p75']:.2f}), "
        f"diferença de **{diff:+.2f}{suffix}**."
    )
    _emit_markdown_and_table(desc, table)
    return table


def plot_threshold_and_confusion(
    oof_curve: pd.DataFrame,
    impact: BusinessImpact,
    *,
    model_name: str,
    save_path: Path | None = None,
) -> pd.DataFrame:
    """Plota curva de economia OOF por limiar + matriz de confusão no teste intocado."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

    axes[0].plot(oof_curve["threshold"], oof_curve["net_savings"] / 1000.0, color=PALETTE["primary"], linewidth=2)
    axes[0].axvline(
        impact.threshold,
        color=PALETTE["danger"],
        linestyle="--",
        linewidth=1.5,
        label=f"Limiar ótimo OOF = {impact.threshold:.2f}",
    )
    axes[0].set_xlabel("Limiar de probabilidade (Threshold)")
    axes[0].set_ylabel("Economia líquida OOF (R$ mil)")
    axes[0].set_title(f"Otimização de Limiar OOF (Treino) — {model_name}")
    axes[0].legend()
    axes[0].grid(alpha=0.3, linestyle="--")

    cm = np.array([[impact.tn, impact.fp], [impact.fn, impact.tp]])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[1])
    axes[1].set_xticklabels(["Prev 0 (Ficou)", "Prev 1 (Churn)"])
    axes[1].set_yticklabels(["Real 0 (Ficou)", "Real 1 (Churn)"], rotation=0)
    axes[1].set_title(f"Matriz de Confusão no Teste (n={impact.n_clients:,}, thr={impact.threshold:.2f})")

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    plt.show()

    table = pd.DataFrame(
        [
            {"metrica": "Limiar ótimo (OOF no treino)", "valor": f"{impact.threshold:.2f}"},
            {"metrica": "Recall (Teste)", "valor": f"{impact.recall:.2%}"},
            {"metrica": "Precision (Teste)", "valor": f"{impact.precision:.2%}"},
            {"metrica": "F1-Score (Teste)", "valor": f"{impact.f1:.2%}"},
            {"metrica": "TN / FP / FN / TP", "valor": f"{impact.tn} / {impact.fp} / {impact.fn} / {impact.tp}"},
        ]
    )
    desc = (
        f"**Descrição calculada (Otimização OOF + Teste Intocado `{model_name}`):** "
        f"Limiar ótimo escolhido via OOF no treino = **{impact.threshold:.2f}**. "
        f"No conjunto de teste (`n={impact.n_clients:,}`): Recall = **{impact.recall:.2%}**, "
        f"Precision = **{impact.precision:.2%}**, F1 = **{impact.f1:.2%}** "
        f"(`TN={impact.tn}`, `FP={impact.fp}`, `FN={impact.fn}`, `TP={impact.tp}`)."
    )
    _emit_markdown_and_table(desc, table)
    return table


def plot_roi_comparison(impact: BusinessImpact, *, save_path: Path | None = None) -> pd.DataFrame:
    """Plota comparação contábil honesta na MESMA base: Perda Sem Modelo vs. Perda Com Modelo."""
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    labels = ["Sem Modelo\n(Perda Total)", "Com Modelo\n(Perda Residual + Campanha)", "Economia Líquida\nGerada pelo Modelo"]
    values = [-impact.loss_without_model, -impact.loss_with_model, impact.net_savings]
    colors = [PALETTE["danger"], PALETTE["warning"], PALETTE["success"]]

    bars = ax.bar(labels, values, color=colors, width=0.55)
    ax.axhline(0, color="#1E293B", linewidth=0.9)
    ax.set_ylabel("Impacto Financeiro em R$ (Base Teste)")
    ax.set_title(
        f"Impacto Financeiro na Mesma Base Contábil (n={impact.n_clients:,}, ROI Campanha={impact.campaign_roi_pct:.1f}%)"
    )
    ax.yaxis.grid(alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    plt.ticklabel_format(style="plain", axis="y")

    ax.set_ylim(min(values) * 1.20, max(values) * 1.28)
    pad = max(abs(v) for v in values) * 0.03
    for bar, val in zip(bars, values):
        va = "bottom" if val >= 0 else "top"
        y_pos = val + pad if val >= 0 else val - pad
        sign = "-" if val < 0 else "+"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{sign}R$ {abs(val):,.0f}",
            ha="center",
            va=va,
            fontweight="bold",
        )

    fig.tight_layout()
    _save_if_requested(fig, save_path)
    plt.show()

    table = pd.DataFrame(
        [
            {"item": "Perda total SEM modelo (TP + FN)", "valor_brl": f"-R$ {impact.loss_without_model:,.2f}"},
            {"item": "Perda residual de churn COM modelo", "valor_brl": f"-R$ {impact.residual_churn_loss:,.2f}"},
            {"item": "Custo operacional da campanha (TP + FP)", "valor_brl": f"-R$ {impact.campaign_cost:,.2f}"},
            {"item": "Perda líquida total COM modelo", "valor_brl": f"-R$ {impact.loss_with_model:,.2f}"},
            {"item": "Economia líquida incremental gerada", "valor_brl": f"+R$ {impact.net_savings:,.2f}"},
            {"item": "ROI sobre custo da campanha", "valor_brl": f"{impact.campaign_roi_pct:.1f}%"},
        ]
    )
    desc = (
        f"**Descrição calculada (Impacto Financeiro Corrigido, n={impact.n_clients:,}):** "
        f"O prejuízo sem modelo de **-R$ {impact.loss_without_model:,.2f}** cai para "
        f"**-R$ {impact.loss_with_model:,.2f}** com o modelo (incluindo perda residual de FN + "
        f"50% dos TP não retidos + R$ {impact.campaign_cost:,.2f} de campanha). "
        f"Resultado: **economia líquida real de +R$ {impact.net_savings:,.2f}** "
        f"(ROI de **{impact.campaign_roi_pct:.1f}%** sobre o valor investido na campanha)."
    )
    _emit_markdown_and_table(desc, table)
    return table


def plot_shap_importance(shap_df: pd.DataFrame, *, top_n: int = 12, save_path: Path | None = None) -> pd.DataFrame:
    """Plota top features por média de |SHAP| + descrição + tabela legível pela IA."""
    top = shap_df.head(top_n).copy()

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bars = ax.barh(top["feature"], top["mean_abs_shap"], color=PALETTE["primary"])
    ax.invert_yaxis()
    ax.set_xlim(0, float(top["mean_abs_shap"].max()) * 1.26)
    ax.set_xlabel("Importância Média Absoluta (|SHAP|)")
    ax.set_title(f"Top {len(top)} Variáveis Mais Importantes (SHAP Global)")
    for bar, share in zip(bars, top["share_pct"]):
        w = bar.get_width()
        ax.text(w + 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.3f} ({share:.1f}%)", va="center", fontsize=8.5)
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    plt.show()

    top3 = ", ".join(f"`{r.feature}` ({r.share_pct:.1f}%)" for r in top.head(3).itertuples())
    top3_sum = float(top.head(3)["share_pct"].sum())
    desc = (
        f"**Descrição calculada (SHAP Global, top {len(top)} de {len(shap_df)} features):** "
        f"As 3 variáveis mais influentes concentram **{top3_sum:.1f}%** da importância total: {top3}."
    )
    _emit_markdown_and_table(desc, top)
    return top
