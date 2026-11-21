"""
plots.py — Figuras para la tesis (matplotlib).
==============================================

Paleta categórica validada para daltonismo, asignada en ORDEN FIJO por modelo
(el color sigue al modelo, nunca a su ranking). Líneas de 2 px, una sola escala
en el eje Y, banda = ± 1 desviación estándar entre semillas, leyenda + etiqueta
directa al final de cada curva (la identidad nunca depende solo del color).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
METRIC_LABEL = {"auc": "ROC-AUC", "prauc": "PR-AUC", "brier": "Brier (menor es mejor)",
                "ece": "ECE (menor es mejor)"}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def metric_vs_week(df: pd.DataFrame, metric: str, out_path: str, model_order=None, title=None):
    """df largo con columnas: model, seed, week, <metric>."""
    models = model_order or list(dict.fromkeys(df["model"]))
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=150)
    _style(ax)
    for i, m in enumerate(models):
        g = df[df["model"] == m].groupby("week")[metric].agg(["mean", "std"]).reset_index()
        if g.empty:
            continue
        c = PALETTE[i % len(PALETTE)]
        ax.plot(g["week"], g["mean"], color=c, lw=2, marker="o", ms=4, label=m)
        ax.fill_between(g["week"], g["mean"] - g["std"].fillna(0),
                        g["mean"] + g["std"].fillna(0), color=c, alpha=0.15, lw=0)
        if len(models) <= 4:                       # con más series las etiquetas chocan: solo leyenda
            ax.annotate(m, (g["week"].iloc[-1], g["mean"].iloc[-1]), xytext=(6, 0),
                        textcoords="offset points", color=INK2, fontsize=8, va="center")
    ax.set_xlabel("Semana de corte (predicción al final de la semana)", color=INK2, fontsize=9)
    ax.set_ylabel(METRIC_LABEL.get(metric, metric), color=INK2, fontsize=9)
    ax.set_title(title or f"{METRIC_LABEL.get(metric, metric)} por semana (media ± 1 d.e. entre semillas)",
                 color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def reliability_diagram(y, probs: dict, out_path: str, week: int, n_bins=10):
    """Diagrama de calibración en una semana dada. probs: {modelo: p}."""
    fig, ax = plt.subplots(figsize=(4.6, 4.4), dpi=150)
    _style(ax)
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="calibración perfecta")
    edges = np.linspace(0, 1, n_bins + 1)
    for i, (m, p) in enumerate(probs.items()):
        idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
        xs, ys = [], []
        for b in range(n_bins):
            mk = idx == b
            if mk.sum() >= 10:
                xs.append(p[mk].mean())
                ys.append(y[mk].mean())
        ax.plot(xs, ys, color=PALETTE[i % len(PALETTE)], lw=2, marker="o", ms=4, label=m)
    ax.set_xlabel("Probabilidad predicha de riesgo", color=INK2, fontsize=9)
    ax.set_ylabel("Frecuencia observada de riesgo", color=INK2, fontsize=9)
    ax.set_title(f"Calibración — semana {week}", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
