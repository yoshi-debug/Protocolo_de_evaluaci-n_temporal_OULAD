"""
thesis_figures.py — Figuras en PDF (vectoriales) para la tesis, a partir de results/.
====================================================================================

    python scripts/thesis_figures.py --results results --out tesis/figuras

Genera:
    fig_cohorte.pdf          matrículas activas y prevalencia de riesgo por semana (test temporal)
    fig_auc_principal.pdf    ROC-AUC(t): propuesta vs. réplica SAKT y líneas base
    fig_ablacion.pdf         ROC-AUC(t): ablaciones de la propuesta
    fig_calibracion_w8.pdf   diagrama de calibración en la semana 8

Separa líneas base y ablaciones en figuras distintas para no superar 6 series por gráfico
(con más, los colores se repiten y las curvas dejan de distinguirse).
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#008300", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
NAMES = {
    "cmh_transformer": "CMH-Transformer (propuesta)", "sakt_mod_replica": "Réplica SAKT Modificado",
    "lstm": "LSTM", "gru": "GRU", "logreg": "Regresión logística", "hgb": "Gradient Boosting",
    "transformer_last": "Pérdida solo último paso", "cmh_no_week_emb": "Sin embedding de semana",
    "cmh_no_static": "Sin variables estáticas", "cmh_clicks_only": "Solo clics",
}
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def curves(df, models, out, ylabel="ROC-AUC (test 2014J)"):
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    style(ax)
    for i, m in enumerate(models):
        g = df[df.model == m].groupby("week").auc.agg(["mean", "std"]).reset_index()
        if g.empty:
            continue
        lw = 2.6 if m == "cmh_transformer" else 1.6
        ax.plot(g.week, g["mean"], color=PALETTE[i], lw=lw, marker="o", ms=3.5, label=NAMES.get(m, m))
        ax.fill_between(g.week, g["mean"] - g["std"], g["mean"] + g["std"], color=PALETTE[i], alpha=0.15, lw=0)
    ax.set_xlabel("Semana de corte (predicción al final de la semana)", color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def cohort(summ, out):
    s = summ[summ.model == "cmh_transformer"].sort_values("week")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.6))
    for ax in (a, b):
        style(ax)
    a.plot(s.week, s.n_test, color=PALETTE[0], lw=2, marker="o", ms=3.5)
    a.set_title("Matrículas aún activas en test", fontsize=9, loc="left", color=INK)
    a.set_xlabel("Semana", color=INK2)
    b.plot(s.week, 100 * s.prev, color=PALETTE[1], lw=2, marker="o", ms=3.5)
    b.set_title("Prevalencia de riesgo en la cohorte (%)", fontsize=9, loc="left", color=INK)
    b.set_xlabel("Semana", color=INK2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def calibration(res_dir, models, week, out, n_bins=10):
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    style(ax)
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="Calibración perfecta")
    edges = np.linspace(0, 1, n_bins + 1)
    t = week - 1
    for i, m in enumerate(models):
        files = sorted(glob.glob(os.path.join(res_dir, "preds", f"{m}_s*.npz")))
        if not files:
            continue
        P = [np.load(f) for f in files]
        prob = np.nanmean([p["prob"] for p in P], axis=0)
        y, al = P[0]["y"], P[0]["alive"]
        p, yy = prob[al[:, t], t], y[al[:, t]]
        idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
        xs, ys = [], []
        for bb in range(n_bins):
            mk = idx == bb
            if mk.sum() >= 20:
                xs.append(p[mk].mean())
                ys.append(yy[mk].mean())
        ax.plot(xs, ys, color=PALETTE[i], lw=2 if m == "cmh_transformer" else 1.4, marker="o", ms=3.5,
                label=NAMES.get(m, m))
    ax.set_xlabel("Probabilidad predicha de riesgo", color=INK2)
    ax.set_ylabel("Frecuencia observada de riesgo", color=INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="tesis/figuras")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tdir = os.path.join(a.results, "temporal")
    df = pd.read_csv(os.path.join(tdir, "metrics.csv"))
    summ = pd.read_csv(os.path.join(tdir, "summary.csv"))
    cohort(summ, os.path.join(a.out, "fig_cohorte.pdf"))
    curves(df, ["cmh_transformer", "sakt_mod_replica", "lstm", "gru", "logreg", "hgb"],
           os.path.join(a.out, "fig_auc_principal.pdf"))
    curves(df, ["cmh_transformer", "transformer_last", "cmh_no_week_emb", "cmh_no_static", "cmh_clicks_only"],
           os.path.join(a.out, "fig_ablacion.pdf"))
    calibration(tdir, ["cmh_transformer", "sakt_mod_replica", "transformer_last", "lstm", "logreg", "hgb"], 8,
                os.path.join(a.out, "fig_calibracion_w8.pdf"))
    print(f"Figuras en {a.out}/")


if __name__ == "__main__":
    main()
