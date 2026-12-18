"""
results_pdf.py — Reporte de resultados en LaTeX/PDF para revisión del asesor.
============================================================================

    python scripts/results_pdf.py --results results --out reporte_resultados
    (luego: cd reporte_resultados && pdflatex reporte_resultados.tex   — o subir la carpeta a Overleaf)

Todas las tablas se generan directamente desde los CSV de results/: no hay números escritos a mano.
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_figures as tf  # noqa: E402

MAIN = ["cmh_transformer", "lstm", "gru", "logreg", "hgb", "sakt_mod_replica"]
ABL = ["cmh_transformer", "transformer_last", "cmh_no_week_emb", "cmh_no_static", "cmh_clicks_only"]
NAMES = {**tf.NAMES, "hgb": "Gradient boosting", "cmh_transformer": "CMH-Transformer"}
METRICS = {"auc": ("ROC-AUC", True), "prauc": ("PR-AUC", True), "brier": ("Brier", False), "ece": ("ECE", False)}


def esc(s):
    return s.replace("_", r"\_").replace("%", r"\%")


def pm(mu, sd):
    return "---" if pd.isna(mu) else f"{mu:.3f}\\,$\\pm$\\,{0 if pd.isna(sd) else sd:.3f}"


def wide_table(summ, models, metric, weeks, caption):
    """Modelos x semanas, mejor valor por columna en negrita."""
    label, hb = METRICS[metric]
    s = summ[summ.week.isin(weeks) & summ.model.isin(models)]
    rows = []
    for m in models:
        cells = [esc(NAMES.get(m, m))]
        for w in weeks:
            col = s[s.week == w].set_index("model")[metric]
            v = col.get(m, np.nan)
            sd = s[(s.week == w) & (s.model == m)][f"{metric}_sd"]
            txt = pm(v, sd.iloc[0] if len(sd) else np.nan)
            best = (col.idxmax() if hb else col.idxmin()) if len(col.dropna()) else None
            cells.append(f"\\textbf{{{txt}}}" if best == m else txt)
        rows.append(" & ".join(cells) + r" \\")
    head = "Modelo & " + " & ".join(f"Sem. {w}" for w in weeks) + r" \\"
    return (f"\\begin{{table}}[H]\\centering\\caption{{{caption}}}\\resizebox{{\\textwidth}}{{!}}{{%\n"
            f"\\begin{{tabular}}{{@{{}}l{'c' * len(weeks)}@{{}}}}\\toprule\n{head}\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\\end{tabular}}\\end{table}\n")


def sig_table(sig, caption):
    rows = []
    for _, r in sig.iterrows():
        pw = "---" if pd.isna(r.p_wilcoxon_holm) else f"{r.p_wilcoxon_holm:.3f}"
        pb = "$<$0.001" if r.p_bootstrap_holm < 0.001 else f"{r.p_bootstrap_holm:.3f}"
        rows.append(f"{esc(NAMES.get(r.model, r.model))} & {int(r.week)} & {r.delta_auc:+.4f} & "
                    f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] & {pb} & {pw} \\\\")
    return ("\\begin{table}[H]\\centering\\caption{" + caption + "}\\small\n"
            "\\begin{tabular}{@{}lrrccc@{}}\\toprule\nComparado con & Sem. & $\\Delta$ AUC & IC 95\\,\\% & "
            "$p$ bootstrap (Holm) & $p$ Wilcoxon (Holm) \\\\\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\\end{tabular}\\end{table}\n")


def metric_curve(df, models, metric, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    tf.style(ax)
    for i, m in enumerate(models):
        g = df[df.model == m].groupby("week")[metric].agg(["mean", "std"]).reset_index()
        ax.plot(g.week, g["mean"], color=tf.PALETTE[i], lw=2.4 if m == "cmh_transformer" else 1.5,
                marker="o", ms=3, label=NAMES.get(m, m))
        ax.fill_between(g.week, g["mean"] - g["std"], g["mean"] + g["std"], color=tf.PALETTE[i], alpha=.15, lw=0)
    ax.set_xlabel("Semana de corte", color=tf.INK2)
    ax.set_ylabel(METRICS[metric][0], color=tf.INK2)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="reporte_resultados")
    ap.add_argument("--compile", action="store_true", help="compilar con pdflatex si está instalado")
    a = ap.parse_args()
    fig_dir = os.path.join(a.out, "figuras")
    os.makedirs(fig_dir, exist_ok=True)
    T, R = os.path.join(a.results, "temporal"), os.path.join(a.results, "random")
    df, summ = pd.read_csv(os.path.join(T, "metrics.csv")), pd.read_csv(os.path.join(T, "summary.csv"))
    sig = pd.read_csv(os.path.join(T, "significance.csv"))
    n_seeds = int(summ.n_seeds.max())
    weeks_all = sorted(summ.week.unique())

    tf.cohort(summ, os.path.join(fig_dir, "cohorte.pdf"))
    tf.curves(df, MAIN, os.path.join(fig_dir, "auc_principal.pdf"))
    tf.curves(df, ABL, os.path.join(fig_dir, "auc_ablacion.pdf"))
    metric_curve(df, MAIN, "prauc", os.path.join(fig_dir, "prauc_principal.pdf"))
    metric_curve(df, MAIN, "ece", os.path.join(fig_dir, "ece_principal.pdf"))
    tf.calibration(T, ["cmh_transformer", "sakt_mod_replica", "transformer_last", "lstm", "logreg", "hgb"], 8,
                   os.path.join(fig_dir, "calibracion_w8.pdf"))

    cmh = summ[summ.model == "cmh_transformer"].sort_values("week")
    cohort_rows = "\n".join(f"{int(r.week)} & {int(r.n_test):,}".replace(",", "\\,") +
                            f" & {100 * r.prev:.1f}\\,\\% \\\\" for r in cmh.itertuples())

    body = []
    body.append(r"\section{Configuración}")
    body.append(
        "Partición \\textbf{temporal} (entrenamiento y validación: presentaciones 2013B, 2013J y 2014B; prueba: 2014J), "
        "disjunta por estudiante. Métricas en cada semana $t$ calculadas solo sobre las matrículas aún activas al final de $t$. "
        f"{n_seeds} semillas por modelo; hasta 40 épocas con parada temprana (paciencia 6). Pruebas: \\textit{{bootstrap}} pareado "
        "por estudiante (2\\,000 remuestreos, predicciones promediadas entre semillas) y Wilcoxon pareado por semilla, "
        "ambas con corrección de Holm sobre las semanas 4, 8 y 12 de cada comparación.")
    body.append("\\begin{table}[H]\\centering\\caption{Cohorte de prueba por semana}\\small"
                "\\begin{tabular}{@{}rrr@{}}\\toprule Semana & Matrículas activas & Prevalencia de riesgo \\\\\\midrule\n"
                + cohort_rows + "\n\\bottomrule\\end{tabular}\\end{table}")
    body.append(r"\section{Comparación principal}")
    body.append(r"\begin{figure}[H]\centering\includegraphics[width=.9\textwidth]{figuras/auc_principal.pdf}"
                r"\caption{ROC-AUC por semana (media $\pm$ 1 d.e.)}\end{figure}")
    for metric, (label, hb) in METRICS.items():
        cap = f"{label} por semana, partición temporal (media $\\pm$ d.e.; " + \
              ("mayor" if hb else "menor") + " es mejor; mejor valor en negrita)"
        body.append(wide_table(summ, MAIN, metric, weeks_all[:6], cap + " — semanas 2 a 12"))
        body.append(wide_table(summ, MAIN, metric, weeks_all[6:], cap + " — semanas 16 a 32"))
    body.append(r"\begin{figure}[H]\centering\includegraphics[width=.85\textwidth]{figuras/prauc_principal.pdf}"
                r"\caption{PR-AUC por semana}\end{figure}")
    body.append(r"\begin{figure}[H]\centering\includegraphics[width=.85\textwidth]{figuras/ece_principal.pdf}"
                r"\caption{ECE (error de calibración) por semana; menor es mejor}\end{figure}")
    body.append(r"\begin{figure}[H]\centering\includegraphics[width=.55\textwidth]{figuras/calibracion_w8.pdf}"
                r"\caption{Diagrama de calibración, semana 8}\end{figure}")
    body.append(r"\section{Pruebas de significancia}")
    body.append(sig_table(sig[sig.model.isin(MAIN)],
                          "Propuesta frente a líneas base y réplica del diseño inicial (partición temporal). "
                          "$\\Delta$ = propuesta $-$ otro modelo."))
    body.append(r"\section{Ablaciones}")
    body.append(r"\begin{figure}[H]\centering\includegraphics[width=.9\textwidth]{figuras/auc_ablacion.pdf}"
                r"\caption{ROC-AUC de la propuesta y sus ablaciones}\end{figure}")
    body.append(wide_table(summ, ABL, "auc", weeks_all[:6], "ROC-AUC de las ablaciones — semanas 2 a 12"))
    body.append(wide_table(summ, ABL, "ece", weeks_all[:6], "ECE de las ablaciones — semanas 2 a 12"))
    body.append(sig_table(sig[sig.model.isin(ABL)], "Propuesta frente a sus ablaciones. $\\Delta > 0$: el componente "
                                                    "retirado aporta."))

    if os.path.exists(os.path.join(R, "summary.csv")):
        rs = pd.read_csv(os.path.join(R, "summary.csv"))
        rsig = pd.read_csv(os.path.join(R, "significance.csv"))
        m = rs.merge(summ, on=["model", "week"], suffixes=("_r", "_t"))
        m = m[m.week.isin([4, 8, 12])]
        rows = "\n".join(f"{esc(NAMES.get(x.model, x.model))} & {int(x.week)} & {x.auc_r:.3f} & {x.auc_t:.3f} & "
                         f"{x.auc_r - x.auc_t:+.3f} & {x.ece_r:.3f} & {x.ece_t:.3f} \\\\" for x in m.itertuples())
        body.append(r"\section{Partición aleatoria frente a temporal}")
        body.append("\\begin{table}[H]\\centering\\caption{Optimismo de la partición aleatoria (media de semillas)}\\small"
                    "\\begin{tabular}{@{}lrccccc@{}}\\toprule Modelo & Sem. & AUC aleat. & AUC temp. & Optimismo & "
                    "ECE aleat. & ECE temp. \\\\\\midrule\n" + rows + "\n\\bottomrule\\end{tabular}\\end{table}")
        body.append(sig_table(rsig, "Significancia con partición ALEATORIA (comparar con la Tabla de la partición temporal)"))

    c = df.drop_duplicates(["model", "seed"]).groupby("model").agg(seg=("train_sec", "mean"), ep=("epochs", "mean"),
                                                                    emin=("epochs", "min"), emax=("epochs", "max"))
    c = c.reindex([x for x in MAIN + ABL[1:] if x in c.index])
    rows = "\n".join(f"{esc(NAMES.get(i, i))} & {r.seg:.0f} & " +
                     ("---" if r.ep == 0 else f"{r.ep:.1f} ({int(r.emin)}--{int(r.emax)})") + r" \\"
                     for i, r in c.iterrows())
    body.append(r"\section{Costo de cómputo}")
    body.append("\\begin{table}[H]\\centering\\caption{Tiempo medio de entrenamiento por semilla (CPU) y épocas}\\small"
                "\\begin{tabular}{@{}lrr@{}}\\toprule Modelo & Segundos & Épocas (mín.--máx.) \\\\\\midrule\n"
                + rows + "\n\\bottomrule\\end{tabular}\\end{table}")

    tex = (r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}\usepackage[spanish,es-tabla,es-nodecimaldot]{babel}
\usepackage{lmodern,microtype}\usepackage[margin=2.2cm]{geometry}\usepackage{booktabs,graphicx,float,amsmath}
\usepackage[hidelinks]{hyperref}\usepackage{caption}\captionsetup{font=small,labelfont=bf}
\title{Reporte de resultados experimentales\\\large CMH-Transformer para alerta temprana en OULAD}
\author{Josue Gabriel Sumare Uscca}\date{\today}
\begin{document}\maketitle
\noindent Este reporte se generó automáticamente con \texttt{scripts/results\_pdf.py} a partir de los archivos
\texttt{results/*/summary.csv}, \texttt{significance.csv} y \texttt{metrics.csv}. Ningún valor fue transcrito a mano.
\tableofcontents
""" + "\n\n".join(body) + "\n\\end{document}\n")
    path = os.path.join(a.out, "reporte_resultados.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write(tex)
    print("Escrito", path)
    if a.compile:
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "reporte_resultados.tex"], cwd=a.out,
                           stdout=subprocess.DEVNULL, check=False)
        print("PDF:", os.path.join(a.out, "reporte_resultados.pdf"))


if __name__ == "__main__":
    main()
