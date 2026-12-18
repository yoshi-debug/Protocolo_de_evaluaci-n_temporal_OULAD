"""
tablas_principal_v5.py — Tablas y figuras de la comparación principal con la máscara corregida.
==================================================================================================

Desde la versión v5 de la tesis, la comparación principal (OE2, PI1) usa los cinco modelos
reentrenados con la máscara de cohorte corregida (fecha de matrícula y de retiro), 10 semillas:

    results_v5/temporal/metrics.csv, preds/*.npz      (copiados de results_mascara_s0 y _s5)
    results_v5/temporal/summary.csv, significance.csv (scripts/analyze.py --dir results_v5/temporal)

Escribe en <tesis>: tablas/tab_principal.tex, tab_prauc.tex, tablas/tab_brier.tex,
tablas/tab_significancia.tex y las figuras fig_auc_principal.pdf, fig_calibracion_w8.pdf y
fig_cohorte.pdf.

Uso:
    python scripts/analyze.py --dir results_v5/temporal
    python scripts/tablas_principal_v5.py /ruta/a/tesis_latex
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thesis_figures as tf  # noqa: E402

TES = sys.argv[1] if len(sys.argv) > 1 else "tesis/latex"
D = "results_v5/temporal"
MOD = ["cmh_transformer", "lstm", "gru", "logreg", "hgb"]
NOM = {"cmh_transformer": "CMH-Transformer", "lstm": "LSTM", "gru": "GRU",
       "logreg": "Regresión logística", "hgb": r"\textit{Gradient boosting}"}
S = pd.read_csv(os.path.join(D, "summary.csv"))


def cel(m, w, k):
    r = S[(S.model == m) & (S.week == w)].iloc[0]
    return r[k], r[k + "_sd"]


def mejor(w, k, menor=False):
    vals = {m: round(cel(m, w, k)[0], 3) for m in MOD}
    b = min(vals.values()) if menor else max(vals.values())
    return {m for m, v in vals.items() if v == b}


def fmt(m, w, k, menor=False, todo_negrita=False):
    mu, sd = cel(m, w, k)
    if m in mejor(w, k, menor):
        return (rf"\textbf{{{mu:.3f} $\pm$ {sd:.3f}}}" if todo_negrita else rf"\textbf{{{mu:.3f}}} $\pm$ {sd:.3f}")
    return rf"{mu:.3f} $\pm$ {sd:.3f}"


def escribir(path, L):
    open(path, "w").write("\n".join(L) + "\n")


def tab_principal():
    cols = [(4, "auc", False), (8, "auc", False), (12, "auc", False), (8, "prauc", False),
            (8, "brier", True), (8, "ece", True)]
    L = [r"\begin{table}[H]", r"\centering",
         r"\caption{Desempeño en la partición temporal con la máscara de cohorte corregida (media $\pm$ d.e., "
         r"10 semillas). En negrita, el mejor valor de cada columna (mayor AUC; menor Brier y ECE).}",
         r"\label{tab:principal}", r"\footnotesize", r"\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         r"Modelo & ROC-AUC sem.~4 & ROC-AUC sem.~8 & ROC-AUC sem.~12 & PR-AUC sem.~8 & Brier sem.~8 & ECE sem.~8 \\",
         r"\midrule"]
    for i, m in enumerate(MOD):
        L.append(NOM[m] + " & " + " & ".join(fmt(m, w, k, menor) for w, k, menor in cols) + r" \\")
        if i < len(MOD) - 1:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    escribir(os.path.join(TES, "tablas", "tab_principal.tex"), L)


def tab_semanas(nombre, k, caption, label, menor=False, ref=None):
    L = [r"\begin{table}[H]", r"\centering", r"\caption{" + caption + "}", r"\label{" + label + "}",
         r"\small", r"\begin{tabular}{@{}lccc@{}}", r"\toprule", r"Modelo & Semana 4 & Semana 8 & Semana 12 \\",
         r"\midrule"]
    for i, m in enumerate(MOD):
        L.append(NOM[m] + " & " + " & ".join(fmt(m, w, k, menor, todo_negrita=True) for w in (4, 8, 12)) + r" \\")
        if i < len(MOD) - 1 or ref:
            L.append(r"\midrule")
    if ref:
        prev = [S[(S.model == "cmh_transformer") & (S.week == w)].prev.iloc[0] for w in (4, 8, 12)]
        L.append(r"Referencia $\pi(1-\pi)$ & " + " & ".join(f"{p * (1 - p):.3f}" for p in prev) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    escribir(nombre, L)


def tab_significancia():
    sig = pd.read_csv(os.path.join(D, "significance.csv"))

    def d3(x):
        s = f"{x:+.3f}"
        return "0.000" if s in ("+0.000", "-0.000") else s.replace("-", "$-$")

    def p3(p):
        return "$<$0.001" if p < 0.001 else f"{p:.3f}"
    L = [r"\begin{table}[H]", r"\centering",
         r"\caption{Diferencia de ROC-AUC (CMH $-$ otro modelo) en la partición temporal con la máscara corregida, "
         r"calculada sobre las predicciones promediadas entre semillas. IC 95\,\% por \textit{bootstrap} pareado "
         r"por matrícula (2\,000 remuestreos); valores $p$ corregidos por Holm en las tres semanas de cada comparación.}",
         r"\label{tab:significancia}", r"\footnotesize", r"\begin{tabular}{@{}llrccc@{}}", r"\toprule",
         r"Comparado con & Sem. & $\Delta$ ROC-AUC & IC 95\,\% & $p$ \textit{bootstrap} & $p$ Wilcoxon \\", r"\midrule"]
    for j, m in enumerate(MOD[1:]):
        g = sig[sig.model == m].sort_values("week")
        for i, (_, r) in enumerate(g.iterrows()):
            nom = rf"\multirow{{3}}{{*}}{{{NOM[m]}}}" if i == 0 else ""
            L.append(f"{nom} & {int(r.week)} & {d3(r.delta_auc)} & [{d3(r.ci_lo)}, {d3(r.ci_hi)}] & "
                     f"{p3(r.p_bootstrap_holm)} & {p3(r.p_wilcoxon_holm)} \\\\")
        if j < 3:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    escribir(os.path.join(TES, "tablas", "tab_significancia.tex"), L)
    print(sig.round(4).to_string(index=False))


def figuras():
    fig = os.path.join(TES, "figuras")
    df = pd.read_csv(os.path.join(D, "metrics.csv"))
    tf.cohort(S, os.path.join(fig, "fig_cohorte.pdf"))
    tf.curves(df, MOD, os.path.join(fig, "fig_auc_principal.pdf"))
    tf.calibration(D, MOD, 8, os.path.join(fig, "fig_calibracion_w8.pdf"))


def resumen():
    for k in ("auc", "prauc", "brier", "ece"):
        p = S[S.week.isin([2, 4, 8, 12, 32])].pivot(index="model", columns="week", values=k).reindex(MOD)
        print(k)
        print(p.round(3).to_string())
    a = S[S.week.isin([4, 8, 12])].pivot(index="week", columns="model", values="auc")
    print("rango ROC-AUC por semana:", (a.max(axis=1) - a.min(axis=1)).round(4).to_dict())
    print("primero:", a.idxmax(axis=1).to_dict())


if __name__ == "__main__":
    tab_principal()
    tab_semanas(os.path.join(TES, "tab_prauc.tex"), "prauc",
                r"PR-AUC en la partición temporal con la máscara corregida (media $\pm$ d.e., 10 semillas). "
                r"En negrita, el mejor valor de cada semana.", "tab:prauc")
    tab_semanas(os.path.join(TES, "tablas", "tab_brier.tex"), "brier",
                r"Puntaje de Brier en la partición temporal con la máscara corregida (media $\pm$ d.e., 10 semillas; "
                r"menor es mejor). Como referencia, un modelo que siempre predice la prevalencia de la semana obtiene "
                r"$\pi(1-\pi)$.", "tab:brier", menor=True, ref=True)
    tab_significancia()
    figuras()
    resumen()
