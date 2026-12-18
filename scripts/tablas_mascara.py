"""
tablas_mascara.py — Tablas LaTeX de la corrección de la cohorte y del bootstrap por estudiante.
=================================================================================================

Lee:
    results_mascara/bootstrap_estudiante.csv     (scripts/bootstrap_estudiante.py)
    results_mascara/reevaluacion.csv             (scripts/reevaluar_mascara.py)
    results/temporal/metrics.csv              (comparación principal, máscara anterior)
    results_mascara_s0, results_mascara_s5       (comparación principal reentrenada, máscara corregida)
Escribe en <tesis>/tablas/:
    tab_boot_estudiante.tex   y   tab_mascara.tex

Uso:
    python scripts/tablas_mascara.py /ruta/a/tesis_latex
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cmh.stats import holm  # noqa: E402

TES = sys.argv[1] if len(sys.argv) > 1 else "tesis/latex"
OUT = os.path.join(TES, "tablas")
NOM = {"cmh_transformer": "CMH", "lstm": "LSTM", "gru": "GRU", "logreg": "Regresión logística",
       "hgb": r"\textit{Gradient boosting}"}
MOD = ["cmh_transformer", "lstm", "gru", "logreg", "hgb"]


def f3(x):
    s = f"{x:+.3f}"
    if s in ("+0.000", "-0.000"):
        return "0.000"
    return s.replace("-", "$-$")


def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def tabla_bootstrap():
    d = pd.read_csv("results_v5/bootstrap_estudiante.csv")      # comparación principal (máscara corregida)
    for c in ("p_mat", "p_est"):
        d[c + "_h"] = d.groupby(["modelo_a", "modelo_b"])[c].transform(lambda x: holm(x.values))
    ratio = d.ancho_est / d.ancho_mat
    distintas = int(((d.p_mat_h < 0.05) != (d.p_est_h < 0.05)).sum())
    c = d[d.modelo_a == "cmh_transformer"]
    L = [r"\begin{table}[H]", r"\centering",
         r"\caption{Diferencia de ROC-AUC (CMH $-$ otro modelo) con \textit{bootstrap} pareado por "
         r"matrícula y agrupado por estudiante (predicciones promediadas entre 10 semillas; 2\,000 "
         r"remuestreos; $p$ corregido por Holm en las tres semanas de cada comparación; máscara corregida).}",
         r"\label{tab:boot-estudiante}", r"\footnotesize",
         r"\begin{tabular}{@{}llrcccc@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{Por matrícula} & \multicolumn{2}{c}{Por estudiante} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Comparado con & Sem. & $\Delta$ & IC 95\,\% & $p$ & IC 95\,\% & $p$ \\", r"\midrule"]
    for m in MOD[1:]:
        sub = c[c.modelo_b == m].sort_values("semana")
        for k, (_, r) in enumerate(sub.iterrows()):
            nom = rf"\multirow{{3}}{{*}}{{{NOM[m]}}}" if k == 0 else ""
            L.append(f"{nom} & {int(r.semana)} & {f3(r.delta)} & [{f3(r.ic_mat_lo)}, {f3(r.ic_mat_hi)}] & "
                     f"{fp(r.p_mat_h)} & [{f3(r.ic_est_lo)}, {f3(r.ic_est_hi)}] & {fp(r.p_est_h)} \\\\")
        if m != MOD[-1]:
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(OUT, "tab_boot_estudiante.tex"), "w").write("\n".join(L) + "\n")
    est = d[["semana", "n", "estudiantes"]].drop_duplicates()
    print("bootstrap: ancho est/mat min %.3f max %.3f mediana %.3f; decisiones distintas %d de %d"
          % (ratio.min(), ratio.max(), ratio.median(), distintas, len(d)))
    print(est.to_string(index=False))


def tabla_mascara():
    old = pd.read_csv("results/temporal/metrics.csv")
    parts = [os.path.join(p, "temporal", "metrics.csv") for p in ("results_mascara_s0", "results_mascara_s5")]
    new = pd.concat([pd.read_csv(p) for p in parts if os.path.exists(p)])
    old = old[old.model.isin(MOD)]
    weeks = [4, 8, 12]
    L = [r"\begin{table}[H]", r"\centering",
         r"\caption{Sensibilidad de la comparación principal a la máscara de cohorte: ROC-AUC con la máscara "
         r"corregida (matrícula y retiro), que es la comparación principal, y con la anterior (solo retiro), "
         r"ambas con las mismas 10 semillas (media $\pm$ d.e. en la cohorte activa de 2014J). "
         r"$\Delta$ = corregida $-$ anterior, con cuatro decimales. En negrita, el primer lugar de cada semana.}",
         r"\label{tab:mascara}", r"\footnotesize",
         r"\begin{tabular}{@{}llccr@{}}", r"\toprule",
         r"Modelo & Sem. & Corregida (principal) & Anterior & $\Delta$ \\", r"\midrule"]
    deltas = []
    mo = old[old.week.isin(weeks)].groupby(["week", "model"]).auc.mean().unstack()
    mn = new[new.week.isin(weeks)].groupby(["week", "model"]).auc.mean().unstack()
    best_old, best_new = mo.idxmax(axis=1).to_dict(), mn.idxmax(axis=1).to_dict()
    for m in MOD:
        for k, w in enumerate(weeks):
            a = old[(old.model == m) & (old.week == w)].auc
            b = new[(new.model == m) & (new.week == w)].auc
            if len(b) == 0:
                continue
            dlt = b.mean() - a.mean()
            deltas.append(dlt)
            nom = rf"\multirow{{3}}{{*}}{{{NOM[m]}}}" if k == 0 else ""
            d4 = f"{dlt:+.4f}".replace("-", "$-$")
            d4 = "0.0000" if d4.endswith("0.0000") else d4
            ca = f"{b.mean():.3f} $\\pm$ {b.std():.3f}"
            cb = f"{a.mean():.3f} $\\pm$ {a.std():.3f}"
            if m == best_new[w]:
                ca = rf"\textbf{{{b.mean():.3f}}} $\pm$ {b.std():.3f}"
            if m == best_old[w]:
                cb = rf"\textbf{{{a.mean():.3f}}} $\pm$ {a.std():.3f}"
            L.append(f"{nom} & {w} & {ca} & {cb} & {d4} \\\\")
        if m != MOD[-1]:
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\end{table}"]
    open(os.path.join(OUT, "tab_mascara.tex"), "w").write("\n".join(L) + "\n")
    if deltas:
        print("máscara: |Δ| máximo %.4f, medio %.4f; semillas nuevas por modelo:" % (
            np.max(np.abs(deltas)), np.mean(np.abs(deltas))), new.groupby("model").seed.nunique().to_dict())
        # rango entre modelos con la máscara corregida
        nm = new[new.week.isin(weeks)].groupby(["week", "model"]).auc.mean().unstack()
        print(nm.round(3).to_string())
        print("rango por semana:", (nm.max(axis=1) - nm.min(axis=1)).round(3).to_dict())
        print("primero por semana:", nm.idxmax(axis=1).to_dict())
    r = pd.read_csv("results_mascara/reevaluacion.csv")
    r["modelo"] = r.archivo.str.replace(r"_s\d+$", "", regex=True)
    g = r.groupby(["experimento", "modelo", "semana"])[["auc_original", "auc_corregida"]].mean()
    g["dif"] = (g.auc_corregida - g.auc_original).abs()
    lim = g.index.get_level_values(0).str.contains("results_lim")
    print("reevaluación: |Δ| máx. de la media (sin P-Módulo) %.4f; semanas 4/8/12 %.4f; P-Módulo %.4f" % (
        g[~lim].dif.max(), g[~lim & g.index.get_level_values(2).isin(weeks)].dif.max(), g[lim].dif.max()))
    print("experimentos reevaluados:", g.index.get_level_values(0).nunique(),
          " archivos de predicciones:", r.groupby("experimento").archivo.nunique().sum())


def tabla_auditoria():
    """Tabla de la auditoría (results_auditoria/auditoria.csv) con el formato de la tesis."""
    a = pd.read_csv("results_auditoria/auditoria.csv")

    def miles(x):
        return f"{int(x):,}".replace(",", r"\,")

    def esc(t):
        return (str(t).replace("<=", r"$\le$").replace("<", "$<$").replace("_", r"\_")
                .replace("%", r"\%"))
    L = [r"\begin{table}[H]", r"\centering",
         r"\caption{Auditoría del procesamiento completo sobre los datos reales de OULAD, con la máscara de "
         r"cohorte corregida. Cada prueba reconstruye las variables desde los CSV y comprueba una regla del "
         r"protocolo. Casos: celdas (matrícula $\times$ semana $\times$ variable), registros o identificadores "
         r"comprobados, según la prueba.}",
         r"\label{tab:auditoria}", r"\scriptsize",
         r"\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}p{2.6cm} >{\raggedright\arraybackslash}X r r "
         r">{\raggedright\arraybackslash}p{2.1cm}}",
         r"\toprule", r"Regla & Prueba & Casos & Incumpl. & Resultado \\", r"\midrule"]
    previa = None
    for _, r in a.iterrows():
        regla = esc(r.regla) if r.regla != previa else ""      # no repetir la regla del grupo
        previa = r.regla
        prueba = esc(r.prueba).replace("'", "")
        prueba = re.sub(r"(\d),(\d{3})", r"\1\\,\2", prueba)            # 2,963 -> 2\,963
        L.append(f"{regla} & {prueba} & {miles(r.casos)} & {miles(r.incumplimientos)} & {esc(r.resultado)} \\\\")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    open(os.path.join(OUT, "tab_auditoria.tex"), "w").write("\n".join(L) + "\n")
    print(a[["prueba", "casos", "incumplimientos", "resultado"]].to_string())


if __name__ == "__main__":
    tabla_bootstrap()
    tabla_mascara()
    if os.path.exists("results_auditoria/auditoria.csv"):
        tabla_auditoria()
