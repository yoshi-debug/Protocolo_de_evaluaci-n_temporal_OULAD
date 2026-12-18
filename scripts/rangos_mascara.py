"""
rangos_mascara.py — Orden de los modelos con el bloque de la corrección de la cohorte (tesis v5).
==================================================================================================

Añade al análisis del orden de los modelos (scripts/analisis_obs4.py, sección 3) un bloque nuevo,
"Máscara", que compara la comparación principal con la máscara anterior (results, solo retiro)
y con la corregida (results_v5, matrícula y retiro), ambas con 10 semillas. Reutiliza los
rangos y los IC ya calculados para los bloques de fuga, cohorte y mezcla (results_obs4/rangos.csv
y results_obs4/log.json) y regenera:

    tablas/tab_rangos.tex, figuras/fig_rangos_mapa.pdf, figuras/fig_rangos_conectados.pdf

Uso:
    python scripts/rangos_mascara.py /ruta/a/tesis_latex
"""
import ast
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cmh.stats import paired_bootstrap_auc  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "tesis/latex"
TAB, FIG = os.path.join(OUT, "tablas"), os.path.join(OUT, "figuras")
W = [4, 8, 12]
MOD = ["cmh_transformer", "lstm", "gru", "logreg", "hgb"]
NP = {"cmh_transformer": "CMH-Transformer", "lstm": "LSTM", "gru": "GRU", "logreg": "Regresión logística",
      "hgb": "Gradient boosting"}
COL = {"cmh_transformer": "#2A78D6", "lstm": "#1BAF7A", "gru": "#E0A100", "logreg": "#E66BA8", "hgb": "#6A4FD6"}
AB = {"cmh_transformer": "CMH", "lstm": "LSTM", "gru": "GRU", "logreg": "RL", "hgb": "GB"}
BL = {"mascara": "Máscara", "fuga": "Fuga", "cohorte": "Cohorte", "mezcla": "Mezcla"}
MASC = {"Máscara anterior": "results/temporal", "Máscara corregida": "results_v5/temporal"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def avg_preds(d, m):
    zs = [np.load(f) for f in sorted(glob.glob(os.path.join(d, "preds", f"{m}_s*.npz")))]
    return dict(prob=np.mean([z["prob"] for z in zs], 0), y=zs[0]["y"], alive=zs[0]["alive"])


# --- rangos: bloques existentes + bloque de la máscara --------------------------------------
GR = pd.read_csv("results_obs4/rangos.csv")
GR = GR[GR.grupo != "mascara"]
filas = []
for cond, d in MASC.items():
    mu = pd.read_csv(os.path.join(d, "metrics.csv")).query("model in @MOD").groupby(["model", "week"]).auc.mean()
    for (m, w), v in mu.items():
        if w in W:
            filas.append(dict(grupo="mascara", cond=cond, week=w, model=m, auc=v))
GR = pd.concat([pd.DataFrame(filas), GR], ignore_index=True)
GR["rank"] = GR.groupby(["grupo", "cond", "week"]).auc.rank(ascending=False, method="min").astype(int)
GR.to_csv("results_obs4/rangos_v5.csv", index=False)

GAPS = {}
for k, v in json.load(open("results_obs4/log.json"))["gaps_ci"].items():
    GAPS[ast.literal_eval(k)] = tuple(v)


def gap_ci(g, c, w, m1, m2):
    key = (g, c, w, m1, m2)
    if key not in GAPS and g == "mascara":
        a, b = avg_preds(MASC[c], m1), avg_preds(MASC[c], m2)
        msk = a["alive"][:, w - 1]
        _, lo, hi, _ = paired_bootstrap_auc(a["y"][msk], a["prob"][msk, w - 1], b["prob"][msk, w - 1], n_boot=1000)
        GAPS[key] = (lo, hi)
    return GAPS.get(key)


COLS = [("mascara", "Máscara anterior"), ("mascara", "Máscara corregida"),
        ("fuga", "P0"), ("fuga", "P1"), ("fuga", "P2"), ("fuga", "P3"), ("cohorte", "P0 (activas)"),
        ("cohorte", "Todas las matrículas"), ("mezcla", "E2 temporal"), ("mezcla", "E2 mezclado")]
CLAB = ["Máscara\nanterior", "Máscara\ncorregida", "P0", "P1\nactividad", "P2\nevaluac.", "P3\nambas",
        "P0\nactivas", "Todas", "E2\ntemporal", "E2\nmezclado"]

# --- mapa de posiciones -----------------------------------------------------------------------
cmap = mcolors.ListedColormap(["#08306B", "#2171B5", "#6BAED6", "#C6DBEF", "#F7FBFF"])
fig, axs = plt.subplots(3, 1, figsize=(10.5, 9.6))
for j, w in enumerate(W):
    ax = axs[j]
    M_ = np.full((len(MOD), len(COLS)), np.nan)
    A_ = np.full((len(MOD), len(COLS)), np.nan)
    for i, m in enumerate(MOD):
        for k, (g, c) in enumerate(COLS):
            r_ = GR[(GR.grupo == g) & (GR.cond == c) & (GR.week == w) & (GR.model == m)]
            if len(r_):
                M_[i, k], A_[i, k] = r_["rank"].iloc[0], r_["auc"].iloc[0]
    ax.imshow(M_, cmap=cmap, vmin=0.5, vmax=5.5, aspect="auto")
    for i in range(len(MOD)):
        for k in range(len(COLS)):
            if np.isfinite(M_[i, k]):
                ax.text(k, i, f"{int(M_[i, k])}.º · {A_[i, k]:.3f}", ha="center", va="center", fontsize=7,
                        color="white" if M_[i, k] <= 2 else "#1a1a1a")
    for x in (1.5, 5.5, 7.5):
        ax.axvline(x, color="white", lw=3)
    ax.set_xticks(range(len(COLS)))
    ax.set_xticklabels(CLAB, fontsize=7)
    ax.set_yticks(range(len(MOD)))
    ax.set_yticklabels([NP[m] for m in MOD])
    ax.set_title(f"Semana {w}   (posición según ROC-AUC · ROC-AUC medio)", fontsize=9)
    ax.grid(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_rangos_mapa.pdf"), bbox_inches="tight")
plt.close(fig)

# --- posiciones conectadas --------------------------------------------------------------------
PAIRS = [(("mascara", "Máscara anterior"), ("mascara", "Máscara corregida"), "Máscara anterior → corregida"),
         (("fuga", "P0"), ("fuga", "P1"), "P0 → P1"), (("fuga", "P0"), ("fuga", "P2"), "P0 → P2"),
         (("fuga", "P0"), ("fuga", "P3"), "P0 → P3"),
         (("cohorte", "P0 (activas)"), ("cohorte", "Todas las matrículas"), "Activas → todas"),
         (("mezcla", "E2 temporal"), ("mezcla", "E2 mezclado"), "Temporal → mezclado")]
fig, axs = plt.subplots(3, len(PAIRS), figsize=(13.5, 7.5), sharey=True)
for r, w in enumerate(W):
    for k, (a, b, t) in enumerate(PAIRS):
        ax = axs[r, k]
        for m in MOD:
            ra = GR[(GR.grupo == a[0]) & (GR.cond == a[1]) & (GR.week == w) & (GR.model == m)]["rank"]
            rb = GR[(GR.grupo == b[0]) & (GR.cond == b[1]) & (GR.week == w) & (GR.model == m)]["rank"]
            if len(ra) and len(rb):
                ax.plot([0, 1], [ra.iloc[0], rb.iloc[0]], "-o", color=COL[m], lw=1.8, ms=4, label=NP[m])
        ax.set_xlim(-0.25, 1.25)
        ax.set_ylim(5.5, 0.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["antes", "después"], fontsize=7.5)
        ax.set_yticks(range(1, 6))
        ax.grid(True, color="#e6e6e6", lw=0.6)
        if r == 0:
            ax.set_title(t, fontsize=8)
        if k == 0:
            ax.set_ylabel(f"Semana {w}\nposición (1 = mejor)")
h, lab = axs[0, 0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.035, 1, 1))
fig.savefig(os.path.join(FIG, "fig_rangos_conectados.pdf"), bbox_inches="tight")
plt.close(fig)

# --- tabla ------------------------------------------------------------------------------------
L = ["\\begin{table}[H]", "\\centering",
     "\\caption{Orden de los modelos por condición: modelo en primer lugar, diferencia de ROC-AUC entre el primero y el "
     "segundo, y rango entre el mejor y el peor de los cinco (medias entre semillas). Las condiciones de cada bloque "
     "comparten modelos, semillas y conjunto de prueba. El bloque de la máscara usa 10 semillas; los demás, la máscara "
     "anterior (Tabla~\\ref{tab:experimentos}).}", "\\label{tab:rangos}", "\\scriptsize",
     "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{@{}llccccccccc@{}}", "\\toprule",
     " & & \\multicolumn{3}{c}{Semana 4} & \\multicolumn{3}{c}{Semana 8} & \\multicolumn{3}{c}{Semana 12} \\\\",
     "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}",
     "Bloque & Condición & 1.º & 1.º$-$2.º & Rango & 1.º & 1.º$-$2.º & Rango & 1.º & 1.º$-$2.º & Rango \\\\",
     "\\midrule"]
prev = None
for g, c in COLS:
    cs = []
    for w in W:
        d = GR[(GR.grupo == g) & (GR.cond == c) & (GR.week == w)].sort_values("auc", ascending=False)
        gap = f"{d.auc.iloc[0] - d.auc.iloc[1]:.3f}"
        if g in ("fuga", "cohorte", "mascara"):
            ci = gap_ci(g, c, w, d.model.iloc[0], d.model.iloc[1])
            if ci is not None and ci[0] <= 0 <= ci[1]:
                gap += "$^{\\dagger}$"
        cs += [AB[d.model.iloc[0]], gap, f"{d.auc.iloc[0] - d.auc.iloc[-1]:.3f}"]
    if prev is not None and prev != g:
        L.append("\\addlinespace")
    L.append(f"{BL[g] if prev != g else ''} & {c} & " + " & ".join(cs) + " \\\\")
    prev = g
L += ["\\bottomrule", "\\end{tabular}}",
      "\\par\\smallskip{\\footnotesize RL: regresión logística; GB: \\textit{gradient boosting}. $^{\\dagger}$: el IC 95\\,\\% "
      "del \\textit{bootstrap} pareado de la diferencia entre el primero y el segundo contiene el 0, es decir, el primer lugar no "
      "se distingue del segundo. En el bloque de mezcla no se guardaron predicciones y la diferencia se interpreta con la "
      "variabilidad entre semillas.\\par}", "\\end{table}"]
open(os.path.join(TAB, "tab_rangos.tex"), "w").write("\n".join(L) + "\n")
for (g, c, w, m1, m2), ci in GAPS.items():
    if g == "mascara":
        print(c, w, m1, m2, np.round(ci, 4))
print(GR[GR.grupo == "mascara"].pivot_table(index=["cond", "week"], columns="model", values="rank"))
