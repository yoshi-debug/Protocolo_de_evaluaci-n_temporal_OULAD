"""Genera las tablas LaTeX de los experimentos de control E1, E2 y E3 (tesis CMH)."""
import glob, os, sys
import pandas as pd
MAIN = sys.argv[1] if len(sys.argv) > 1 else "results/temporal/metrics.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "tesis/tablas"
os.makedirs(OUT, exist_ok=True)
N = {"cmh_transformer": "CMH-Transformer", "lstm": "LSTM", "gru": "GRU", "logreg": "Regresión logística",
     "hgb": "\\textit{Gradient boosting}", "sakt_mod_replica": "Prototipo inicial propio", "transformer_last": "CMH último paso"}
W = [4, 8, 12]
def f(x, d=3): return "--" if pd.isna(x) else f"{x:+.{d}f}" if d < 0 else f"{x:.3f}"
def sg(x): return "--" if pd.isna(x) else f"{x:+.3f}"

# ---------- E1: sin notas (semillas 0-2) vs con notas (mismas semillas)
m = pd.read_csv(MAIN)
full = m[(m.seed < 3) & m.week.isin(W)].groupby(["model", "week"]).auc.mean()
fs = [pd.read_csv(p) for p in glob.glob("results_extra/e1_*/temporal/metrics.csv")]
sn = pd.concat(fs); sn = sn[sn.week.isin(W)].copy(); sn["model"] = sn.model.str.replace("_sin_notas", "").replace({"cmh": "cmh_transformer"})
nseed = sn.groupby("model").seed.nunique()
sn = sn.groupby(["model", "week"]).auc.mean()
L = ["\\begin{table}[H]", "\\centering",
     "\\caption{E1. ROC-AUC sin las variables derivadas de notas frente al protocolo completo (mismas semillas 0--2). $\\Delta$ = sin notas $-$ con notas.}",
     "\\label{tab:e1}", "\\small", "\\begin{tabular}{@{}l ccc ccc@{}}", "\\toprule",
     " & \\multicolumn{3}{c}{ROC-AUC sin notas} & \\multicolumn{3}{c}{$\\Delta$ frente a con notas} \\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", "Modelo & Sem.~4 & Sem.~8 & Sem.~12 & Sem.~4 & Sem.~8 & Sem.~12 \\\\", "\\midrule"]
for k in ["cmh_transformer", "lstm", "logreg", "hgb"]:
    if k not in nseed.index: continue
    a = [f"{sn.get((k, w), float('nan')):.3f}" for w in W]
    d = [sg(sn.get((k, w), float('nan')) - full.get((k, w), float('nan'))) for w in W]
    tag = "" if nseed[k] == 3 else f" ({nseed[k]} sem.)"
    L.append(f"{N[k]}{tag} & " + " & ".join(a + d) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(OUT, "tab_e1.tex"), "w").write("\n".join(L) + "\n")

# ---------- E2: mezcla de periodos, misma cohorte de prueba
C = pd.read_csv("results_extra/controles/controles.csv")
e2 = C[C.exp == "E2"].groupby(["model", "week", "arm"])[["auc", "ece"]].mean().unstack()
L = ["\\begin{table}[H]", "\\centering",
     "\\caption{E2. Efecto aislado de mezclar periodos: misma cohorte de prueba (mitad de 2014J) y mismo tamaño de entrenamiento (media de 3 semillas). $\\Delta$ = mezclado $-$ temporal.}",
     "\\label{tab:e2}", "\\small", "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{@{}ll ccc cc@{}}", "\\toprule",
     "Modelo & Sem. & AUC temporal & AUC mezclado & $\\Delta$ AUC & ECE temporal & ECE mezclado \\\\", "\\midrule"]
for k in ["lstm", "logreg", "hgb"]:
    for i, w in enumerate(W):
        r = e2.loc[(k, w)]
        L.append(f"{N[k] if i == 0 else ''} & {w} & {r[('auc','temporal')]:.3f} & {r[('auc','mezclado')]:.3f} & "
                 f"{sg(r[('auc','mezclado')] - r[('auc','temporal')])} & {r[('ece','temporal')]:.3f} & {r[('ece','mezclado')]:.3f} \\\\")
    L.append("\\addlinespace")
L[-1] = "\\bottomrule"; L += ["\\end{tabular}}", "\\end{table}"]
open(os.path.join(OUT, "tab_e2.tex"), "w").write("\n".join(L) + "\n")

# ---------- E3: cohorte activa vs todas las matrículas (predicciones del experimento principal)
E = pd.read_csv("results_extra/e3_cohorte.csv")
e3 = E.groupby(["model", "week", "eval"]).auc.mean().unstack()
L = ["\\begin{table}[H]", "\\centering",
     "\\caption{E3. ROC-AUC evaluando solo las matrículas activas (protocolo) o todas las matrículas de 2014J, con las mismas predicciones (media de 10 semillas). $\\Delta$ = todas $-$ activas.}",
     "\\label{tab:e3}", "\\small", "\\begin{tabular}{@{}l ccc ccc@{}}", "\\toprule",
     " & \\multicolumn{3}{c}{Solo activas} & \\multicolumn{3}{c}{$\\Delta$ al evaluar a todas} \\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", "Modelo & Sem.~4 & Sem.~8 & Sem.~12 & Sem.~4 & Sem.~8 & Sem.~12 \\\\", "\\midrule"]
for k in ["cmh_transformer", "lstm", "gru", "logreg", "hgb", "sakt_mod_replica"]:
    a = [f"{e3.loc[(k, w), 'activa']:.3f}" for w in W]
    d = [sg(e3.loc[(k, w), 'todos'] - e3.loc[(k, w), 'activa']) for w in W]
    L.append(f"{N[k]} & " + " & ".join(a + d) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(OUT, "tab_e3.tex"), "w").write("\n".join(L) + "\n")
# orden de modelos (principales) por semana y evaluación
for w in W:
    for ev in ["activa", "todos"]:
        s = e3.xs(w, level="week")[ev].loc[["cmh_transformer", "lstm", "gru", "logreg", "hgb"]].sort_values(ascending=False)
        print(w, ev, " > ".join(f"{k}:{v:.3f}" for k, v in s.items()))
print("tablas listas")
