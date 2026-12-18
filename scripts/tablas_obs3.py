"""
tablas_obs3.py — Tablas y figuras de la versión final de la tesis (observaciones del revisor).
=============================================================================================

Lee los CSV de todos los experimentos y escribe en <OUT>/tablas/*.tex y <OUT>/figuras/*.pdf.
Cada bloque se salta si su CSV todavía no existe, así se puede ejecutar varias veces.

    python scripts/tablas_obs3.py tesis/latex
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "tesis/latex"
TAB, FIG = os.path.join(OUT, "tablas"), os.path.join(OUT, "figuras")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
W = [4, 8, 12]
N = {"cmh_transformer": "CMH-Transformer", "lstm": "LSTM", "gru": "GRU", "logreg": "Regresión logística",
     "hgb": "\\textit{Gradient boosting}", "sakt_mod_replica": "Prototipo inicial propio$^{a}$",
     "transformer_last": "CMH, último paso", "lstm_last": "LSTM, último paso", "gru_last": "GRU, último paso"}
NP = {"cmh_transformer": "CMH-Transformer", "lstm": "LSTM", "gru": "GRU", "logreg": "Regresión logística",
      "hgb": "Gradient boosting", "sakt_mod_replica": "Prototipo inicial propio"}
COL = {"cmh_transformer": "#2A78D6", "lstm": "#1BAF7A", "gru": "#E0A100", "logreg": "#E66BA8", "hgb": "#6A4FD6",
       "sakt_mod_replica": "#E8602C"}
PRINC = ["cmh_transformer", "lstm", "gru", "logreg", "hgb"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
LOG = []


def ex(p):
    return os.path.exists(p)


def sg(x, d=3):
    if pd.isna(x):
        return "--"
    x = round(float(x), d)
    if x == 0:
        return f"{0:.{d}f}"
    return f"{x:+.{d}f}".replace("-", "$-$")


def ms(s, d=3):
    return f"{s.mean():.{d}f} $\\pm$ {s.std(ddof=1):.{d}f}" if len(s) > 1 else f"{s.mean():.{d}f}"


def write(name, lines):
    open(os.path.join(TAB, name), "w").write("\n".join(lines) + "\n")
    LOG.append(name)


def load_main():
    return pd.read_csv("results/temporal/metrics.csv")


def wil(a, b):
    """Wilcoxon pareado por semilla (bilateral)."""
    try:
        return wilcoxon(a, b).pvalue
    except ValueError:
        return float("nan")


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj


# --------------------------------------------------------------------------- principal + Brier
M = load_main()
g = M[M.week.isin(W)].groupby(["model", "week"])
L = ["\\begin{table}[H]", "\\centering",
     "\\caption{Desempeño en la partición temporal (media $\\pm$ d.e., 10 semillas). En negrita, el mejor valor de cada columna (mayor AUC; menor Brier y ECE).}",
     "\\label{tab:principal}", "\\footnotesize", "\\resizebox{\\textwidth}{!}{%",
     "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
     "Modelo & ROC-AUC sem.~4 & ROC-AUC sem.~8 & ROC-AUC sem.~12 & PR-AUC sem.~8 & Brier sem.~8 & ECE sem.~8 \\\\", "\\midrule"]
cols = [("auc", 4, max), ("auc", 8, max), ("auc", 12, max), ("prauc", 8, max), ("brier", 8, min), ("ece", 8, min)]
best = {}
for met, w, fn in cols:
    v = {k: M[(M.model == k) & (M.week == w)][met].mean() for k in PRINC}
    best[(met, w)] = fn(v, key=v.get)
for k in PRINC:
    cells = []
    for met, w, fn in cols:
        s = M[(M.model == k) & (M.week == w)][met]
        txt = ms(s)
        if best[(met, w)] == k:
            txt = "\\textbf{" + f"{s.mean():.3f}" + "} $\\pm$ " + f"{s.std(ddof=1):.3f}"
        cells.append(txt)
    L.append(f"{N[k]} & " + " & ".join(cells) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
write("tab_principal.tex", L)

# Brier en las tres semanas
L = ["\\begin{table}[H]", "\\centering",
     "\\caption{Puntaje de Brier en la partición temporal (media $\\pm$ d.e., 10 semillas; menor es mejor). Como referencia, un modelo que siempre predice la prevalencia de la semana obtiene $\\pi(1-\\pi)$.}",
     "\\label{tab:brier}", "\\small", "\\begin{tabular}{@{}lccc@{}}", "\\toprule",
     "Modelo & Semana 4 & Semana 8 & Semana 12 \\\\", "\\midrule"]
for k in PRINC:
    L.append(f"{N[k]} & " + " & ".join(ms(M[(M.model == k) & (M.week == w)].brier) for w in W) + " \\\\")
prev = {w: M[(M.model == 'cmh_transformer') & (M.week == w)].prev.mean() for w in W}
L.append("\\midrule")
L.append("Referencia $\\pi(1-\\pi)$ & " + " & ".join(f"{prev[w]*(1-prev[w]):.3f}" for w in W) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
write("tab_brier.tex", L)

# --------------------------------------------------------------------------- supervisión (PI3)
rl = [p for p in glob.glob("results_rnnlast_*/temporal/metrics.csv")]
if rl:
    R = pd.concat([pd.read_csv(p) for p in rl])
    A = pd.concat([M, R])
    L = ["\\begin{table}[H]", "\\centering",
         "\\caption{Supervisión en todas las semanas activas frente a solo la última, en los tres modelos secuenciales (media de 10 semillas). $\\Delta$ = todas $-$ última. * = significativo por Wilcoxon pareado por semilla con corrección de Holm sobre las tres semanas.}",
         "\\label{tab:supervision}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{@{}l l ccc ccc@{}}", "\\toprule",
         " & & \\multicolumn{3}{c}{ROC-AUC} & \\multicolumn{3}{c}{ECE} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
         "Modelo & Supervisión & Sem.~4 & Sem.~8 & Sem.~12 & Sem.~4 & Sem.~8 & Sem.~12 \\\\", "\\midrule"]
    for full, last, nm in [("cmh_transformer", "transformer_last", "CMH-Transformer"), ("lstm", "lstm_last", "LSTM"), ("gru", "gru_last", "GRU")]:
        def mm(k, w, c):
            return A[(A.model == k) & (A.week == w)].sort_values("seed")[c].to_numpy()
        ps = holm([wil(mm(full, w, "auc"), mm(last, w, "auc")) for w in W])
        L.append(f"\\multirow{{3}}{{*}}{{{nm}}} & Todas las semanas & " + " & ".join(f"{mm(full,w,'auc').mean():.3f}" for w in W) + " & " +
                 " & ".join(f"{mm(full,w,'ece').mean():.3f}" for w in W) + " \\\\")
        L.append(" & Último paso & " + " & ".join(f"{mm(last,w,'auc').mean():.3f}" for w in W) + " & " +
                 " & ".join(f"{mm(last,w,'ece').mean():.3f}" for w in W) + " \\\\")
        L.append(" & $\\Delta$ & " + " & ".join(sg(mm(full, w, 'auc').mean() - mm(last, w, 'auc').mean()) + ("*" if p < 0.05 else "") for w, p in zip(W, ps)) + " & " +
                 " & ".join(sg(mm(full, w, 'ece').mean() - mm(last, w, 'ece').mean()) for w in W) + " \\\\")
        L.append("\\addlinespace")
        ep = A[A.model == last].groupby("seed").epochs.first()
        LOG.append(f"{last}: épocas {ep.min()}-{ep.max()}")
    L[-1] = "\\bottomrule"
    L += ["\\end{tabular}", "\\end{table}"]
    write("tab_supervision.tex", L)
    # figura
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
    for ax, (full, last, nm) in zip(axs, [("cmh_transformer", "transformer_last", "CMH-Transformer"), ("lstm", "lstm_last", "LSTM"), ("gru", "gru_last", "GRU")]):
        for k, ls, lab in [(full, "-", "todas las semanas"), (last, "--", "último paso")]:
            s = A[A.model == k].groupby("week").auc
            mu, sd = s.mean(), s.std()
            ax.plot(mu.index, mu.values, ls, marker="o", ms=3, lw=2, color=COL[full], label=lab)
            ax.fill_between(mu.index, mu - sd, mu + sd, color=COL[full], alpha=0.15, lw=0)
        ax.set_title(nm); ax.set_xlabel("Semana de corte")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axs[0].set_ylabel("ROC-AUC (2014J)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_supervision.pdf")); plt.close(fig)

# --------------------------------------------------------------------------- partición aleatoria (con prototipo)
Rn = pd.read_csv("results/random/metrics.csv")
L = ["\\begin{table}[H]", "\\centering",
     "\\caption{ROC-AUC y ECE con partición aleatoria frente a temporal (media de 10 semillas). Diferencia = AUC aleatoria $-$ AUC temporal. Las dos particiones difieren en la cohorte de prueba, su tamaño y los periodos de entrenamiento.}",
     "\\label{tab:optimismo}", "\\footnotesize", "\\resizebox{\\textwidth}{!}{%",
     "\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
     "Modelo & Semana & AUC aleatoria & AUC temporal & Diferencia & ECE aleatoria & ECE temporal \\\\", "\\midrule"]
for k in ["cmh_transformer", "lstm", "logreg"]:
    for i, w in enumerate(W):
        ar, at = Rn[(Rn.model == k) & (Rn.week == w)], M[(M.model == k) & (M.week == w)]
        L.append(f"{('\\multirow{3}{*}{' + N[k] + '}') if i == 0 else ''} & {w} & {ar.auc.mean():.3f} & {at.auc.mean():.3f} & "
                 f"{sg(ar.auc.mean() - at.auc.mean())} & {ar.ece.mean():.3f} & {at.ece.mean():.3f} \\\\")
    L.append("\\addlinespace")
L[-1] = "\\bottomrule"
L += ["\\end{tabular}}", "\\end{table}"]
write("tab_optimismo.tex", L)

# --------------------------------------------------------------------------- E1: sin notas (10 semillas) + retrasos
e1 = glob.glob("results_extra/e1_*/temporal/metrics.csv")
if e1:
    S = pd.concat([pd.read_csv(p) for p in e1])
    S["model"] = S.model.str.replace("_sin_notas", "").replace({"cmh": "cmh_transformer"})
    S = S.drop_duplicates(["model", "seed", "week"])
    L = ["\\begin{table}[H]", "\\centering",
         "\\caption{E1. ROC-AUC sin las variables derivadas de notas frente al protocolo (media $\\pm$ d.e.; mismas semillas en ambas versiones). $\\Delta$ = sin notas $-$ con notas; * = significativo por Wilcoxon pareado con corrección de Holm.}",
         "\\label{tab:e1}", "\\footnotesize", "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{@{}l c ccc ccc@{}}", "\\toprule",
         " & & \\multicolumn{3}{c}{ROC-AUC sin notas} & \\multicolumn{3}{c}{$\\Delta$ frente a con notas} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}", "Modelo & Semillas & Sem.~4 & Sem.~8 & Sem.~12 & Sem.~4 & Sem.~8 & Sem.~12 \\\\", "\\midrule"]
    for k in ["cmh_transformer", "lstm", "logreg", "hgb"]:
        sk = S[S.model == k]; seeds = sorted(sk.seed.unique())
        if not seeds:
            continue
        cells, ds, ps = [], [], []
        for w in W:
            a = sk[sk.week == w].set_index("seed").auc.loc[seeds]
            b = M[(M.model == k) & (M.week == w)].set_index("seed").auc.loc[seeds]
            cells.append(ms(a)); ds.append((a - b).mean()); ps.append(wil(a.values, b.values))
        ps = holm(ps) if len(seeds) >= 6 else [1, 1, 1]
        L.append(f"{N[k]} & {len(seeds)} & " + " & ".join(cells) + " & " + " & ".join(sg(d) + ("*" if p < 0.05 else "") for d, p in zip(ds, ps)) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    write("tab_e1.tex", L)

ret = sorted(glob.glob("results_retraso/*/temporal/metrics.csv"))
if ret:
    rows = []
    for p in ret:
        v = p.split("/")[1].replace("_b", ""); r = pd.read_csv(p); r["variante"] = v; rows.append(r)
    R = pd.concat(rows)
    base = M[M.seed < 3].copy(); base["variante"] = "lag14_entrega"
    sn = pd.concat([pd.read_csv(p) for p in e1]) if e1 else pd.DataFrame()
    if len(sn):
        sn["model"] = sn.model.str.replace("_sin_notas", "").replace({"cmh": "cmh_transformer"})
        sn = sn[sn.seed < 3].drop_duplicates(["model", "seed", "week"]); sn["variante"] = "sin_notas"
    R = pd.concat([R, base, sn])
    order = [("lag0_entrega", "0 días desde la entrega (como LEAP)"), ("lag7_entrega", "7 días desde la entrega"),
             ("lag14_entrega", "14 días desde la entrega (protocolo)"), ("lag14_limite", "14 días desde la fecha límite (norma OU)"),
             ("lag21_entrega", "21 días desde la entrega"), ("sin_notas", "Sin variables de notas")]
    mods = ["lstm", "logreg", "hgb"]
    R = R[R.model.isin(mods)]
    L = ["\\begin{table}[H]", "\\centering",
         "\\caption{Sensibilidad al momento en que se considera conocida una nota: ROC-AUC en las semanas 4 y 12 (media de las semillas 0--2, por lo que la fila del protocolo difiere levemente de la Tabla~\\ref{tab:principal}, que usa 10 semillas) con LSTM, regresión logística (RL) y \\textit{gradient boosting} (GB).}",
         "\\label{tab:retraso}", "\\footnotesize", "\\resizebox{\\textwidth}{!}{%",
         "\\begin{tabular}{@{}l ccc ccc@{}}", "\\toprule",
         " & \\multicolumn{3}{c}{ROC-AUC semana 4} & \\multicolumn{3}{c}{ROC-AUC semana 12} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
         "Nota disponible & LSTM & RL & GB & LSTM & RL & GB \\\\", "\\midrule"]
    for v, lab in order:
        rv = R[R.variante == v]
        if rv.empty:
            continue
        c = []
        for w in [4, 12]:
            for k in mods:
                x = rv[(rv.model == k) & (rv.week == w)].auc
                c.append(f"{x.mean():.3f}" if len(x) else "--")
        L.append(f"{lab} & " + " & ".join(c) + " \\\\")
        s12 = {k: rv[(rv.model == k) & (rv.week == 12)].auc.mean() for k in mods}
        LOG.append(f"retraso {v} orden s12: " + " > ".join(f"{k}:{s12[k]:.3f}" for k in sorted(s12, key=lambda z: -np.nan_to_num(s12[z]))))
    L += ["\\bottomrule", "\\end{tabular}}", "\\par\\smallskip{\\footnotesize RL = regresión logística; GB = \\textit{gradient boosting}.\\par}", "\\end{table}"]
    write("tab_retraso.tex", L)

# --------------------------------------------------------------------------- E2 (10 semillas + CMH)
e2f = [p for p in ["results_extra/controles/controles.csv", "results_extra/controles_b/controles.csv", "results_extra/controles_c/controles.csv",
                   "results_extra/controles_cmh/controles.csv"] if ex(p)]
if e2f:
    C = pd.concat([pd.read_csv(p) for p in e2f]); C = C[C.exp == "E2"].drop_duplicates(["model", "seed", "week", "arm"])
    L = ["\\begin{table}[H]", "\\centering",
         "\\caption{E2. Efecto aislado de mezclar periodos: misma cohorte de prueba (mitad de 2014J) y mismo tamaño de entrenamiento (media $\\pm$ d.e.). $\\Delta$ = mezclado $-$ temporal; * = significativo por Wilcoxon pareado por semilla con corrección de Holm.}",
         "\\label{tab:e2}", "\\footnotesize", "\\resizebox{\\textwidth}{!}{%",
         "\\begin{tabular}{@{}l c c cc c cc@{}}", "\\toprule",
         "Modelo & Semillas & Sem. & AUC temporal & AUC mezclado & $\\Delta$ AUC & ECE temporal & ECE mezclado \\\\", "\\midrule"]
    for k in ["cmh_transformer", "lstm", "logreg", "hgb"]:
        ck = C[C.model == k]
        if ck.empty:
            continue
        ns = ck.seed.nunique(); ps = []
        for w in W:
            t = ck[(ck.week == w) & (ck.arm == "temporal")].set_index("seed").sort_index()
            mz = ck[(ck.week == w) & (ck.arm == "mezclado")].set_index("seed").sort_index()
            ps.append(wil(mz.auc.values, t.auc.values) if ns >= 6 else 1.0)
        ps = holm(ps)
        for i, w in enumerate(W):
            t = ck[(ck.week == w) & (ck.arm == "temporal")].set_index("seed").sort_index()
            mz = ck[(ck.week == w) & (ck.arm == "mezclado")].set_index("seed").sort_index()
            L.append(f"{N[k] if i == 0 else ''} & {ns if i == 0 else ''} & {w} & {ms(t.auc)} & {ms(mz.auc)} & "
                     f"{sg(mz.auc.mean() - t.auc.mean())}{'*' if ps[i] < 0.05 else ''} & {t.ece.mean():.3f} & {mz.ece.mean():.3f} \\\\")
        L.append("\\addlinespace")
    L[-1] = "\\bottomrule"
    L += ["\\end{tabular}}", "\\end{table}"]
    write("tab_e2.tex", L)
    for w in W:
        for arm in ["temporal", "mezclado"]:
            s = C[(C.week == w) & (C.arm == arm) & C.model.isin(["lstm", "logreg", "hgb"])].groupby("model").auc.mean().sort_values(ascending=False)
            LOG.append(f"E2 s{w} {arm}: " + " > ".join(f"{k}:{v:.3f}" for k, v in s.items()))

# --------------------------------------------------------------------------- costo
if ex("results_extra/perfil_costo.csv"):
    P = pd.read_csv("results_extra/perfil_costo.csv").set_index("modelo")
    tt = M.groupby(["model", "seed"]).train_sec.first().groupby("model").mean()
    ep = M.groupby(["model", "seed"]).epochs.first().groupby("model").agg(["mean", "min", "max"])
    L = ["\\begin{table}[H]", "\\centering",
         "\\caption{Costo computacional. Entrenamiento: media por semilla en la primera ejecución de la comparación principal, con la máscara anterior (CPU AMD Ryzen, sin GPU); la máscara corregida no cambia la arquitectura ni el tamaño de los datos. Parámetros, memoria e inferencia: medidos con la semilla 0 en un proceso aislado de un hilo. Memoria = aumento del pico de memoria del proceso sobre la ya ocupada por los datos. Inferencia = predicción de las 10\\,204 matrículas de 2014J en todos los cortes.}",
         "\\label{tab:costo}", "\\footnotesize", "\\resizebox{\\textwidth}{!}{%",
         "\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
         "Modelo & Parámetros & Entrenamiento (s) & Épocas (mín.--máx.) & Memoria (MB) & Inferencia (s) \\\\", "\\midrule"]
    for k in ["cmh_transformer", "gru", "lstm", "hgb", "logreg"]:
        if k not in P.index:
            continue
        par = f"{int(P.loc[k, 'parametros']):,}".replace(",", "\\,")
        if k == "logreg":
            par += "$^{a}$"
        if k == "hgb":
            par += "$^{b}$"
        e = "--" if k in ("logreg", "hgb") else f"{ep.loc[k,'mean']:.1f} ({int(ep.loc[k,'min'])}--{int(ep.loc[k,'max'])})"
        nm = N[k] + (" (11 cortes)" if k in ("logreg", "hgb") else "")
        L.append(f"{nm} & {par} & {tt[k]:.0f} & {e} & {P.loc[k,'rss_modelo_mb']:.0f} & {P.loc[k,'inferencia_s']:.2f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}}",
          "\\par\\smallskip{\\footnotesize $^{a}$ Coeficientes de los 11 modelos. $^{b}$ Nodos de los árboles de los 11 modelos.\\par}",
          "\\end{table}"]
    write("tab_costo.tex", L)
    LOG.append("ratio train cmh/lstm = %.2f ; cmh/logreg = %.2f" % (tt["cmh_transformer"] / tt["lstm"], tt["cmh_transformer"] / tt["logreg"]))

# --------------------------------------------------------------------------- protocolos publicados
def todos_auc(pred_glob, weeks):
    """AUC sobre todas las matrículas a partir de las probabilidades guardadas."""
    from sklearn.metrics import roc_auc_score
    out = []
    for p in sorted(glob.glob(pred_glob)):
        z = np.load(p); prob, y = z["prob"], z["y"]
        name = os.path.basename(p).rsplit("_s", 1)[0]; seed = int(os.path.basename(p).rsplit("_s", 1)[1].split(".")[0])
        for w in weeks:
            out.append(dict(model=name, seed=seed, week=w, auc=roc_auc_score(y, prob[:, w - 1])))
    return pd.DataFrame(out)


prot = {}
if ex("results_anual/anual/metrics.csv"):
    prot["anual_activas"] = pd.concat([pd.read_csv(p) for p in glob.glob("results_anual*/anual/metrics.csv")])
    prot["anual_todas"] = pd.concat([todos_auc(f"{d}/anual/preds/*.npz", [2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32]) for d in glob.glob("results_anual*")])
if ex("results_leap/random/metrics.csv"):
    prot["leap_activas"] = pd.read_csv("results_leap/random/metrics.csv")
    prot["leap_todas"] = todos_auc("results_leap/random/preds/*.npz", [2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32])
lim = glob.glob("results_lim/module_*/metrics.csv")
if lim:
    prot["modulo"] = pd.concat([pd.read_csv(p).assign(mod=p.split("module_")[1][:3]) for p in lim])
PUB = {  # cifras publicadas (ROC-AUC); semana = día/7
    "LEAP (Le et al., 2026)": dict(x=[1, 2, 3, 4, 5, 6, 7, 8], y=[0.7151, 0.7404, 0.7851, 0.8055, 0.8212, 0.8281, 0.8406, 0.8602], m="s"),
    "KG twin (Lê et al., 2026)": dict(x=[4, 8, 12], y=[0.735, 0.809, 0.842], m="D"),
    "Wu et al. (2026), 2013→2014": dict(x=[4], y=[0.747], m="^"),
    "Shaikhanova et al. (2025)": dict(x=[2], y=[0.789], m="v"),
    "Lim (2026), módulo excluido": dict(x=[1, 2, 4], y=[0.654, 0.667, 0.661], m="P"),
    "Sartana et al. (2026), CV aleatoria": dict(x=[4, 60 / 7, 90 / 7], y=[0.656, 0.742, 0.810], m="X"),
}
fig, ax = plt.subplots(figsize=(7.2, 4.0))
s = M[M.model == "cmh_transformer"].groupby("week").auc; mu = s.mean()
band = M[M.model.isin(PRINC)].groupby(["week", "model"]).auc.mean().groupby("week").agg(["min", "max"])
ax.fill_between(band.index, band["min"], band["max"], color="#2A78D6", alpha=0.18, lw=0, label="Esta tesis: rango de los 5 modelos")
ax.plot(mu.index, mu.values, "-o", color="#2A78D6", lw=2.2, ms=3.5, label="Esta tesis: CMH-Transformer")
cols = ["#E8602C", "#6A4FD6", "#1BAF7A", "#E0A100", "#7a7a7a", "#E66BA8"]
for (lab, d), c in zip(PUB.items(), cols):
    ax.plot(d["x"], d["y"], marker=d["m"], ls="--" if len(d["x"]) > 1 else "", color=c, lw=1.2, ms=6, label=lab)
ax.set_xlim(0.5, 14); ax.set_ylim(0.62, 0.90)
ax.set_xlabel("Semana de corte (día / 7)"); ax.set_ylabel("ROC-AUC")
ax.legend(frameon=False, fontsize=7.2, loc="lower right", ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_literatura.pdf")); plt.close(fig)

if prot:
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    def curve(df, model, label, color, ls="-", marker="o"):
        d = df[df.model == model]
        if d.empty:
            return
        s = d.groupby("week").auc.mean()
        ax.plot(s.index, s.values, ls, marker=marker, ms=3.5, lw=1.8, color=color, label=label)
    curve(M, "hgb", "Protocolo de esta tesis (2014J, activas)", "#2A78D6")
    if "leap_todas" in prot:
        curve(prot["leap_todas"], "hgb", "P-LEAP: aleatoria, nota al entregar, todas", "#E8602C", "--", "s")
    if "anual_todas" in prot:
        curve(prot["anual_todas"], "hgb", "P-Anual: 2013→2014, todas (como KG twin)", "#6A4FD6", "--", "D")
    if "anual_activas" in prot:
        curve(prot["anual_activas"], "hgb", "P-Anual: 2013→2014, activas (como Wu)", "#1BAF7A", "-", "^")
    if "modulo" in prot:
        d = prot["modulo"]; d = d[d.model == "hgb"].groupby("week").auc.mean()
        ax.plot(d.index, d.values, ":", marker="P", ms=4, lw=1.8, color="#7a7a7a", label="P-Módulo: módulo excluido, sin notas")
    # cifras publicadas (marcadores huecos, mismo color que su reproducción)
    pubs = [([1, 2, 3, 4, 5, 6, 7, 8], [0.7151, 0.7404, 0.7851, 0.8055, 0.8212, 0.8281, 0.8406, 0.8602], "#E8602C", "s", "LEAP publicado (Le et al., 2026)"),
            ([4, 8, 12], [0.735, 0.809, 0.842], "#6A4FD6", "D", "KG twin publicado (Lê et al., 2026)"),
            ([4], [0.7352], "#1BAF7A", "^", "Wu et al. (2026) publicado, HistGB"),
            ([1, 2, 4], [0.654, 0.667, 0.661], "#7a7a7a", "P", "Lim (2026) publicado, RL")]
    for x, y, c, m, lab in pubs:
        ax.plot(x, y, ls="", marker=m, ms=7, mfc="none", mec=c, mew=1.6, label=lab)
    ax.set_xlim(0.5, 14.5)
    ax.set_xlabel("Semana de corte"); ax.set_ylabel("ROC-AUC (gradient boosting)")
    ax.legend(frameon=False, fontsize=6.8, loc="lower right", ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_protocolos.pdf")); plt.close(fig)
    # tabla
    def val(df, model, w, extra=None):
        d = df[(df.model == model) & (df.week == w)]
        return d.auc.mean() if len(d) else float("nan")
    filas = [("Protocolo de esta tesis", M, "2014J, cohorte activa, nota +14 d")]
    if "leap_todas" in prot:
        filas.append(("P-LEAP", prot["leap_todas"], "aleatoria, nota al entregar, todas las matrículas"))
    if "anual_todas" in prot:
        filas.append(("P-Anual (todas)", prot["anual_todas"], "2013$\\to$2014, todas las matrículas"))
    if "anual_activas" in prot:
        filas.append(("P-Anual (activas)", prot["anual_activas"], "2013$\\to$2014, cohorte activa"))
    if "modulo" in prot:
        filas.append(("P-Módulo", prot["modulo"].groupby(["model", "week"]).auc.mean().reset_index(), "módulo excluido, sin notas, activas"))
    L = ["\\begin{table}[H]", "\\centering",
         "\\caption{Protocolos publicados adaptados al mismo pipeline (mismas variables y modelos de esta tesis): ROC-AUC de \\textit{gradient boosting} y de regresión logística en las semanas 2, 4, 8 y 12.}",
         "\\label{tab:protocolos}", "\\footnotesize", "\\resizebox{\\textwidth}{!}{%",
         "\\begin{tabular}{@{}l >{\\raggedright\\arraybackslash}p{4.4cm} cccc cccc@{}}", "\\toprule",
         " & & \\multicolumn{4}{c}{\\textit{Gradient boosting}} & \\multicolumn{4}{c}{Regresión logística} \\\\",
         "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
         "Protocolo & Decisiones & S2 & S4 & S8 & S12 & S2 & S4 & S8 & S12 \\\\", "\\midrule"]
    for nm, df, desc in filas:
        c = [f"{val(df, k, w):.3f}" for k in ["hgb", "logreg"] for w in [2, 4, 8, 12]]
        L.append(f"{nm} & {desc} & " + " & ".join(c) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    write("tab_protocolos.tex", L)
    for nm, df, desc in filas:
        LOG.append(f"{nm}: " + " ".join(f"{k}{w}={val(df,k,w):.3f}" for k in ["hgb", "logreg"] for w in [2, 4, 8, 12]))
    if "anual_activas" in prot:
        A2 = prot["anual_activas"]
        for w in W:
            s = A2[A2.week == w].groupby("model").auc.mean().sort_values(ascending=False)
            LOG.append(f"anual activas s{w}: " + " > ".join(f"{k}:{v:.3f}" for k, v in s.items()))
        At = prot["anual_todas"]
        for w in W:
            s = At[At.week == w].groupby("model").auc.mean().sort_values(ascending=False)
            LOG.append(f"anual todas s{w}: " + " > ".join(f"{k}:{v:.3f}" for k, v in s.items()))

# --------------------------------------------------------------------------- HPO
if ex("results_hpo/metrics.csv"):
    H = pd.read_csv("results_hpo/metrics.csv"); B = pd.read_csv("results_hpo/busqueda.csv")
    L = ["\\begin{table}[H]", "\\centering",
         "\\caption{Búsqueda de hiperparámetros: configuración elegida por AUC de validación y ROC-AUC en 2014J (media $\\pm$ d.e. de 3 semillas), frente a la configuración fija del experimento principal (mismas semillas 0--2).}",
         "\\label{tab:hpo-res}", "\\footnotesize", "\\resizebox{\\textwidth}{!}{%",
         "\\begin{tabular}{@{}l >{\\raggedright\\arraybackslash}p{4.0cm} ccc ccc@{}}", "\\toprule",
         " & & \\multicolumn{3}{c}{Con búsqueda} & \\multicolumn{3}{c}{$\\Delta$ frente a fija} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
         "Modelo & Configuración elegida & Sem.~4 & Sem.~8 & Sem.~12 & Sem.~4 & Sem.~8 & Sem.~12 \\\\", "\\midrule"]
    for k in PRINC:
        hk = H[H.model == k]
        if hk.empty:
            continue
        cfg = hk.config.iloc[0].replace("{", "").replace("}", "").replace("'", "").replace("_", "\\_")
        c, d = [], []
        for w in W:
            a = hk[hk.week == w].auc; b = M[(M.model == k) & (M.week == w) & (M.seed < hk.seed.nunique())].auc
            c.append(ms(a)); d.append(sg(a.mean() - b.mean()))
        L.append(f"{N[k]} & {cfg} & " + " & ".join(c + d) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    write("tab_hpo_res.tex", L)
    for w in W:
        s = H[H.week == w].groupby("model").auc.mean().sort_values(ascending=False)
        LOG.append(f"HPO s{w}: " + " > ".join(f"{k}:{v:.3f}" for k, v in s.items()))

print("\n".join(LOG))

# --------------------------------------------------------------------------- ablaciones (Δ = diferencia de medias)
SIG = pd.read_csv("results/temporal/significance.csv")
L = ["\\begin{table}[H]", "\\centering",
     "\\caption{Ablación de la posición del CMH en la partición temporal: ROC-AUC medio (10 semillas) y diferencia de medias frente al CMH completo ($\\Delta$ = CMH completo $-$ variante). * = significativo en \\textit{bootstrap} y Wilcoxon con corrección de Holm; $\\dagger$ = significativo solo en \\textit{bootstrap}.}",
     "\\label{tab:ablacion}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
     "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
     " & \\multicolumn{2}{c}{Semana 4} & \\multicolumn{2}{c}{Semana 8} & \\multicolumn{2}{c}{Semana 12} \\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
     "Variante & AUC & $\\Delta$ & AUC & $\\Delta$ & AUC & $\\Delta$ \\\\", "\\midrule"]
ref = {w: M[(M.model == "cmh_transformer") & (M.week == w)].auc.mean() for w in W}
L.append("CMH completo & " + " & ".join(f"{ref[w]:.3f} & ---" for w in W) + " \\\\")
# Solo la ablación de la posición (Anexo A). La supervisión en el último paso se compara en los tres
# modelos secuenciales (tab_supervision) y las familias de variables en los cinco (tab_familias).
for k, lab in [("cmh_no_week_emb", "Sin \\textit{embedding} de semana")]:
    c = []
    for w in W:
        v = M[(M.model == k) & (M.week == w)].auc.mean()
        r = SIG[(SIG.model == k) & (SIG.week == w)].iloc[0]
        mark = "*" if (r.p_bootstrap_holm < 0.05 and r.p_wilcoxon_holm < 0.05) else ("$\\dagger$" if r.p_bootstrap_holm < 0.05 else "")
        c.append(f"{v:.3f} & {sg(ref[w] - v)}{mark}")
    L.append(f"{lab} & " + " & ".join(c) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
write("tab_ablacion.tex", L)
print("tab_ablacion.tex")

# --------------------------------------------------------------------------- E3 (signos)
E = pd.read_csv("results_extra/e3_cohorte.csv")
e3 = E.groupby(["model", "week", "eval"]).auc.mean().unstack()
L = ["\\begin{table}[H]", "\\centering",
     "\\caption{E3. ROC-AUC evaluando solo las matrículas activas (protocolo) o todas las matrículas de 2014J, con las mismas predicciones (media de 10 semillas). $\\Delta$ = todas $-$ activas; un valor negativo indica que incluir a los retirados \\emph{reduce} el AUC.}",
     "\\label{tab:e3}", "\\small", "\\begin{tabular}{@{}l ccc ccc@{}}", "\\toprule",
     " & \\multicolumn{3}{c}{Solo activas} & \\multicolumn{3}{c}{$\\Delta$ al evaluar a todas} \\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", "Modelo & Sem.~4 & Sem.~8 & Sem.~12 & Sem.~4 & Sem.~8 & Sem.~12 \\\\", "\\midrule"]
for k in ["cmh_transformer", "lstm", "gru", "logreg", "hgb"]:
    a = [f"{e3.loc[(k, w), 'activa']:.3f}" for w in W]
    d = [sg(round(e3.loc[(k, w), 'todos'] - e3.loc[(k, w), 'activa'], 3) + 0.0) for w in W]
    L.append(f"{N[k]} & " + " & ".join(a + d) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
write("tab_e3.tex", L)
for w in W:
    for ev in ["activa", "todos"]:
        s = e3.xs(w, level="week")[ev].loc[PRINC].sort_values(ascending=False)
        print(f"E3 s{w} {ev}: " + " > ".join(f"{k}:{v:.3f}" for k, v in s.items()))

# --------------------------------------------------------------------------- orden de los 5 modelos en P-Anual
if "anual_activas" in prot:
    A2 = prot["anual_activas"]
    L = ["\\begin{table}[H]", "\\centering",
         "\\caption{ROC-AUC de los cinco modelos con el protocolo de esta tesis (2014J) y con P-Anual (entrenamiento con 2013, prueba con 2014), ambos sobre la cohorte activa. Media de 10 semillas en el protocolo; en P-Anual, 5 semillas (3 para el CMH).}",
         "\\label{tab:anual}", "\\small", "\\begin{tabular}{@{}l ccc ccc@{}}", "\\toprule",
         " & \\multicolumn{3}{c}{Protocolo (2014J)} & \\multicolumn{3}{c}{P-Anual (2013 $\\to$ 2014)} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", "Modelo & Sem.~4 & Sem.~8 & Sem.~12 & Sem.~4 & Sem.~8 & Sem.~12 \\\\", "\\midrule"]
    for k in PRINC:
        a = [f"{M[(M.model == k) & (M.week == w)].auc.mean():.3f}" for w in W]
        b = [f"{A2[(A2.model == k) & (A2.week == w)].auc.mean():.3f}" for w in W]
        L.append(f"{N[k]} & " + " & ".join(a + b) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tab_anual.tex", L)
    print("tab_anual.tex", A2.groupby("model").seed.nunique().to_dict())
