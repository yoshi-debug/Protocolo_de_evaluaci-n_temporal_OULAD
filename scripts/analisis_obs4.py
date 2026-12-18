"""
analisis_obs4.py — Tablas y figuras de la versión que atiende las 10 observaciones del asesor.
===========================================================================================

    python scripts/analisis_obs4.py tesis/latex

Bloques (cada uno se salta si sus resultados aún no existen):
  1. Experimento factorial de fuga P0–P3 (5 modelos): curvas, diferencias con IC,
     otras métricas, tabla de interacción.
  2. Ablaciones del protocolo: disponibilidad de notas, cohorte evaluada, mezcla de periodos.
  3. Cambios en el orden de los modelos: mapa de posiciones y posiciones conectadas.
  4. Validación cronológica en otros periodos.
  5. Familias de variables para los cinco modelos.
  6. Auditoría.
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cmh.metrics import expected_calibration_error  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "tesis/latex"
TAB, FIG = os.path.join(OUT, "tablas"), os.path.join(OUT, "figuras")
RES = "results_obs4"
for p in (TAB, FIG, RES):
    os.makedirs(p, exist_ok=True)
W = [4, 8, 12]
MOD = ["cmh_transformer", "lstm", "gru", "logreg", "hgb"]
NP = {"cmh_transformer": "CMH-Transformer", "lstm": "LSTM", "gru": "GRU", "logreg": "Regresión logística",
      "hgb": "Gradient boosting"}
NT = {"cmh_transformer": "CMH-Transformer", "lstm": "LSTM", "gru": "GRU", "logreg": "Regresión logística",
      "hgb": "\\textit{Gradient boosting}"}
COL = {"cmh_transformer": "#2A78D6", "lstm": "#1BAF7A", "gru": "#E0A100", "logreg": "#E66BA8", "hgb": "#6A4FD6"}
COND = ["P0", "P1", "P2", "P3"]
CN = {"P0": "P0: protocolo completo", "P1": "P1: fuga de actividad", "P2": "P2: fuga de evaluaciones",
      "P3": "P3: ambas fugas"}
CC = {"P0": "#333333", "P1": "#2A78D6", "P2": "#E0A100", "P3": "#C2185B"}
CM = {"P0": "o", "P1": "s", "P2": "^", "P3": "D"}
CL = {"P0": "-", "P1": "--", "P2": "-.", "P3": ":"}
MET = {"auc": "ROC-AUC", "prauc": "PR-AUC", "brier": "Brier", "ece": "ECE"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
NB = 1000
LOG = {}


def sg(x, d=3):
    if pd.isna(x):
        return "--"
    x = round(float(x), d)
    return f"{0:.{d}f}" if x == 0 else f"{x:+.{d}f}".replace("-", "$-$")


def f3(x, d=3):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


ANCHAS = {"tab_fuga_delta.tex", "tab_fuga_interaccion.tex", "tab_crono.tex",
          "tab_abl_notas.tex", "tab_rangos.tex"}


def write(name, lines):
    if name in ANCHAS:                       # ajusta al ancho del texto
        lines = [("\\resizebox{\\textwidth}{!}{%\n" + l) if l.startswith("\\begin{tabular}") else l for l in lines]
        lines = [(l + "}") if l == "\\end{tabular}" else l for l in lines]
    open(os.path.join(TAB, name), "w").write("\n".join(lines) + "\n")
    print("tabla", name)


def savefig(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close(fig)
    print("figura", name)


def metrics_of(y, p):
    return dict(auc=roc_auc_score(y, p), prauc=average_precision_score(y, p),
                brier=float(np.mean((p - y) ** 2)), ece=expected_calibration_error(y, p))


def avg_preds(pattern):
    """Promedia las probabilidades de test entre semillas. Devuelve prob [N,T], y, alive, idx."""
    fs = sorted(glob.glob(pattern))
    if not fs:
        return None
    zs = [np.load(f) for f in fs]
    idx = zs[0]["test_idx"]
    assert all(np.array_equal(z["test_idx"], idx) for z in zs)
    return dict(prob=np.mean([z["prob"] for z in zs], 0), y=zs[0]["y"], alive=zs[0]["alive"], idx=idx,
                n=len(fs))


def boot_diffs(y, preds, ref, weights, nb=NB, seed=0):
    """
    Bootstrap pareado por matrícula. preds: dict cond -> p. Devuelve para cada contraste
    (lista de (nombre, {cond: peso})) y métrica: estimación, IC 2.5–97.5.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    base = {c: metrics_of(y, p) for c, p in preds.items()}
    est = {k: {m: sum(w * base[c][m] for c, w in ws.items()) for m in MET} for k, ws in weights}
    acc = {k: {m: [] for m in MET} for k, _ in weights}
    for _ in range(nb):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        mm = {c: metrics_of(y[i], p[i]) for c, p in preds.items()}
        for k, ws in weights:
            for m in MET:
                acc[k][m].append(sum(w * mm[c][m] for c, w in ws.items()))
    out = {}
    for k, _ in weights:
        out[k] = {m: (est[k][m], *np.percentile(acc[k][m], [2.5, 97.5])) for m in MET}
    return out


# =========================================================================== 1. FUGA P0–P3
def load_fuga():
    rows = []
    for c in COND:
        for sub in ("cmh", "base"):
            f = f"results_fuga/{c}/{sub}/temporal/metrics.csv"
            if os.path.exists(f):
                d = pd.read_csv(f)
                d["cond"] = c
                rows.append(d)
    return pd.concat(rows) if rows else None


F = load_fuga()
if F is not None and set(F["cond"]) == set(COND):
    S = F.groupby(["model", "cond", "week"])[list(MET)].agg(["mean", "std"])
    nseeds = F.groupby(["model", "cond"]).seed.nunique()
    LOG["fuga_semillas"] = nseeds.to_dict().__repr__()
    S.to_csv(f"{RES}/fuga_resumen.csv")

    # --- Figura: ROC-AUC por semana, un panel por modelo, cuatro curvas ---
    fig, axs = plt.subplots(2, 3, figsize=(10, 6), sharey=True)
    axs = axs.ravel()
    for k, m in enumerate(MOD):
        ax = axs[k]
        for c in COND:
            if (m, c) not in nseeds.index:
                continue
            s = S.loc[(m, c)]["auc"]
            ax.plot(s.index, s["mean"], CL[c], marker=CM[c], ms=3.2, lw=1.6 if c != "P0" else 2.2,
                    color=CC[c], label=CN[c])
            ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"], color=CC[c], alpha=0.12, lw=0)
        ax.set_title(NP[m])
        ax.set_xlabel("Semana de corte")
        if k % 3 == 0:
            ax.set_ylabel("ROC-AUC")
    axs[-1].axis("off")
    h, lab = axs[0].get_legend_handles_labels()
    axs[-1].legend(h, lab, loc="center", frameon=False, title="Condición")
    fig.tight_layout()
    savefig(fig, "fig_fuga_auc.pdf")

    # --- Bootstrap: diferencias e interacción sobre predicciones promediadas ---
    contr = [("P1-P0", {"P1": 1, "P0": -1}), ("P2-P0", {"P2": 1, "P0": -1}), ("P3-P0", {"P3": 1, "P0": -1}),
             ("I", {"P3": 1, "P1": -1, "P2": -1, "P0": 1})]
    cache = f"{RES}/fuga_boot.csv"
    if os.path.exists(cache):
        B = pd.read_csv(cache)
    else:
        rows = []
        for m in MOD:
            sub = "cmh" if m == "cmh_transformer" else "base"
            P = {c: avg_preds(f"results_fuga/{c}/{sub}/temporal/preds/{m}_s*.npz") for c in COND}
            if any(v is None for v in P.values()):
                continue
            for w in W:
                al = P["P0"]["alive"][:, w - 1]
                y = P["P0"]["y"][al]
                res = boot_diffs(y, {c: P[c]["prob"][al, w - 1] for c in COND}, "P0", contr, seed=w)
                for k, dd in res.items():
                    for met, (e, lo, hi) in dd.items():
                        rows.append(dict(model=m, week=w, contraste=k, metric=met, est=e, lo=lo, hi=hi))
                print("boot", m, w)
        B = pd.DataFrame(rows)
        B.to_csv(cache, index=False)

    # Figura: diferencias con IC (ROC-AUC), paneles por semana
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    for j, w in enumerate(W):
        ax = axs[j]
        for i, k in enumerate(["P1-P0", "P2-P0", "P3-P0"]):
            c = k[:2]
            d = B[(B.week == w) & (B.contraste == k) & (B.metric == "auc")].set_index("model").reindex(MOD)
            yy = np.arange(len(MOD)) + (i - 1) * 0.22
            ax.errorbar(d["est"], yy, xerr=[d["est"] - d["lo"], d["hi"] - d["est"]], fmt=CM[c], color=CC[c],
                        ms=4.5, lw=1.2, capsize=2, label=CN[c].replace("P", "P", 1) + " − P0")
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_yticks(range(len(MOD)))
        ax.set_yticklabels([NP[m] for m in MOD])
        ax.invert_yaxis()
        ax.set_title(f"Semana {w}")
        ax.set_xlabel("Δ ROC-AUC frente a P0")
    axs[0].legend(loc="lower center", bbox_to_anchor=(1.7, -0.42), ncol=3, frameon=False)
    fig.tight_layout()
    savefig(fig, "fig_fuga_delta.pdf")

    # Figura: otras métricas (PR-AUC, Brier, ECE) — diferencias con IC
    fig, axs = plt.subplots(3, 3, figsize=(10, 8.2), sharey=True)
    for r, met in enumerate(["prauc", "brier", "ece"]):
        for j, w in enumerate(W):
            ax = axs[r, j]
            for i, k in enumerate(["P1-P0", "P2-P0", "P3-P0"]):
                c = k[:2]
                d = B[(B.week == w) & (B.contraste == k) & (B.metric == met)].set_index("model").reindex(MOD)
                yy = np.arange(len(MOD)) + (i - 1) * 0.22
                ax.errorbar(d["est"], yy, xerr=[d["est"] - d["lo"], d["hi"] - d["est"]], fmt=CM[c], color=CC[c],
                            ms=4, lw=1.1, capsize=2, label=CN[c] + " − P0")
            ax.axvline(0, color="#999999", lw=0.8)
            ax.set_yticks(range(len(MOD)))
            ax.set_yticklabels([NP[m] for m in MOD])
            ax.invert_yaxis()
            if r == 0:
                ax.set_title(f"Semana {w}")
            ax.set_xlabel(f"Δ {MET[met]} frente a P0")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    savefig(fig, "fig_fuga_metricas.pdf")

    # Tabla: medias por condición (ROC-AUC) y número de semillas
    L = ["\\begin{table}[H]", "\\centering",
         "\\caption{ROC-AUC en las cuatro condiciones del experimento de fuga (media $\\pm$ d.e. entre 5 semillas, "
         "prueba = 2014J, cohorte activa). P0 es el protocolo completo; P1--P3 son controles diagnósticos.}",
         "\\label{tab:fuga-auc}", "\\footnotesize", "\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
         "Modelo & Sem. & P0 & P1 (actividad) & P2 (evaluaciones) & P3 (ambas) \\\\", "\\midrule"]
    for m in MOD:
        for w in W:
            cells = []
            for c in COND:
                r_ = S.loc[(m, c, w)]["auc"]
                cells.append(f"{r_['mean']:.3f} $\\pm$ {r_['std']:.3f}")
            L.append(f"{NT[m] if w == 4 else ''} & {w} & " + " & ".join(cells) + " \\\\")
        if m != MOD[-1]:
            L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tab_fuga_auc.tex", L)

    # Tabla: diferencias en las cuatro métricas (estimación [IC])
    def cell(m, w, k, met, d=3):
        r_ = B[(B.model == m) & (B.week == w) & (B.contraste == k) & (B.metric == met)].iloc[0]
        star = "" if (r_.lo <= 0 <= r_.hi) else "$^{*}$"
        return f"{sg(r_.est, d)}{star}"
    L = ["\\begin{table}[H]", "\\centering",
         "\\caption{Cambio respecto del protocolo completo (P$k$ $-$ P0) en cuatro métricas, sobre las predicciones "
         "promediadas entre semillas. $^{*}$: el IC 95\\,\\% del \\textit{bootstrap} pareado por matrícula "
         "(1\\,000 remuestreos) no contiene el 0. En Brier y ECE, un valor negativo indica mejores probabilidades.}",
         "\\label{tab:fuga-delta}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
         "\\begin{tabular}{@{}llrrrrrrrrrrrr@{}}", "\\toprule",
         " & & \\multicolumn{3}{c}{ROC-AUC} & \\multicolumn{3}{c}{PR-AUC} & \\multicolumn{3}{c}{Brier} & "
         "\\multicolumn{3}{c}{ECE} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}\\cmidrule(lr){12-14}",
         "Modelo & Sem. & P1 & P2 & P3 & P1 & P2 & P3 & P1 & P2 & P3 & P1 & P2 & P3 \\\\", "\\midrule"]
    for m in MOD:
        for w in W:
            cs = [cell(m, w, k, met) for met in MET for k in ("P1-P0", "P2-P0", "P3-P0")]
            L.append(f"{NT[m] if w == 4 else ''} & {w} & " + " & ".join(cs) + " \\\\")
        if m != MOD[-1]:
            L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tab_fuga_delta.tex", L)

    # Tabla de interacción
    L = ["\\begin{table}[H]", "\\centering",
         "\\caption{Interacción entre las dos fuentes de fuga, $I = M(\\mathrm{P3}) - M(\\mathrm{P1}) - M(\\mathrm{P2}) + "
         "M(\\mathrm{P0})$, con IC 95\\,\\% por \\textit{bootstrap} pareado. $I \\approx 0$ indica que el efecto de "
         "combinar ambas fugas es aproximadamente la suma de sus efectos por separado; $I<0$ en ROC-AUC indica que "
         "combinarlas aporta menos que la suma (efectos redundantes).}",
         "\\label{tab:fuga-interaccion}", "\\scriptsize", "\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
         "Modelo & Sem. & ROC-AUC & PR-AUC & Brier & ECE \\\\", "\\midrule"]
    for m in MOD:
        for w in W:
            cs = []
            for met in MET:
                r_ = B[(B.model == m) & (B.week == w) & (B.contraste == "I") & (B.metric == met)].iloc[0]
                cs.append(f"{sg(r_.est)} [{sg(r_.lo)}, {sg(r_.hi)}]")
            L.append(f"{NT[m] if w == 4 else ''} & {w} & " + " & ".join(cs) + " \\\\")
        if m != MOD[-1]:
            L.append("\\addlinespace")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("tab_fuga_interaccion.tex", L)
    LOG["fuga"] = "ok"



# =========================================================================== 2. ABLACIONES DEL PROTOCOLO
def read_many(paths):
    ds = [pd.read_csv(p) for p in paths if os.path.exists(p)]
    return pd.concat(ds) if ds else pd.DataFrame()


def strip(m):
    m = m.replace("_sin_notas", "")
    return "cmh_transformer" if m == "cmh" else m


def dodge_plot(ax, D, cats, met, w, catlab):
    """Puntos (media) y barras (±1 d.e.) por condición y modelo."""
    for j, m in enumerate(MOD):
        xs, mu, sd = [], [], []
        for i, c in enumerate(cats):
            v = D[(D.cond == c) & (D.model == m) & (D.week == w)][met]
            if len(v):
                xs.append(i + (j - 2) * 0.12); mu.append(v.mean()); sd.append(v.std(ddof=1) if len(v) > 1 else 0)
        ax.errorbar(xs, mu, yerr=sd, fmt="o", ms=3.5, lw=1, capsize=1.5, color=COL[m], label=NP[m])
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([catlab[c] for c in cats], rotation=0, fontsize=7.5)


# (a) Disponibilidad de notas — semillas 0, 1 y 2 en todas las condiciones
NOTAS = ["0d", "7d", "14d", "21d", "lim", "sin"]
NL = {"0d": "0 d", "7d": "7 d", "14d": "14 d\n(protocolo)", "21d": "21 d", "lim": "límite\n+14 d", "sin": "sin\nnotas"}
src = {"0d": ["results_retraso/lag0_entrega", "results_retraso/lag0_entrega_b", "results_retraso2/lag0_entrega",
              "results_retraso2/lag0_entrega_gru"],
       "7d": ["results_retraso/lag7_entrega", "results_retraso2/lag7_entrega", "results_retraso2/lag7_entrega_gru"],
       "21d": ["results_retraso/lag21_entrega", "results_retraso2/lag21_entrega", "results_retraso2/lag21_entrega_gru"],
       "lim": ["results_retraso/lag14_limite", "results_retraso2/lag14_limite", "results_retraso2/lag14_limite_gru"],
       "14d": ["results_fuga/P0/cmh", "results_fuga/P0/base"],
       "sin": ["results_extra/e1_base", "results_extra/e1_cmh", "results_extra/e1_cmh_s2", "results_extra/e1_cmh_s3",
               "results_retraso2/sin_notas_gru"]}
R = []
for c, ps in src.items():
    d = read_many([p + "/temporal/metrics.csv" for p in ps])
    if len(d):
        d["model"] = d["model"].map(strip)
        d["cond"] = c
        R.append(d)
R = pd.concat(R)
R = R[R.seed.isin([0, 1, 2]) & R.model.isin(MOD)].drop_duplicates(["cond", "model", "seed", "week"], keep="last")
R.to_csv(f"{RES}/notas.csv", index=False)
cnt = R.groupby(["cond", "model"]).seed.nunique().unstack()
print(cnt)
LOG["notas_semillas"] = cnt.to_dict()
fig, axs = plt.subplots(2, 3, figsize=(11, 5.6), sharey="row")
for r, met in enumerate(["auc", "ece"]):
    for j, w in enumerate(W):
        ax = axs[r, j]
        dodge_plot(ax, R, NOTAS, met, w, NL)
        if r == 0:
            ax.set_title(f"Semana {w}")
        if j == 0:
            ax.set_ylabel(MET[met])
h, lab = axs[0, 0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.04, 1, 1))
savefig(fig, "fig_abl_notas.pdf")
L = ["\\begin{table}[H]", "\\centering",
     "\\caption{Disponibilidad de las notas: ROC-AUC y ECE según el momento en que se considera visible una nota "
     "(media de las semillas 0, 1 y 2; prueba = 2014J, cohorte activa). \\textit{Límite + 14 d}: 14 días desde la fecha "
     "límite o desde la entrega, la que sea posterior.}", "\\label{tab:abl-notas}", "\\scriptsize",
     "\\setlength{\\tabcolsep}{3.5pt}",
     "\\begin{tabular}{@{}ll" + "c" * len(NOTAS) + "c" * len(NOTAS) + "@{}}", "\\toprule",
     " & & \\multicolumn{6}{c}{ROC-AUC} & \\multicolumn{6}{c}{ECE} \\\\",
     "\\cmidrule(lr){3-8}\\cmidrule(lr){9-14}",
     "Modelo & Sem. & " + " & ".join(["0 d", "7 d", "14 d", "21 d", "Lím.", "Sin"] * 2) + " \\\\", "\\midrule"]
for m in MOD:
    for w in W:
        cs = []
        for met in ("auc", "ece"):
            for c in NOTAS:
                v = R[(R.cond == c) & (R.model == m) & (R.week == w)][met]
                cs.append(f3(v.mean()) if len(v) else "--")
        L.append(f"{NT[m] if w == 4 else ''} & {w} & " + " & ".join(cs) + " \\\\")
    if m != MOD[-1]:
        L.append("\\addlinespace")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
write("tab_abl_notas.tex", L)
# rango de AUC entre retrasos 0–21 d (sin 'sin notas') para el texto
rg = R[R.cond != "sin"].groupby(["model", "week", "cond"]).auc.mean().groupby(["model", "week"]).agg(lambda x: x.max() - x.min())
LOG["notas_rango_auc"] = rg.unstack().round(4).to_dict()
# orden de modelos por condición
ordn = {}
for w in W:
    for c in NOTAS:
        mu = R[(R.cond == c) & (R.week == w)].groupby("model").auc.mean()
        ordn[f"{w}-{c}"] = list(mu.sort_values(ascending=False).index)
LOG["notas_orden"] = ordn

# (b) Cohorte evaluada — mismas predicciones de P0 (5 semillas), activas frente a todas
rows = []
for m in MOD:
    sub = "cmh" if m == "cmh_transformer" else "base"
    for f in sorted(glob.glob(f"results_fuga/P0/{sub}/temporal/preds/{m}_s*.npz")):
        z = np.load(f)
        seed = int(f.split("_s")[-1].split(".")[0])
        for w in W:
            for ev, msk in (("activa", z["alive"][:, w - 1]), ("todas", np.ones(len(z["y"]), bool))):
                y, p = z["y"][msk], z["prob"][msk, w - 1]
                rows.append(dict(model=m, seed=seed, week=w, eval=ev, n=int(msk.sum()), prev=float(y.mean()),
                                 **metrics_of(y, p)))
C = pd.DataFrame(rows)
C.to_csv(f"{RES}/cohorte.csv", index=False)
Cp = C.pivot_table(index=["model", "seed", "week"], columns="eval", values=list(MET))
Dc = pd.DataFrame({met: Cp[(met, "todas")] - Cp[(met, "activa")] for met in MET}).reset_index()
fig, axs = plt.subplots(1, 4, figsize=(11, 3.4))
for k, met in enumerate(MET):
    ax = axs[k]
    for j, m in enumerate(MOD):
        d = Dc[Dc.model == m].groupby("week")[met].agg(["mean", "std"])
        ax.errorbar(np.arange(3) + (j - 2) * 0.13, d["mean"], yerr=d["std"], fmt="o", ms=3.5, lw=1, capsize=1.5,
                    color=COL[m], label=NP[m])
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"Sem. {w}" for w in W])
    ax.set_title(f"Δ {MET[met]} (todas − activas)", fontsize=8.5)
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.06, 1, 1))
savefig(fig, "fig_abl_cohorte.pdf")
pv = C.groupby(["eval", "week"])[["n", "prev"]].mean().unstack(0)
LOG["cohorte_n_prev"] = pv.round(3).to_dict()
L = ["\\begin{table}[H]", "\\centering",
     "\\caption{Cohorte evaluada: diferencia (todas las matrículas $-$ solo activas) calculada con las MISMAS "
     "predicciones de P0 (media $\\pm$ d.e. entre 5 semillas). Como cambia la población evaluada, la diferencia "
     "incluye un cambio de composición y de prevalencia (última fila), no solo de capacidad del modelo; en particular, "
     "la PR-AUC depende directamente de la prevalencia.}", "\\label{tab:abl-cohorte}", "\\scriptsize",
     "\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
     "Modelo & Sem. & $\\Delta$ ROC-AUC & $\\Delta$ PR-AUC & $\\Delta$ Brier & $\\Delta$ ECE \\\\", "\\midrule"]
for m in MOD:
    for w in W:
        d = Dc[(Dc.model == m) & (Dc.week == w)]
        cs = [f"{sg(d[met].mean())} $\\pm$ {d[met].std(ddof=1):.3f}" for met in MET]
        L.append(f"{NT[m] if w == 4 else ''} & {w} & " + " & ".join(cs) + " \\\\")
    L.append("\\addlinespace")
for w in W:
    a = C[(C.week == w) & (C["eval"] == "activa")].iloc[0]
    t = C[(C.week == w) & (C["eval"] == "todas")].iloc[0]
    na, nt = f"{int(a.n):,}".replace(",", "\\,"), f"{int(t.n):,}".replace(",", "\\,")
    L.append(f"\\multicolumn{{6}}{{@{{}}l}}{{Semana {w}: activas $n$ = {na} (riesgo {100*a.prev:.1f}\\,\\%); "
             f"todas $n$ = {nt} (riesgo {100*t.prev:.1f}\\,\\%)}} \\\\")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
write("tab_abl_cohorte.tex", L)

# (c) Mezcla de periodos (E2) — semillas 0–3, cinco modelos
E = read_many(["results_extra/controles/controles.csv", "results_extra/controles_b/controles.csv",
               "results_extra/controles_c/controles.csv", "results_extra/controles_cmh/controles.csv",
               "results_extra/controles_cmh_s3/controles.csv", "results_extra/controles_gru/controles.csv"])
E = E[(E.exp == "E2") & E.seed.isin([0, 1, 2, 3])].drop_duplicates(["arm", "model", "seed", "week"], keep="last")
E.to_csv(f"{RES}/mezcla.csv", index=False)
LOG["mezcla_semillas"] = E.groupby(["model", "arm"]).seed.nunique().unstack().to_dict()
Ep = E.pivot_table(index=["model", "seed", "week"], columns="arm", values=list(MET))
De = pd.DataFrame({met: Ep[(met, "mezclado")] - Ep[(met, "temporal")] for met in MET}).reset_index().dropna()
fig, axs = plt.subplots(1, 4, figsize=(11, 3.4))
for k, met in enumerate(MET):
    ax = axs[k]
    for j, m in enumerate(MOD):
        d = De[De.model == m].groupby("week")[met].agg(["mean", "std"]).reindex(W)
        ax.errorbar(np.arange(3) + (j - 2) * 0.13, d["mean"], yerr=d["std"], fmt="o", ms=3.5, lw=1, capsize=1.5,
                    color=COL[m], label=NP[m])
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"Sem. {w}" for w in W])
    ax.set_title(f"Δ {MET[met]} (mezclado − temporal)", fontsize=8.5)
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.06, 1, 1))
savefig(fig, "fig_abl_mezcla.pdf")
L = ["\\begin{table}[H]", "\\centering",
     "\\caption{Mezcla de periodos (E2): diferencia (entrenamiento mezclado $-$ temporal) con la misma mitad de 2014J "
     "como prueba y el mismo tamaño de entrenamiento (media $\\pm$ d.e. entre las semillas 0 a 3).}",
     "\\label{tab:abl-mezcla}", "\\scriptsize", "\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
     "Modelo & Sem. & $\\Delta$ ROC-AUC & $\\Delta$ PR-AUC & $\\Delta$ Brier & $\\Delta$ ECE \\\\", "\\midrule"]
for m in MOD:
    for w in W:
        d = De[(De.model == m) & (De.week == w)]
        cs = [f"{sg(d[met].mean())} $\\pm$ {d[met].std(ddof=1):.3f}" if len(d) else "--" for met in MET]
        L.append(f"{NT[m] if w == 4 else ''} & {w} & " + " & ".join(cs) + " \\\\")
    if m != MOD[-1]:
        L.append("\\addlinespace")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
write("tab_abl_mezcla.tex", L)
LOG["mezcla_delta"] = De.groupby(["model", "week"])[list(MET)].mean().round(4).to_dict()
LOG["cohorte_delta"] = Dc.groupby(["model", "week"])[list(MET)].mean().round(4).to_dict()

# =========================================================================== 3. ORDEN DE LOS MODELOS
def ranks_of(mu):
    """mu: Serie modelo -> AUC media. Posición 1 = mayor AUC."""
    return mu.rank(ascending=False, method="min").astype(int)


GR = []   # filas: grupo, cond, week, model, auc
if F is not None:
    for c in COND:
        mu = F[F.cond == c].groupby(["model", "week"]).auc.mean()
        for (m, w), v in mu.items():
            if w in W:
                GR.append(dict(grupo="fuga", cond=c, week=w, model=m, auc=v))
for ev in ("activa", "todas"):
    mu = C[C["eval"] == ev].groupby(["model", "week"]).auc.mean()
    for (m, w), v in mu.items():
        GR.append(dict(grupo="cohorte", cond="P0 (activas)" if ev == "activa" else "Todas las matrículas",
                       week=w, model=m, auc=v))
for arm in ("temporal", "mezclado"):
    mu = E[E.arm == arm].groupby(["model", "week"]).auc.mean()
    for (m, w), v in mu.items():
        GR.append(dict(grupo="mezcla", cond="E2 temporal" if arm == "temporal" else "E2 mezclado", week=w, model=m,
                       auc=v))
GR = pd.DataFrame(GR)
GR["rank"] = GR.groupby(["grupo", "cond", "week"]).auc.rank(ascending=False, method="min").astype(int)
GR.to_csv(f"{RES}/rangos.csv", index=False)
COLS = [("fuga", "P0"), ("fuga", "P1"), ("fuga", "P2"), ("fuga", "P3"), ("cohorte", "P0 (activas)"),
        ("cohorte", "Todas las matrículas"), ("mezcla", "E2 temporal"), ("mezcla", "E2 mezclado")]
CLAB = ["P0", "P1\nactividad", "P2\nevaluac.", "P3\nambas", "P0\nactivas", "Todas", "E2\ntemporal", "E2\nmezclado"]
import matplotlib.colors as mcolors  # noqa: E402
cmap = mcolors.ListedColormap(["#08306B", "#2171B5", "#6BAED6", "#C6DBEF", "#F7FBFF"])
fig, axs = plt.subplots(3, 1, figsize=(9, 9.6))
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
                ax.text(k, i, f"{int(M_[i, k])}.º · {A_[i, k]:.3f}", ha="center", va="center", fontsize=7.5,
                        color="white" if M_[i, k] <= 2 else "#1a1a1a")
    for x in (3.5, 5.5):
        ax.axvline(x, color="white", lw=3)
    ax.set_xticks(range(len(COLS))); ax.set_xticklabels(CLAB, fontsize=7.5)
    ax.set_yticks(range(len(MOD))); ax.set_yticklabels([NP[m] for m in MOD])
    ax.set_title(f"Semana {w}   (posición según ROC-AUC · ROC-AUC medio)", fontsize=9)
    ax.grid(False)
fig.tight_layout()
savefig(fig, "fig_rangos_mapa.pdf")

# Posiciones conectadas: P0 -> cada condición modificada
PAIRS = [(("fuga", "P0"), ("fuga", "P1"), "P0 → P1"), (("fuga", "P0"), ("fuga", "P2"), "P0 → P2"),
         (("fuga", "P0"), ("fuga", "P3"), "P0 → P3"),
         (("cohorte", "P0 (activas)"), ("cohorte", "Todas las matrículas"), "Activas → todas"),
         (("mezcla", "E2 temporal"), ("mezcla", "E2 mezclado"), "Temporal → mezclado")]
fig, axs = plt.subplots(3, len(PAIRS), figsize=(12, 7.5), sharey=True)
for r, w in enumerate(W):
    for k, (a, b, t) in enumerate(PAIRS):
        ax = axs[r, k]
        for m in MOD:
            ra = GR[(GR.grupo == a[0]) & (GR.cond == a[1]) & (GR.week == w) & (GR.model == m)]["rank"]
            rb = GR[(GR.grupo == b[0]) & (GR.cond == b[1]) & (GR.week == w) & (GR.model == m)]["rank"]
            if len(ra) and len(rb):
                ax.plot([0, 1], [ra.iloc[0], rb.iloc[0]], "-o", color=COL[m], lw=1.8, ms=4, label=NP[m])
        ax.set_xlim(-0.25, 1.25); ax.set_ylim(5.5, 0.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["antes", "después"], fontsize=7.5)
        ax.set_yticks(range(1, 6))
        if r == 0:
            ax.set_title(t, fontsize=8.5)
        if k == 0:
            ax.set_ylabel(f"Semana {w}\nposición (1 = mejor)")
h, lab = axs[0, 0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.035, 1, 1))
savefig(fig, "fig_rangos_conectados.pdf")

# Tabla: AUC, diferencia entre 1.º y 2.º y rango por condición
L = ["\\begin{table}[H]", "\\centering",
     "\\caption{Orden de los modelos por condición: modelo en primer lugar, diferencia de ROC-AUC entre el primero y el "
     "segundo, y rango entre el mejor y el peor de los cinco (medias entre semillas). Las condiciones de cada bloque "
     "comparten modelos, semillas y conjunto de prueba.}", "\\label{tab:rangos}", "\\scriptsize",
     "\\begin{tabular}{@{}llccccccccc@{}}", "\\toprule",
     " & & \\multicolumn{3}{c}{Semana 4} & \\multicolumn{3}{c}{Semana 8} & \\multicolumn{3}{c}{Semana 12} \\\\",
     "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}",
     "Bloque & Condición & 1.º & 1.º$-$2.º & Rango & 1.º & 1.º$-$2.º & Rango & 1.º & 1.º$-$2.º & Rango \\\\",
     "\\midrule"]
AB = {"cmh_transformer": "CMH", "lstm": "LSTM", "gru": "GRU", "logreg": "RL", "hgb": "GB"}
BL = {"fuga": "Fuga", "cohorte": "Cohorte", "mezcla": "Mezcla"}
from cmh.stats import paired_bootstrap_auc  # noqa: E402
GAPS = {}


def gap_ci(g, c, w, m1, m2):
    """IC 95 % (bootstrap pareado por matrícula) de AUC(m1) - AUC(m2) con predicciones promediadas."""
    key = (g, c, w, m1, m2)
    if key in GAPS:
        return GAPS[key]
    cond = c if g == "fuga" else "P0"
    P = {}
    for m in (m1, m2):
        sub = "cmh" if m == "cmh_transformer" else "base"
        P[m] = avg_preds(f"results_fuga/{cond}/{sub}/temporal/preds/{m}_s*.npz")
    msk = P[m1]["alive"][:, w - 1] if not (g == "cohorte" and c.startswith("Todas")) else np.ones(len(P[m1]["y"]), bool)
    est, lo, hi, _ = paired_bootstrap_auc(P[m1]["y"][msk], P[m1]["prob"][msk, w - 1], P[m2]["prob"][msk, w - 1], n_boot=1000)
    GAPS[key] = (lo, hi)
    return GAPS[key]


prev = None
for g, c in COLS:
    cs = []
    for w in W:
        d = GR[(GR.grupo == g) & (GR.cond == c) & (GR.week == w)].sort_values("auc", ascending=False)
        if len(d) < 2:
            cs += ["--"] * 3
            continue
        gap = f"{d.auc.iloc[0] - d.auc.iloc[1]:.3f}"
        if g in ("fuga", "cohorte"):
            ci = gap_ci(g, c, w, d.model.iloc[0], d.model.iloc[1])
            if ci is not None and ci[0] <= 0 <= ci[1]:
                gap += "$^{\\dagger}$"
        cs += [AB[d.model.iloc[0]], gap, f"{d.auc.iloc[0] - d.auc.iloc[-1]:.3f}"]
    if prev is not None and prev != g:
        L.append("\\addlinespace")
    L.append(f"{BL[g] if prev != g else ''} & {c} & " + " & ".join(cs) + " \\\\")
    prev = g
L += ["\\bottomrule", "\\end{tabular}",
      "\\par\\smallskip{\\footnotesize RL: regresión logística; GB: \\textit{gradient boosting}. $^{\\dagger}$: el IC 95\\,\\% "
      "del \\textit{bootstrap} pareado de la diferencia entre el primero y el segundo contiene el 0, es decir, el primer lugar no "
      "se distingue del segundo. En el bloque de mezcla no se guardaron predicciones y la diferencia se interpreta con la "
      "variabilidad entre semillas.\\par}", "\\end{table}"]
write("tab_rangos.tex", L)
LOG["gaps_ci"] = {str(k): v for k, v in GAPS.items()}
# Cambios de posición respecto de la referencia de cada bloque
chg = []
for a, b, t in PAIRS:
    for w in W:
        ra = GR[(GR.grupo == a[0]) & (GR.cond == a[1]) & (GR.week == w)].set_index("model")["rank"]
        rb = GR[(GR.grupo == b[0]) & (GR.cond == b[1]) & (GR.week == w)].set_index("model")["rank"]
        com = ra.index.intersection(rb.index)
        chg.append(dict(contraste=t, week=w, modelos_que_cambian=int((ra[com] != rb[com]).sum()),
                        primero_antes=ra[com].idxmin(), primero_despues=rb[com].idxmin()))
LOG["rangos_cambios"] = pd.DataFrame(chg).to_dict("records")

# =========================================================================== 4. VALIDACIÓN CRONOLÓGICA
from cmh.dataset import load_processed, make_split  # noqa: E402
# Los experimentos de esta sección (crono, fuga) se ejecutaron con el preprocesamiento v4
# (29 196 matrículas). meta_v4.npz guarda sus metadatos para alinear los índices de prueba.
DD = dict(np.load("data/processed/meta_v4.npz", allow_pickle=True))
pres, mods, sid, yy = DD["meta_code_presentation"], DD["meta_code_module"], DD["meta_id_student"], DD["y"]
ESQ = [("crono:2014B:2013B", "2014B", "2013B", "results_crono/crono_2014B_2013B"),
       ("crono:2014J:2013B+2013J", "2014J*", "2013B, 2013J", "results_crono/crono_2014J_2013B-2013J"),
       ("temporal", "2014J", "2013B, 2013J, 2014B", None)]
cal = pd.read_csv("results_auditoria/calendario.csv") if os.path.exists("results_auditoria/calendario.csv") else None
L = ["\\begin{table}[H]", "\\centering",
     "\\caption{Particiones de la validación cronológica (semilla 0). Entrenamiento incluye validación. "
     "2014J$^{*}$: 2014J sin el módulo CCC, que no tiene presentaciones anteriores a 2014. Las fechas son aproximadas: "
     "OULAD solo indica que las presentaciones B empiezan en febrero y las J en octubre \\parencite{Kuzilek2017}; el "
     "fin se calcula con la duración más larga de cada presentación. Margen: días entre el fin de la última "
     "presentación de entrenamiento y el inicio de la prueba. Módulos de prueba: 2014B, BBB, DDD y FFF; 2014J$^{*}$, "
     "AAA, BBB, DDD, EEE, FFF y GGG; 2014J, los siete.}",
     "\\label{tab:crono-particiones}", "\\scriptsize", "\\setlength{\\tabcolsep}{2pt}",
     "\\begin{tabular}{@{}llcrrrrlll@{}}", "\\toprule",
     "Prueba & Entrenamiento & Mód. & Matr. ent. & Matr. prueba & Est. prueba & Riesgo & Fin ent. & Inicio prueba & "
     "Margen \\\\", "\\midrule"]
# La fila "temporal" describe la comparación principal, que usa el preprocesamiento actual (29 195
# matrículas, máscara corregida); las filas crono, el de la v4 con que se ejecutaron.
DD5 = load_processed("data/processed/oulad_weekly.npz")
for modo, te, tr, _ in ESQ:
    D_ = DD5 if modo == "temporal" else DD
    pres, mods, sid, yy = D_["meta_code_presentation"], D_["meta_code_module"], D_["meta_id_student"], D_["y"]
    sp = make_split(D_, modo, 0)
    trv = np.concatenate([sp.train, sp.val])
    fin = inicio = marg = "--"
    if cal is not None:
        c_ = cal.set_index("presentacion")
        tr_p = sorted(set(pres[trv]))
        fin_d = max(pd.Timestamp(c_.loc[p, "fin"]) for p in tr_p)
        ini_d = pd.Timestamp(c_.loc[te.replace("*", ""), "inicio"])
        fin, inicio, marg = fin_d.strftime("%d/%m/%Y"), ini_d.strftime("%d/%m/%Y"), (ini_d - fin_d).days
    th = lambda n: f"{n:,}".replace(",", "\\,")  # noqa: E731
    L.append(f"{te.replace('*', '$^{*}$')} & {tr} & {len(set(mods[sp.test]))} & {th(len(trv))} & {th(len(sp.test))} & "
             f"{th(len(set(sid[sp.test])))} & {100*yy[sp.test].mean():.1f}\\,\\% & {fin} & {inicio} & {marg} d \\\\")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
write("tab_crono_particiones.tex", L)
pres, mods, sid, yy = DD["meta_code_presentation"], DD["meta_code_module"], DD["meta_id_student"], DD["y"]

CR = []
for modo, te, tr, path in ESQ[:2]:
    f = f"{path}/metrics.csv"
    if os.path.exists(f):
        d = pd.read_csv(f)
        d["esq"] = f"{te} (ent. {tr})"
        CR.append(d)
# principal evaluado en la prueba completa y en 2014J sin CCC (mismas predicciones de P0)
rows = []
for m in MOD:
    sub = "cmh" if m == "cmh_transformer" else "base"
    for f in sorted(glob.glob(f"results_fuga/P0/{sub}/temporal/preds/{m}_s*.npz")):
        z = np.load(f)
        seed = int(f.split("_s")[-1].split(".")[0])
        noccc = mods[z["test_idx"]] != "CCC"
        for w in W:
            for esq, msk in (("2014J (ent. 2013B, 2013J, 2014B)", np.ones_like(noccc)),
                             ("2014J* (ent. 2013B, 2013J, 2014B)", noccc)):
                mm = msk & z["alive"][:, w - 1]
                rows.append(dict(model=m, seed=seed, week=w, esq=esq, n=int(mm.sum()), prev=z["y"][mm].mean(),
                                 **metrics_of(z["y"][mm], z["prob"][mm, w - 1])))
CR.append(pd.DataFrame(rows))
CR = pd.concat(CR)
CR = CR[CR.week.isin(W) & CR.model.isin(MOD)]
CR.to_csv(f"{RES}/crono.csv", index=False)
ESQS = ["2014B (ent. 2013B)", "2014J* (ent. 2013B, 2013J)", "2014J* (ent. 2013B, 2013J, 2014B)",
        "2014J (ent. 2013B, 2013J, 2014B)"]
ESQL = ["2014B\nent. 2013B", "2014J*\nent. 2013B+J", "2014J*\nent. +2014B", "2014J\nprincipal"]
ESQS = [e for e in ESQS if e in set(CR.esq)]
LOG["crono_semillas"] = CR.groupby(["esq", "model"]).seed.nunique().unstack().to_dict()
fig, axs = plt.subplots(2, 3, figsize=(11, 5.8), sharey="row")
for r, met in enumerate(["auc", "brier"]):
    for j, w in enumerate(W):
        ax = axs[r, j]
        for k, m in enumerate(MOD):
            xs, mu, sd = [], [], []
            for i, e in enumerate(ESQS):
                v = CR[(CR.esq == e) & (CR.model == m) & (CR.week == w)][met]
                if len(v):
                    xs.append(i + (k - 2) * 0.12); mu.append(v.mean()); sd.append(v.std(ddof=1) if len(v) > 1 else 0)
            ax.errorbar(xs, mu, yerr=sd, fmt="o", ms=3.5, lw=1, capsize=1.5, color=COL[m], label=NP[m])
        ax.set_xticks(range(len(ESQS))); ax.set_xticklabels([ESQL[["2014B (ent. 2013B)", "2014J* (ent. 2013B, 2013J)",
                                                            "2014J* (ent. 2013B, 2013J, 2014B)", "2014J (ent. 2013B, 2013J, 2014B)"].index(e)] for e in ESQS], fontsize=7)
        if r == 0:
            ax.set_title(f"Semana {w}")
        if j == 0:
            ax.set_ylabel(MET[met])
h, lab = axs[0, 0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.04, 1, 1))
savefig(fig, "fig_crono.pdf")
L = ["\\begin{table}[H]", "\\centering",
     "\\caption{Validación cronológica: ROC-AUC y Brier por periodo de prueba (media $\\pm$ d.e. entre 5 semillas). "
     "Columnas: prueba / entrenamiento. Las dos últimas usan las mismas predicciones del protocolo principal "
     "(entrenamiento con 2013B, 2013J y 2014B); 2014J$^{*}$ excluye el módulo CCC.}",
     "\\label{tab:crono}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
     "\\begin{tabular}{@{}ll" + "c" * len(ESQS) + "@{}}", "\\toprule",
     "Modelo & Sem. & " + " & ".join({"2014B (ent. 2013B)": "2014B / 2013B", "2014J* (ent. 2013B, 2013J)": "2014J$^{*}$ / 2013B+J",
                                     "2014J* (ent. 2013B, 2013J, 2014B)": "2014J$^{*}$ / +2014B",
                                     "2014J (ent. 2013B, 2013J, 2014B)": "2014J / principal"}[e] for e in ESQS) + " \\\\",
     "\\midrule"]
for met in ("auc", "brier"):
    L.append(f"\\multicolumn{{{2+len(ESQS)}}}{{@{{}}l}}{{\\textbf{{{MET[met]}}}}} \\\\")
    for m in MOD:
        for w in W:
            cs = []
            for e in ESQS:
                v = CR[(CR.esq == e) & (CR.model == m) & (CR.week == w)][met]
                cs.append(f"{v.mean():.3f} $\\pm$ {v.std(ddof=1):.3f}" if len(v) > 1 else "--")
            L.append(f"{NT[m] if w == 4 else ''} & {w} & " + " & ".join(cs) + " \\\\")
    if met == "auc":
        L.append("\\addlinespace")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
write("tab_crono.tex", L)
mu = CR.groupby(["esq", "week", "model"]).auc.mean()
LOG["crono_auc"] = mu.round(4).to_dict()
LOG["crono_rango"] = mu.groupby(["esq", "week"]).agg(lambda x: x.max() - x.min()).round(4).to_dict()
LOG["crono_primero"] = mu.groupby(["esq", "week"]).idxmax().to_dict()
LOG["crono_brier"] = CR.groupby(["esq", "week", "model"]).brier.mean().round(4).to_dict()

# =========================================================================== 5. FAMILIAS DE VARIABLES
FAM = ["act__noest", "act__est", "act_ent__noest", "act_ent__est", "all__noest", "all__est"]
FL = {"act__noest": "Act.", "act__est": "Act.\n+Est.", "act_ent__noest": "Act.\n+Ent.",
      "act_ent__est": "Act.+Ent.\n+Est.", "all__noest": "Act.+Ent.\n+Notas", "all__est": "Completo\n(P0)"}
FR = []
nf = read_many(["results_familias/base/temporal/metrics.csv", "results_familias/cmh/temporal/metrics.csv"])
if len(nf):
    nf["fam"] = nf.model.str.split("__").str[1] + "__" + nf.model.str.split("__").str[2]
    nf["model"] = nf.model.str.split("__").str[0]
    FR.append(nf)
pc = pd.read_csv("results/temporal/metrics.csv")
for old, fam in (("cmh_clicks_only", "act__noest"), ("cmh_no_static", "all__noest")):
    d = pc[pc.model == old].copy(); d["model"] = "cmh_transformer"; d["fam"] = fam; FR.append(d)
sn = read_many(["results_extra/e1_base/temporal/metrics.csv", "results_extra/e1_s3a9/temporal/metrics.csv",
                "results_extra/e1_cmh/temporal/metrics.csv", "results_extra/e1_cmh_s2/temporal/metrics.csv",
                "results_extra/e1_cmh_s3/temporal/metrics.csv", "results_retraso2/sin_notas_gru/temporal/metrics.csv"])
if len(sn):
    sn["model"] = sn.model.map(strip); sn["fam"] = "act_ent__est"; FR.append(sn)
if F is not None:
    d = F[F.cond == "P0"].copy(); d["fam"] = "all__est"; FR.append(d)
FR = pd.concat(FR)
FR = FR[FR.model.isin(MOD) & FR.week.isin(W)]
FR.to_csv(f"{RES}/familias.csv", index=False)
LOG["familias_semillas"] = FR.groupby(["fam", "model"]).seed.nunique().unstack().to_dict()
FAMS = [f for f in FAM if f in set(FR.fam)]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for j, w in enumerate(W):
    ax = axs[j]
    for k, m in enumerate(MOD):
        xs, mu, sd = [], [], []
        for i, f_ in enumerate(FAMS):
            v = FR[(FR.fam == f_) & (FR.model == m) & (FR.week == w)].auc
            if len(v):
                xs.append(i + (k - 2) * 0.12); mu.append(v.mean()); sd.append(v.std(ddof=1) if len(v) > 1 else 0)
        ax.errorbar(xs, mu, yerr=sd, fmt="o", ms=3.5, lw=1, capsize=1.5, color=COL[m], label=NP[m])
    ax.set_xticks(range(len(FAMS))); ax.set_xticklabels([FL[f_] for f_ in FAMS], fontsize=6.8)
    ax.set_title(f"Semana {w}")
    if j == 0:
        ax.set_ylabel("ROC-AUC")
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.05, 1, 1))
savefig(fig, "fig_familias.pdf")
L = ["\\begin{table}[H]", "\\centering",
     "\\caption{Familias de variables en los cinco modelos: ROC-AUC medio según las familias incluidas "
     "(prueba = 2014J). Act.: actividad (clics); Ent.: entregas; Est.: variables estáticas. El número de semillas "
     "varía entre 3 y 10 según la configuración; se interpretan el tamaño y la dirección de las diferencias, no su "
     "significancia.}", "\\label{tab:familias}", "\\scriptsize", "\\setlength{\\tabcolsep}{4pt}",
     "\\begin{tabular}{@{}ll" + "c" * len(FAMS) + "@{}}", "\\toprule",
     "Modelo & Sem. & " + " & ".join(["Act.", "Act.+Est.", "Act.+Ent.", "Act.+Ent.+Est.", "Act.+Ent.+Notas",
                                     "Completo"][FAM.index(f_)] for f_ in FAMS) + " \\\\", "\\midrule"]
for m in MOD:
    for w in W:
        cs = []
        for f_ in FAMS:
            v = FR[(FR.fam == f_) & (FR.model == m) & (FR.week == w)].auc
            cs.append(f3(v.mean()) if len(v) else "--")
        L.append(f"{NT[m] if w == 4 else ''} & {w} & " + " & ".join(cs) + " \\\\")
    if m != MOD[-1]:
        L.append("\\addlinespace")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
write("tab_familias.tex", L)
LOG["familias_auc"] = FR.groupby(["fam", "model", "week"]).auc.mean().round(4).to_dict()

# =========================================================================== 6. AUDITORÍA
if os.path.exists("results_auditoria/auditoria.csv"):
    A = pd.read_csv("results_auditoria/auditoria.csv")
    L = ["\\begin{table}[H]", "\\centering",
         "\\caption{Auditoría del procesamiento completo sobre los datos reales de OULAD. Cada prueba reconstruye las "
         "variables desde los CSV y comprueba una regla del protocolo. Casos: celdas (matrícula $\\times$ semana "
         "$\\times$ variable), registros o identificadores comprobados, según la prueba.}",
         "\\label{tab:auditoria}", "\\scriptsize",
         "\\begin{tabularx}{\\textwidth}{>{\\raggedright\\arraybackslash}p{2.6cm} >{\\raggedright\\arraybackslash}X "
         "r r >{\\raggedright\\arraybackslash}p{2.1cm}}", "\\toprule",
         "Regla & Prueba & Casos & Incumpl. & Resultado \\\\", "\\midrule"]
    for _, r_ in A.iterrows():
        pr = str(r_.prueba).replace("_", "\\_").replace("%", "\\%")
        pr = pr.replace("3,000", "3\\,000").replace("2,975", "2\\,975").replace("16,181", "16\\,181")
        th = lambda n: f"{n:,}".replace(",", "\\,")  # noqa: E731
        L.append(f"{r_.regla} & {pr} & {th(int(r_.casos))} & {th(int(r_.incumplimientos))} & {r_.resultado} \\\\")
    L += ["\\bottomrule", "\\end{tabularx}", "\\end{table}"]
    write("tab_auditoria.tex", L)

# Efecto de las matrículas con inscripción posterior al corte (hallazgo de la auditoría)
# Las predicciones de results_fuga usan el orden de matrículas del preprocesamiento v4 (29 196);
# fechas_matricula_v4 reconstruye ese orden desde los CSV originales.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reevaluar_mascara import fechas_matricula_v4  # noqa: E402
dreg, _ = fechas_matricula_v4("data/raw")
rows = []
for m in MOD:
    sub = "cmh" if m == "cmh_transformer" else "base"
    for f in sorted(glob.glob(f"results_fuga/P0/{sub}/temporal/preds/{m}_s*.npz")):
        z = np.load(f)
        for w in W:
            al = z["alive"][:, w - 1]
            ok = al & ~(dreg[z["test_idx"]] >= 7 * w)
            rows.append(dict(model=m, week=w, n_tardias=int((al & ~ok).sum()),
                             d_auc=roc_auc_score(z["y"][ok], z["prob"][ok, w - 1]) - roc_auc_score(z["y"][al], z["prob"][al, w - 1])))
T_ = pd.DataFrame(rows)
LOG["inscripcion_tardia"] = dict(n_por_semana=T_.groupby("week").n_tardias.max().to_dict(),
                                 max_abs_dauc=float(T_.d_auc.abs().max()))

def _k(o):
    if isinstance(o, dict):
        return {str(k): _k(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_k(v) for v in o]
    return o


json.dump(_k(LOG), open(f"{RES}/log.json", "w"), indent=1, default=str, ensure_ascii=False)
print("LOG guardado")
