"""
report.py — Panel de estadísticas en HTML (se abre con doble clic en el navegador).
==================================================================================

    python scripts/report.py --results results
    -> results/reporte.html

Qué contiene (por cada partición encontrada en results/: temporal, random, module_*):
    1. Propuesta vs. base: CMH-Transformer contra la réplica de "SAKT Modificado",
       con Δ ROC-AUC, IC 95 % por bootstrap y p corregido por Holm.
    2. Ranking de todos los modelos: ROC-AUC por semana (media ± d.e.), el mejor en negrita.
    3. Calibración y PR-AUC en las semanas clave (PR-AUC, Brier, ECE).
    4. Ablaciones (si se corrieron).
    5. Costo de cómputo: segundos de entrenamiento y épocas por modelo.
    6. Optimismo: aleatoria vs. temporal (si existen ambas carpetas).
    7. Figuras: AUC(t), PR-AUC(t) y calibración.

Llama a scripts/analyze.py automáticamente para regenerar tablas y figuras.
"""
import argparse
import base64
import glob
import html
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROPOSAL, BASE = "cmh_transformer", "sakt_mod_replica"
ABLATIONS = ["transformer_last", "cmh_no_week_emb", "cmh_no_static", "cmh_clicks_only", BASE]
NICE = {
    "cmh_transformer": "CMH-Transformer (propuesta)",
    "sakt_mod_replica": "SAKT Modificado (base, réplica)",
    "transformer_last": "Transformer, pérdida solo último paso",
    "cmh_no_week_emb": "Propuesta sin embedding de semana",
    "cmh_no_static": "Propuesta sin variables estáticas",
    "cmh_clicks_only": "Propuesta solo con clics",
    "lstm": "LSTM", "gru": "GRU", "logreg": "Regresión logística", "hgb": "Gradient Boosting",
}

CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:1080px;margin:32px auto;
     padding:0 20px;color:#0b0b0b;background:#fcfcfb;line-height:1.45}
h1{font-size:24px;margin-bottom:4px} h2{font-size:19px;margin-top:40px;border-bottom:1px solid #e6e5e1;padding-bottom:6px}
h3{font-size:15px;margin-top:24px} .muted{color:#52514e;font-size:13px}
table{border-collapse:collapse;font-size:13px;margin:10px 0 6px;width:100%}
th,td{border-bottom:1px solid #e6e5e1;padding:6px 8px;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left} th{background:#f3f2ef;font-weight:600}
tr.prop td{background:#eaf2fc} .good{color:#0a7a0a;font-weight:600} .bad{color:#b42318;font-weight:600}
.card{display:inline-block;border:1px solid #e6e5e1;border-radius:8px;padding:12px 16px;margin:6px 8px 6px 0;min-width:170px;background:#fff}
.card b{display:block;font-size:22px} img{max-width:100%;border:1px solid #e6e5e1;border-radius:8px;margin:8px 0}
.warn{background:#fff7e6;border:1px solid #f0c36d;border-radius:8px;padding:10px 14px;font-size:13px}
"""


def img_tag(path):
    if not os.path.exists(path):
        return ""
    b = base64.b64encode(open(path, "rb").read()).decode()
    return f'<img src="data:image/png;base64,{b}" alt="{html.escape(os.path.basename(path))}">'


def nice(m):
    return NICE.get(m, m)


def fmt_pm(mu, sd):
    return "—" if pd.isna(mu) else f"{mu:.3f} ± {0 if pd.isna(sd) else sd:.3f}"


def ranking_table(summ, metric, weeks, higher_better=True):
    s = summ[summ.week.isin(weeks)]
    models = list(dict.fromkeys(s.model))
    best = {}
    for w in weeks:
        col = s[s.week == w].set_index("model")[metric]
        if len(col.dropna()):
            best[w] = col.idxmax() if higher_better else col.idxmin()
    rows = []
    for m in models:
        cells = [f"<td>{html.escape(nice(m))}</td>"]
        for w in weeks:
            r = s[(s.model == m) & (s.week == w)]
            if r.empty:
                cells.append("<td>—</td>")
                continue
            txt = fmt_pm(r[metric].iloc[0], r[f"{metric}_sd"].iloc[0])
            cells.append(f"<td><b>{txt}</b></td>" if best.get(w) == m else f"<td>{txt}</td>")
        cls = ' class="prop"' if m == PROPOSAL else ""
        rows.append(f"<tr{cls}>{''.join(cells)}</tr>")
    head = "<tr><th>Modelo</th>" + "".join(f"<th>Sem. {w}</th>" for w in weeks) + "</tr>"
    return f"<table>{head}{''.join(rows)}</table>"


def significance_table(sig, models=None):
    if sig is None or sig.empty:
        return "<p class='muted'>Sin pruebas de significancia (falta el modelo de referencia).</p>"
    s = sig if models is None else sig[sig.model.isin(models)]
    rows = []
    for _, r in s.iterrows():
        d = r.delta_auc
        p = r.p_bootstrap_holm
        cls = "good" if (d > 0 and p < 0.05) else ("bad" if (d < 0 and p < 0.05) else "")
        verdict = ("propuesta mejor" if d > 0 else "propuesta peor") if p < 0.05 else "sin diferencia significativa"
        pw = "n/a" if pd.isna(r.p_wilcoxon_holm) else f"{r.p_wilcoxon_holm:.3f}"
        rows.append(f"<tr><td>{html.escape(nice(r.model))}</td><td>{int(r.week)}</td>"
                    f"<td class='{cls}'>{d:+.4f}</td><td>[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]</td>"
                    f"<td>{p:.3f}</td><td>{pw}</td><td class='{cls}'>{verdict}</td></tr>")
    head = ("<tr><th>Comparado contra la propuesta</th><th>Semana</th><th>Δ ROC-AUC (propuesta − otro)</th>"
            "<th>IC 95 % bootstrap</th><th>p bootstrap (Holm)</th><th>p Wilcoxon semillas (Holm)</th>"
            "<th>Lectura</th></tr>")
    return f"<table>{head}{''.join(rows)}</table>"


def cost_table(df):
    if "train_sec" not in df.columns:
        return ""
    c = df.drop_duplicates(["model", "seed"]).groupby("model", sort=False).agg(
        seg=("train_sec", "mean"), seg_sd=("train_sec", "std"), ep=("epochs", "mean")).reset_index()
    rows = "".join(f"<tr><td>{html.escape(nice(r.model))}</td><td>{fmt_pm(r.seg, r.seg_sd)}</td>"
                   f"<td>{'—' if r.ep == 0 else f'{r.ep:.1f}'}</td></tr>" for r in c.itertuples())
    return ("<table><tr><th>Modelo</th><th>Segundos de entrenamiento por semilla</th>"
            f"<th>Épocas hasta early stopping</th></tr>{rows}</table>")


def section_for(d, key_weeks):
    name = os.path.basename(d.rstrip("/"))
    subprocess.run([sys.executable, os.path.join(HERE, "analyze.py"), "--dir", d,
                    "--ref", PROPOSAL, "--weeks", ",".join(map(str, key_weeks))],
                   check=True, stdout=subprocess.DEVNULL)
    df = pd.read_csv(os.path.join(d, "metrics.csv"))
    summ = pd.read_csv(os.path.join(d, "summary.csv"))
    sigp = os.path.join(d, "significance.csv")
    sig = pd.read_csv(sigp) if os.path.exists(sigp) else None
    all_weeks = sorted(summ.week.unique())
    n_seeds = df.seed.nunique()
    n_test = int(df[df.week == min(all_weeks)].n.max())
    out = [f"<h2>Partición: {html.escape(name)}</h2>",
           f"<div class='card'>Semillas<b>{n_seeds}</b></div>",
           f"<div class='card'>Matrículas en test (sem. {min(all_weeks)})<b>{n_test:,}</b></div>",
           f"<div class='card'>Modelos<b>{df.model.nunique()}</b></div>"]
    if n_seeds < 6:
        out.append("<p class='warn'>Menos de 6 semillas: el Wilcoxon no puede dar p &lt; 0.05. "
                   "Para la tesis usa 10.</p>")

    # 1) propuesta vs base
    if sig is not None and BASE in set(df.model) and PROPOSAL in set(df.model):
        out.append("<h3>1. Propuesta vs. base (réplica de SAKT Modificado)</h3>")
        k = summ[summ.week.isin(key_weeks) & summ.model.isin([PROPOSAL, BASE])]
        cards = []
        for w in key_weeks:
            a = k[(k.model == PROPOSAL) & (k.week == w)].auc
            b = k[(k.model == BASE) & (k.week == w)].auc
            if len(a) and len(b):
                dlt = a.iloc[0] - b.iloc[0]
                cls = "good" if dlt > 0 else "bad"
                cards.append(f"<div class='card'>Semana {w}: ROC-AUC<b>{a.iloc[0]:.3f} vs {b.iloc[0]:.3f}</b>"
                             f"<span class='{cls}'>Δ {dlt:+.3f}</span></div>")
        out += cards
        out.append(significance_table(sig, [BASE]))

    # 2) ranking
    out.append("<h3>2. Ranking: ROC-AUC por semana de corte (media ± d.e.; mejor en negrita)</h3>")
    out.append(ranking_table(summ, "auc", all_weeks))
    out.append("<h3>Comparación estadística de la propuesta contra cada modelo</h3>")
    out.append(significance_table(sig))

    # 3) otras métricas en semanas clave
    for metric, label, hb in (("prauc", "PR-AUC (mayor es mejor)", True),
                              ("brier", "Brier (menor es mejor)", False),
                              ("ece", "ECE — error de calibración (menor es mejor)", False)):
        out.append(f"<h3>3. {label}</h3>")
        out.append(ranking_table(summ, metric, key_weeks, hb))

    # 4) ablaciones
    abl = [m for m in ABLATIONS if m in set(df.model)]
    if abl:
        out.append("<h3>4. Ablaciones: ¿qué aporta cada pieza de la propuesta?</h3>")
        out.append(significance_table(sig, abl))
        out.append("<p class='muted'>Δ &gt; 0 significa que quitar esa pieza empeora el modelo, es decir, la pieza aporta.</p>")

    # 5) costo
    out.append("<h3>5. Costo de cómputo</h3>")
    out.append(cost_table(df))

    # 6) figuras
    out.append("<h3>6. Figuras</h3>")
    out.append(img_tag(os.path.join(d, "fig_auc_vs_week.png")))
    out.append(img_tag(os.path.join(d, "fig_prauc_vs_week.png")))
    for w in key_weeks:
        out.append(img_tag(os.path.join(d, f"fig_calibration_w{w}.png")))
    return "\n".join(out), summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--weeks", default="4,8,12")
    ap.add_argument("--title", default="CMH-Transformer en OULAD — panel de resultados")
    a = ap.parse_args()
    key_weeks = [int(w) for w in a.weeks.split(",")]
    dirs = sorted(p for p in glob.glob(os.path.join(a.results, "*"))
                  if os.path.exists(os.path.join(p, "metrics.csv")))
    if not dirs:
        sys.exit(f"No hay metrics.csv dentro de {a.results}/*/. Corre primero run_experiments.py")
    order = sorted(dirs, key=lambda p: (0 if p.endswith("temporal") else 1, p))
    parts, summs = [], {}
    for d in order:
        body, summ = section_for(d, key_weeks)
        parts.append(body)
        summs[os.path.basename(d)] = summ

    # 7) optimismo aleatoria vs temporal
    if "random" in summs and "temporal" in summs:
        r, t = summs["random"], summs["temporal"]
        m = r.merge(t, on=["model", "week"], suffixes=("_rand", "_temp"))
        m = m[m.week.isin(key_weeks)]
        rows = "".join(
            f"<tr><td>{html.escape(nice(x.model))}</td><td>{int(x.week)}</td><td>{x.auc_rand:.3f}</td>"
            f"<td>{x.auc_temp:.3f}</td><td>{x.auc_rand - x.auc_temp:+.3f}</td>"
            f"<td>{x.ece_rand:.3f}</td><td>{x.ece_temp:.3f}</td></tr>" for x in m.itertuples())
        parts.append("<h2>Optimismo de la partición aleatoria (PI4)</h2><table><tr><th>Modelo</th><th>Semana</th>"
                     "<th>AUC aleatoria</th><th>AUC temporal</th><th>Optimismo</th><th>ECE aleatoria</th>"
                     f"<th>ECE temporal</th></tr>{rows}</table>")

    doc = (f"<!doctype html><html lang='es'><head><meta charset='utf-8'><title>{html.escape(a.title)}</title>"
           f"<style>{CSS}</style></head><body><h1>{html.escape(a.title)}</h1>"
           f"<p class='muted'>Generado con scripts/report.py · métricas sobre la cohorte aún matriculada en cada semana · "
           f"fila azul = propuesta</p>{''.join(parts)}</body></html>")
    out = os.path.join(a.results, "reporte.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(doc)
    print(f"Panel listo: {out}  (ábrelo en el navegador)")


if __name__ == "__main__":
    main()
