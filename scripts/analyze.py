"""
analyze.py — Tablas, pruebas de significancia y figuras a partir de results/<split>/.
=====================================================================================

    python scripts/analyze.py --dir results/temporal --ref cmh_transformer --weeks 4,8,12

Genera:
    summary.csv / summary.md     media ± d.e. [IC95] por modelo y semana
    significance.csv             Δ AUC vs. modelo de referencia: Wilcoxon (semillas) y
                                 bootstrap pareado (estudiantes), con corrección de Holm por comparación
    fig_auc_vs_week.png, fig_prauc_vs_week.png, fig_calibration_w<k>.png
"""
import argparse
import glob
import os
import sys

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="Mean of empty slice")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cmh.plots import metric_vs_week, reliability_diagram  # noqa: E402
from cmh.stats import holm, mean_ci, paired_bootstrap_auc, wilcoxon_paired  # noqa: E402


def load_preds(d, model):
    files = sorted(glob.glob(os.path.join(d, "preds", f"{model}_s*.npz")))
    return [np.load(f) for f in files]


def avg_preds(d, model):
    """Promedia probabilidades entre semillas si el conjunto de test es el mismo."""
    P = load_preds(d, model)
    same = all(np.array_equal(P[0]["test_idx"], p["test_idx"]) for p in P)
    if same:
        return np.nanmean([p["prob"] for p in P], axis=0), P[0]["y"], P[0]["alive"]
    return P[0]["prob"], P[0]["y"], P[0]["alive"]          # test distinto por semilla: usa la 1.ª


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/temporal")
    ap.add_argument("--ref", default="cmh_transformer")
    ap.add_argument("--weeks", default="4,8,12", help="semanas para pruebas y calibración")
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.dir, "metrics.csv"))
    models = list(dict.fromkeys(df["model"]))
    test_weeks = [int(w) for w in a.weeks.split(",")]

    # ---- 1) Resumen ----
    summ = []
    for (m, w), g in df.groupby(["model", "week"], sort=False):
        row = {"model": m, "week": w, "n_seeds": g["seed"].nunique(), "n_test": int(g["n"].mean()),
               "prev": g["prev"].mean()}
        for k in ("auc", "prauc", "brier", "ece"):
            mu, sd, lo, hi = mean_ci(g[k])
            row[k] = mu
            row[f"{k}_sd"] = sd
            row[f"{k}_ci"] = f"[{lo:.3f}, {hi:.3f}]"
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(a.dir, "summary.csv"), index=False)
    piv = summ.assign(cell=lambda s: s["auc"].map("{:.3f}".format) + " ± " +
                      s["auc_sd"].map("{:.3f}".format)).pivot(index="model", columns="week",
                                                              values="cell").reindex(models)
    with open(os.path.join(a.dir, "summary.md"), "w") as f:
        f.write("ROC-AUC en test (media ± d.e. entre semillas), por semana de corte\n\n")
        f.write(piv.to_markdown() if hasattr(piv, "to_markdown") else piv.to_string())
    print(piv.to_string())

    # ---- 2) Significancia vs referencia ----
    sig = []
    if a.ref in models:
        P_ref, y, al = avg_preds(a.dir, a.ref)
        for m in models:
            if m == a.ref:
                continue
            P_m, _, _ = avg_preds(a.dir, m)
            for w in test_weeks:
                t = w - 1
                r = df[(df.model == a.ref) & (df.week == w)].sort_values("seed")
                o = df[(df.model == m) & (df.week == w)].sort_values("seed")
                common = np.intersect1d(r.seed, o.seed)
                p_w = wilcoxon_paired(r.set_index("seed").loc[common, "auc"],
                                      o.set_index("seed").loc[common, "auc"])
                mk = al[:, t]
                diff, lo, hi, p_b = paired_bootstrap_auc(y[mk], P_ref[mk, t], P_m[mk, t])
                sig.append(dict(ref=a.ref, model=m, week=w, delta_auc=diff, ci_lo=lo, ci_hi=hi,
                                p_bootstrap=p_b, p_wilcoxon_seeds=p_w))
        sig = pd.DataFrame(sig)
        # Familia de Holm = las semanas evaluadas de UNA comparación (propuesta vs. un modelo).
        for col in ("p_bootstrap", "p_wilcoxon_seeds"):
            out = col.replace("_seeds", "") + "_holm"
            sig[out] = sig.groupby("model")[col].transform(lambda s: pd.Series(holm(s.values), index=s.index))
        sig.to_csv(os.path.join(a.dir, "significance.csv"), index=False)
        print("\n", sig.round(4).to_string(index=False))

    # ---- 3) Figuras ----
    metric_vs_week(df, "auc", os.path.join(a.dir, "fig_auc_vs_week.png"), models)
    metric_vs_week(df, "prauc", os.path.join(a.dir, "fig_prauc_vs_week.png"), models)
    for w in test_weeks:
        t = w - 1
        probs, yy = {}, None
        for m in models:
            P, y, al = avg_preds(a.dir, m)
            probs[m] = P[al[:, t], t]
            yy = y[al[:, t]]
        reliability_diagram(yy, probs, os.path.join(a.dir, f"fig_calibration_w{w}.png"), w)
    print(f"\nFiguras y tablas en {a.dir}/")


if __name__ == "__main__":
    main()
