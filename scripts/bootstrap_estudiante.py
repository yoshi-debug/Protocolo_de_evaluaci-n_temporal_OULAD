"""
bootstrap_estudiante.py — Bootstrap pareado agrupado por ESTUDIANTE (comprobación de dependencia).
==================================================================================================

En la prueba principal (2014J) hay 10 204 matrículas pero 9 759 estudiantes: algunas personas
cursan más de un módulo. El bootstrap pareado del Capítulo 5 remuestrea MATRÍCULAS, lo que
supone que las matrículas son independientes. Si un mismo estudiante aparece dos veces, sus
dos predicciones pueden estar correlacionadas y los intervalos podrían quedar demasiado
estrechos.

Este script repite las comparaciones con un bootstrap AGRUPADO: en cada réplica se sortean
ESTUDIANTES con reemplazo y se incluyen TODAS sus matrículas activas en la semana. Así la
dependencia entre matrículas de una misma persona queda dentro de cada réplica.

Para cada semana (4, 8, 12) y cada par de modelos se reporta:
    Δ = AUC(a) − AUC(b) sobre las predicciones promediadas entre semillas,
    IC 95 % y p bilateral con bootstrap por matrícula y con bootstrap por estudiante.

Uso:
    python scripts/bootstrap_estudiante.py --preds results/temporal/preds \
        --data data/processed/meta_v4.npz --out results_mascara/bootstrap_estudiante.csv
        (máscara anterior: las predicciones de results/ usan los índices del preprocesamiento v4)
    python scripts/bootstrap_estudiante.py --preds results_v5/temporal/preds \
        --data data/processed/oulad_weekly.npz --out results_v5/bootstrap_estudiante.csv
        (máscara corregida: comparación principal de la tesis)
"""
import argparse
import glob
import itertools
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MODELOS = ["cmh_transformer", "lstm", "gru", "logreg", "hgb"]


def promedio_semillas(preds_dir, modelo):
    fs = sorted(glob.glob(os.path.join(preds_dir, f"{modelo}_s*.npz")))
    zs = [np.load(f) for f in fs]
    idx = zs[0]["test_idx"]
    for z in zs:
        assert (z["test_idx"] == idx).all()
    prob = np.mean([z["prob"] for z in zs], axis=0)
    return idx, prob, zs[0]["y"], zs[0]["alive"].astype(bool), len(fs)


def bootstrap(y, pa, pb, grupos, R, rng):
    """Devuelve las R diferencias de AUC. grupos=None -> por matrícula."""
    n = len(y)
    if grupos is None:
        filas = [rng.integers(0, n, n) for _ in range(R)]
    else:
        uniq, inv = np.unique(grupos, return_inverse=True)
        miembros = [np.flatnonzero(inv == g) for g in range(len(uniq))]
        filas = []
        for _ in range(R):
            g = rng.integers(0, len(uniq), len(uniq))
            filas.append(np.concatenate([miembros[k] for k in g]))
    out = []
    for i in filas:
        if y[i].min() == y[i].max():
            continue
        out.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    return np.array(out)


def resumen(d):
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return lo, hi, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results/temporal/preds")
    ap.add_argument("--data", default="data/processed/meta_v4.npz")
    ap.add_argument("--weeks", default="4,8,12")
    ap.add_argument("--R", type=int, default=2000)
    ap.add_argument("--out", default="results_mascara/bootstrap_estudiante.csv")
    a = ap.parse_args()

    sid_all = np.load(a.data, allow_pickle=True)["meta_id_student"]
    P = {m: promedio_semillas(a.preds, m) for m in MODELOS}
    idx, _, y, alive, _ = P[MODELOS[0]]
    sid = sid_all[idx]
    print(f"matrículas de prueba: {len(idx)}  estudiantes distintos: {len(np.unique(sid))}")

    filas = []
    for w in [int(x) for x in a.weeks.split(",")]:
        m = alive[:, w - 1]
        yy, gg = y[m], sid[m]
        for ma, mb in itertools.combinations(MODELOS, 2):
            pa, pb = P[ma][1][m, w - 1], P[mb][1][m, w - 1]
            delta = roc_auc_score(yy, pa) - roc_auc_score(yy, pb)
            rng = np.random.default_rng(w)                    # mismas réplicas para cada par
            dm = bootstrap(yy, pa, pb, None, a.R, rng)
            rng = np.random.default_rng(1000 + w)
            de = bootstrap(yy, pa, pb, gg, a.R, rng)
            lm, hm, pm = resumen(dm)
            le, he, pe = resumen(de)
            filas.append(dict(semana=w, modelo_a=ma, modelo_b=mb, n=int(m.sum()),
                              estudiantes=int(len(np.unique(gg))), delta=delta,
                              ic_mat_lo=lm, ic_mat_hi=hm, p_mat=pm,
                              ic_est_lo=le, ic_est_hi=he, p_est=pe,
                              ancho_mat=hm - lm, ancho_est=he - le))
            print(filas[-1])
    df = pd.DataFrame(filas)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    df["mismo_signo_significancia"] = (df.p_mat < 0.05) == (df.p_est < 0.05)
    print(df[["semana", "modelo_a", "modelo_b", "delta", "p_mat", "p_est",
              "ancho_mat", "ancho_est", "mismo_signo_significancia"]].round(4).to_string())


if __name__ == "__main__":
    main()
