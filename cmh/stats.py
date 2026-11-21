"""
stats.py — Resumen y pruebas de significancia.
==============================================

Dos niveles de evidencia, complementarios:

1) Variabilidad por semilla: media ± desv. estándar e IC 95 % (t de Student).
   Prueba de Wilcoxon de rangos con signo pareada por semilla.
   OJO: con n = 5 semillas el p-valor bilateral mínimo posible es 2/32 = 0.0625,
   así que NUNCA puede ser < 0.05. Usar >= 6 semillas (aquí: 10).

2) Variabilidad por muestra de test: bootstrap pareado de estudiantes sobre la
   diferencia de AUC entre dos modelos (predicciones promediadas entre semillas).

Como se comparan varias semanas a la vez, se corrige con Holm-Bonferroni.
"""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


def mean_ci(values, conf=0.95):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan
    m, sd = v.mean(), v.std(ddof=1) if n > 1 else 0.0
    h = stats.t.ppf((1 + conf) / 2, n - 1) * sd / np.sqrt(n) if n > 1 else 0.0
    return m, sd, m - h, m + h


def wilcoxon_paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 6:
        return np.nan                    # sin potencia para alcanzar p < 0.05
    if np.allclose(a, b):
        return 1.0
    return float(stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)


def paired_bootstrap_auc(y, pa, pb, n_boot=2000, seed=0):
    """Δ = AUC(a) - AUC(b) con IC 95 % y p-valor bilateral por bootstrap pareado."""
    rng = np.random.default_rng(seed)
    y, pa, pb = map(np.asarray, (y, pa, pb))
    base = roc_auc_score(y, pa) - roc_auc_score(y, pb)
    n, diffs = len(y), []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(base), float(lo), float(hi), float(min(p, 1.0))


def holm(pvals):
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(p[ok])
    pv = p[ok][idx]
    m = len(pv)
    adj = np.maximum.accumulate((m - np.arange(m)) * pv)
    res = np.empty(m)
    res[idx] = np.minimum(adj, 1.0)
    out[ok] = res
    return out
