"""
metrics.py — Métricas por semana de corte, sobre la cohorte aún matriculada.
============================================================================

Para cada semana w (1-indexada para el lector) se usan solo los estudiantes con
alive[:, w-1] = True. Se reporta:
    ROC-AUC   capacidad de ordenar (no depende del umbral)
    PR-AUC    (average precision) más informativa cuando la clase positiva varía
    Brier     error cuadrático de la probabilidad (calibración + discriminación)
    ECE       error de calibración esperado (10 bins), implementado desde cero
    prev      prevalencia de "en riesgo" en la cohorte (cambia con w: cuidado al comparar)
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def expected_calibration_error(y, p, n_bins=10):
    """ECE = Σ_b (|B_b|/n) · |media(y en b) - media(p en b)|."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def week_metrics(prob, y, alive, weeks):
    """
    prob [N,T] probabilidades; y [N]; alive [N,T]; weeks: semanas 1-indexadas.
    Devuelve lista de dicts (una fila por semana).
    """
    rows = []
    for w in weeks:
        t = w - 1
        if t >= prob.shape[1]:
            continue
        m = alive[:, t]
        yy, pp = y[m], prob[m, t]
        row = {"week": w, "n": int(m.sum()), "prev": float(yy.mean()) if m.any() else np.nan}
        if m.sum() > 1 and 0 < yy.sum() < len(yy) and np.isfinite(pp).all():
            row.update(auc=roc_auc_score(yy, pp), prauc=average_precision_score(yy, pp),
                       brier=float(np.mean((pp - yy) ** 2)),
                       ece=expected_calibration_error(yy, pp))
        else:
            row.update(auc=np.nan, prauc=np.nan, brier=np.nan, ece=np.nan)
        rows.append(row)
    return rows


def mean_auc(prob, y, alive, weeks):
    v = [r["auc"] for r in week_metrics(prob, y, alive, weeks)]
    return float(np.nanmean(v)) if len(v) else np.nan
