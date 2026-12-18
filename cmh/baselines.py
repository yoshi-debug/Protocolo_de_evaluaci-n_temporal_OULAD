"""
baselines.py — Líneas base tabulares "por corte" (lo que un revisor exigirá).
============================================================================

En OULAD, modelos tabulares sobre agregados (regresión logística, gradient
boosting) suelen ser muy competitivos. Si el Transformer no los supera, la tesis
debe decirlo: ese también es un resultado.

Para cada semana de corte w se entrena un modelo independiente con:
    [media(x_0..x_w), x_w, max(x_0..x_w), estáticas]
usando solo estudiantes de train aún matriculados en w.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


def cutoff_features(Xd, Xs, t):
    past = Xd[:, : t + 1, :]                                         # [N, t+1, F]
    return np.concatenate([past.mean(1), past[:, -1, :], past.max(1), Xs], axis=1)


def _make(name, seed):
    if name == "logreg":
        return LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                              class_weight="balanced", early_stopping=True,
                                              validation_fraction=0.15, random_state=seed)
    raise ValueError(name)


def fit_predict_tabular(name, data, eval_weeks, seed, use_static=True):
    """Devuelve probabilidades de test [N_test, T] (NaN en semanas no evaluadas)."""
    Xd_tr, Xs_tr, al_tr, y_tr = data["train"]
    Xd_te, Xs_te, _, _ = data["test"]
    if not use_static:                                   # ablación: sin variables estáticas
        Xs_tr, Xs_te = Xs_tr[:, :0], Xs_te[:, :0]
    T = Xd_tr.shape[1]
    prob = np.full((len(Xd_te), T), np.nan, dtype=np.float32)
    for w in eval_weeks:
        t = w - 1
        if t >= T:
            continue
        m = al_tr[:, t]
        clf = _make(name, seed)
        clf.fit(cutoff_features(Xd_tr[m], Xs_tr[m], t), y_tr[m].astype(int))
        prob[:, t] = clf.predict_proba(cutoff_features(Xd_te, Xs_te, t))[:, 1]
    return prob
