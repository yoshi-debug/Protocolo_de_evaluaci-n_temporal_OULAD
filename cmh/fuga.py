"""
fuga.py — Variantes CON FUGA deliberada para el experimento factorial P0–P3.
=============================================================================

ESTAS VARIANTES SON CONTROLES DIAGNÓSTICOS. NO SON PROPUESTAS DE USO REAL.

Diseño (observación 2 del asesor):
    P0  protocolo completo            actividad válida      evaluaciones válidas
    P1  fuga de actividad             actividad con fuga    evaluaciones válidas
    P2  fuga de evaluaciones          actividad válida      evaluaciones con fuga
    P3  ambas fugas                   actividad con fuga    evaluaciones con fuga

Cómo se inyecta la fuga: se conservan EXACTAMENTE los mismos nombres, la misma
fórmula y la misma dimensión de cada variable; lo único que cambia es el
INTERVALO usado para calcular los agregados. En lugar de terminar en la semana w,
el agregado se calcula sobre todo el curso. Es el error típico de "agregar antes
de cortar" (Tabla 1 de LEAP).

Como el valor contaminado se coloca en TODAS las semanas, incluso en las
anteriores al corte, la máscara causal de los modelos secuenciales no lo
protege: la información futura ya está dentro de las entradas que el modelo
puede mirar.

Se mantienen EXCLUIDOS en todas las condiciones:
    - la etiqueta final,
    - la fecha de retiro como predictor,
    - el examen final.

Variables de actividad que se contaminan (P1, P3):
    click_active_days_frac       fracción de días activos  -> sobre todas las semanas matriculadas
    click_inactivity_streak_log  racha de inactividad      -> racha MÁXIMA de todo el curso
    click_rel_intensity          l_t - media(l_0..l_{t-1}) -> l_t - media de TODO el curso
  (los clics semanales por familia NO son agregados y quedan igual)

Variables de evaluaciones que se contaminan (P2, P3):
    assess_sub_cum_log, assess_frac_submitted, assess_late_frac,
    assess_mean_score, assess_has_score
    -> se calculan con TODAS las entregas y notas del curso (sin el examen),
       sin importar la fecha de entrega ni la fecha en que la nota sería visible.
  (assess_due_cum_log es el calendario público del curso: no depende del
   estudiante y queda igual)
"""
import numpy as np

ACT_LEAK = ["click_active_days_frac", "click_inactivity_streak_log", "click_rel_intensity"]
ASS_LEAK = ["assess_sub_cum_log", "assess_frac_submitted", "assess_late_frac",
            "assess_mean_score", "assess_has_score"]
CONDICIONES = {"P0": (False, False), "P1": (True, False), "P2": (False, True), "P3": (True, True)}


def _course_mean(x, alive):
    """Media de x[n, :] sobre las semanas en que el estudiante sigue matriculado."""
    cnt = np.maximum(alive.sum(1, keepdims=True), 1)
    return (np.where(alive, x, 0.0).sum(1, keepdims=True) / cnt).astype(np.float32)


def leaky_activity(total, days, alive):
    """Devuelve las 3 variables de actividad calculadas sobre todo el curso. [N,T] cada una."""
    N, T = total.shape
    log_total = np.log1p(total)
    act = _course_mean(days / 7.0, alive)                               # [N,1]
    # racha máxima de semanas sin clics dentro del periodo matriculado
    run = np.zeros(N, np.float32)
    best = np.zeros(N, np.float32)
    for t in range(T):
        run = np.where(alive[:, t], np.where(total[:, t] > 0, 0.0, run + 1.0), run)
        best = np.maximum(best, run)
    rel = log_total - _course_mean(log_total, alive)                    # centrado con todo el curso
    return {
        "click_active_days_frac": np.repeat(act, T, 1),
        "click_inactivity_streak_log": np.repeat(np.log1p(best)[:, None], T, 1),
        "click_rel_intensity": rel.astype(np.float32),
    }


def leaky_assessments(s, due_cum, N, T, use_scores=True):
    """
    s: DataFrame de entregas (sin examen, sin 'banked') con columnas idx, late, score.
    Agregados de TODO el curso, repetidos en cada semana.
    """
    idx = s["idx"].to_numpy()
    sub_tot = np.bincount(idx, minlength=N).astype(np.float32)
    late_tot = np.bincount(idx, weights=s["late"].to_numpy(), minlength=N).astype(np.float32)
    rep = lambda v: np.repeat(v[:, None], T, 1).astype(np.float32)      # noqa: E731
    out = {
        "assess_sub_cum_log": rep(np.log1p(sub_tot)),
        "assess_frac_submitted": np.clip(rep(sub_tot) / np.maximum(due_cum, 1.0), 0.0, 1.0),
        "assess_late_frac": rep(late_tot / np.maximum(sub_tot, 1.0)),
    }
    if use_scores:
        sc = s.loc[s["score"].notna()]
        j = sc["idx"].to_numpy()
        ssum = np.bincount(j, weights=sc["score"].to_numpy(), minlength=N)
        scnt = np.bincount(j, minlength=N).astype(np.float64)
        out["assess_mean_score"] = rep((ssum / np.maximum(scnt, 1.0)) / 100.0)
        out["assess_has_score"] = rep((scnt > 0).astype(np.float32))
    return out
