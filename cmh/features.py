"""
features.py — Funciones de ingeniería de características, 100% causales.
=========================================================================

Regla de oro: el valor de una característica en la semana t solo puede depender
de datos de las semanas 0..t. Cada función de este archivo está escrita con
NumPy puro para que se pueda probar con tests unitarios (ver tests/test_features.py).

Todas reciben matrices [N, T] (N matrículas, T semanas).
"""
import numpy as np


def alive_mask(date_unregistration: np.ndarray, n_weeks: int) -> np.ndarray:
    """
    Máscara de "aún matriculado al final de la semana w".

        alive[n, w] = True  si el estudiante n NO se ha retirado antes de 7(w+1).

    ¿Por qué importa?  Un estudiante que ya se retiró en la semana 5 no necesita
    una alerta en la semana 10: predecir sobre él infla las métricas (es trivial
    acertar que alguien que ya no hace clic "va a fallar"). Por eso las métricas
    de la semana w se calculan SOLO sobre la cohorte alive[:, w].

    Propiedad clave (probada en los tests): para cada fila, alive es un PREFIJO
    de Trues seguido de Falses. Gracias a eso, con atención causal, las semanas
    posteriores al retiro nunca influyen en las semanas válidas.

    Args:
        date_unregistration: [N] días respecto al inicio (NaN = nunca se retiró).
    Returns:
        bool [N, T]
    """
    u = np.asarray(date_unregistration, dtype=np.float64)
    week_end = 7.0 * (np.arange(n_weeks) + 1)               # [T]  fin de cada semana
    never = np.isnan(u)[:, None]                             # [N,1]
    later = u[:, None] >= week_end[None, :]                  # [N,T] (NaN >= x -> False)
    return never | later


def inactivity_streak(clicks: np.ndarray) -> np.ndarray:
    """
    δ_t = número de semanas CONSECUTIVAS sin clics, terminando en t (inclusive).

    Ejemplo: clics = [5, 0, 0, 3, 0]  ->  δ = [0, 1, 2, 0, 1]
    Es causal por construcción: se recorre el tiempo hacia adelante.
    """
    N, T = clicks.shape
    out = np.zeros((N, T), dtype=np.float32)
    run = np.zeros(N, dtype=np.float32)
    for t in range(T):
        run = np.where(clicks[:, t] > 0, 0.0, run + 1.0)
        out[:, t] = run
    return out


def causal_relative_intensity(log_clicks: np.ndarray) -> np.ndarray:
    """
    a_t = l_t - media(l_0, ..., l_{t-1})      con a_0 = 0.

    CORRECCIÓN respecto al borrador "SAKT Modificado": si la "media histórica
    del estudiante" se calcula sobre las 32 semanas, a_t contiene información
    del futuro (fuga temporal). Aquí usamos una media EXPANSIVA que solo mira
    las semanas anteriores a t.
    """
    N, T = log_clicks.shape
    csum = np.cumsum(log_clicks, axis=1)                     # suma de 0..t
    prev_sum = csum - log_clicks                             # suma de 0..t-1
    n_prev = np.arange(T, dtype=np.float32)[None, :]         # cuántas semanas previas hay
    prev_mean = np.divide(prev_sum, n_prev,
                          out=np.zeros_like(prev_sum, dtype=np.float32),
                          where=n_prev > 0)
    out = log_clicks - prev_mean
    out[:, 0] = 0.0
    return out.astype(np.float32)


def leaky_relative_intensity(log_clicks: np.ndarray) -> np.ndarray:
    """
    Versión CON FUGA (media sobre todo el curso). Existe solo para el experimento
    de ablación que muestra cuánto se inflan las métricas por la fuga temporal.
    NO usar en el modelo principal.
    """
    return (log_clicks - log_clicks.mean(axis=1, keepdims=True)).astype(np.float32)


def cumulative(x: np.ndarray) -> np.ndarray:
    """Suma acumulada causal a lo largo del tiempo."""
    return np.cumsum(x, axis=1)
