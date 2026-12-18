"""Tests de causalidad de las características y de la máscara alive."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cmh.features import (alive_mask, causal_relative_intensity,  # noqa: E402
                          inactivity_streak, leaky_relative_intensity)


def test_inactivity_streak_example():
    c = np.array([[5, 0, 0, 3, 0]], dtype=float)
    assert inactivity_streak(c).tolist() == [[0, 1, 2, 0, 1]]


def test_relative_intensity_is_causal_and_leaky_is_not():
    rng = np.random.default_rng(0)
    l = rng.random((3, 10)).astype(np.float32)
    l2 = l.copy()
    l2[:, 6:] += 5.0                                                # cambiar el futuro
    a, a2 = causal_relative_intensity(l), causal_relative_intensity(l2)
    assert np.allclose(a[:, :6], a2[:, :6])                         # pasado intacto
    b, b2 = leaky_relative_intensity(l), leaky_relative_intensity(l2)
    assert not np.allclose(b[:, :6], b2[:, :6])                     # la versión con fuga cambia


def test_relative_intensity_values():
    l = np.array([[1.0, 3.0, 2.0]], dtype=np.float32)
    # a0 = 0 ; a1 = 3 - 1 = 2 ; a2 = 2 - mean(1,3) = 0
    assert np.allclose(causal_relative_intensity(l), [[0.0, 2.0, 0.0]])


def test_alive_mask_is_prefix():
    u = np.array([np.nan, 0.0, 6.0, 7.0, 20.0, 300.0])
    al = alive_mask(u, 5)
    # nunca se retira / retiro día 0 / día 6 / día 7 (fin semana 1) / día 20 / después del horizonte
    assert al[0].all() and not al[1].any() and not al[2].any()
    assert al[3].tolist() == [True, False, False, False, False]
    assert al[4].tolist() == [True, True, False, False, False]
    assert al[5].all()
    for row in al:                                                  # prefijo de Trues
        k = row.sum()
        assert row[:k].all() and not row[k:].any()


def test_alive_mask_checks_registration():
    """Corrección D2: una matrícula no está activa antes de su fecha de matrícula."""
    u = np.array([np.nan, np.nan, np.nan, 20.0])
    r = np.array([-30.0, 10.0, np.nan, 8.0])
    al = alive_mask(u, 5, r)
    assert al[0].all()                                              # matriculada antes del inicio
    assert al[1].tolist() == [False, True, True, True, True]        # matrícula día 10 (semana 2)
    assert al[2].all()                                              # fecha desconocida -> desde el inicio
    assert al[3].tolist() == [False, True, False, False, False]     # matrícula día 8, retiro día 20
    for row in al:                                                  # bloque contiguo de Trues
        idx = np.flatnonzero(row)
        assert len(idx) == 0 or (idx == np.arange(idx[0], idx[-1] + 1)).all()


def test_inactive_weeks_carry_no_information():
    """Semanas inactivas (antes de la matrícula y después del retiro): tras normalizar, sus
    variables dinámicas valen 0 sea cual sea el dato crudo, de modo que no transmiten información
    de la matrícula a las semanas activas (ni al modelo secuencial ni a los agregados tabulares)."""
    from cmh.dataset import Standardizer
    rng = np.random.default_rng(1)
    N, T, F, S = 6, 10, 4, 3
    X = rng.normal(size=(N, T, F)).astype(np.float32)
    Xs = rng.normal(size=(N, S)).astype(np.float32)
    u = np.array([np.nan, 40.0, np.nan, 25.0, np.nan, np.nan])     # retiros
    r = np.array([-10.0, -5.0, 15.0, 8.0, 30.0, np.nan])           # matrículas tardías en 2, 3 y 4
    al = alive_mask(u, T, r)
    sc = Standardizer().fit(X, al, Xs)
    Xa, _ = sc.transform(X.copy(), al, Xs)
    X2 = X.copy()
    X2[~al] = rng.normal(scale=50.0, size=X2[~al].shape)            # basura en las semanas inactivas
    Xb, _ = sc.transform(X2, al, Xs)
    assert np.array_equal(Xa, Xb)                                   # entradas idénticas
    assert (Xa[~al] == 0).all()
    assert not al[2, :2].any() and al[2, 2:].all()                  # semanas 1-2 antes de la matrícula
