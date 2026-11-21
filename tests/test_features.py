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
