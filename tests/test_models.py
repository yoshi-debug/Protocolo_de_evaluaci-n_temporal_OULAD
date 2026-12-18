"""
Tests de corrección matemática de tensores. Ejecutar:  pytest -q
Cada test documenta una propiedad que la tesis puede afirmar con evidencia.
"""
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cmh.losses import masked_bce  # noqa: E402
from cmh.models import (CausalMultiHorizonTransformer, CausalSelfAttention,  # noqa: E402
                        RecurrentBaseline)

B, T, F, S = 4, 12, 7, 5


def _models():
    torch.manual_seed(0)
    return [CausalMultiHorizonTransformer(F, S, T, d_model=32, n_heads=4, n_layers=2, d_ff=64),
            CausalMultiHorizonTransformer(F, S, T, use_week_embedding=False, use_static=False),
            RecurrentBaseline(F, S, "lstm", hidden=16),
            RecurrentBaseline(F, S, "gru", hidden=16)]


@pytest.mark.parametrize("model", _models())
def test_output_shape_and_finite(model):
    model.eval()
    z = model(torch.randn(B, T, F), torch.randn(B, S))
    assert z.shape == (B, T)
    assert torch.isfinite(z).all()


@pytest.mark.parametrize("model", _models())
def test_causality_future_does_not_change_past(model):
    """Cambiar las semanas t >= t0 NO debe cambiar las predicciones en t < t0."""
    model.eval()
    x, s = torch.randn(B, T, F), torch.randn(B, S)
    t0 = 5
    x2 = x.clone()
    x2[:, t0:] = torch.randn(B, T - t0, F) * 10
    with torch.no_grad():
        z1, z2 = model(x, s), model(x2, s)
    assert torch.allclose(z1[:, :t0], z2[:, :t0], atol=1e-5)
    assert not torch.allclose(z1[:, t0:], z2[:, t0:])           # el futuro sí cambia


def test_attention_rows_sum_to_one_and_upper_triangle_zero():
    att = CausalSelfAttention(16, 4, dropout=0.0).eval()
    _, w = att(torch.randn(2, T, 16), return_attn=True)             # [B,H,T,T]
    assert torch.allclose(w.sum(-1), torch.ones(2, 4, T), atol=1e-6)
    upper = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    assert (w[..., upper] == 0).all()


def test_summed_embeddings_equal_concat_linear():
    """
    Demuestra que  W_x x + W_a a + W_δ δ  ==  Linear(3->D)([x, a, δ]).
    Es decir, la "suma de embeddings" del borrador equivale a una proyección
    lineal de los canales concatenados.
    """
    D = 64
    Wx, Wa, Wd = (nn.Linear(1, D, bias=False) for _ in range(3))
    x, a, d = (torch.randn(B, T, 1) for _ in range(3))
    summed = Wx(x) + Wa(a) + Wd(d)
    lin = nn.Linear(3, D, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.cat([Wx.weight, Wa.weight, Wd.weight], dim=1))  # [D,3]
    assert torch.allclose(summed, lin(torch.cat([x, a, d], -1)), atol=1e-6)


def test_masked_loss_ignores_dead_weeks():
    logits = torch.randn(B, T, requires_grad=True)
    y = torch.tensor([1.0, 0.0, 1.0, 0.0])
    alive = torch.zeros(B, T, dtype=torch.bool)
    for i, L in enumerate([12, 3, 7, 1]):                          # prefijos de distinta longitud
        alive[i, :L] = True
    l1 = masked_bce(logits, y, alive)
    logits2 = logits.detach().clone()
    logits2[~alive] = 1e3                                          # basura en semanas muertas
    l2 = masked_bce(logits2, y, alive)
    assert torch.allclose(l1, l2)
    l1.backward()
    assert (logits.grad[~alive] == 0).all() and torch.isfinite(logits.grad).all()


def test_last_step_loss_uses_last_alive_week():
    logits = torch.zeros(2, T)
    logits[0, 4] = 5.0                                              # última semana viva de la fila 0
    alive = torch.zeros(2, T, dtype=torch.bool)
    alive[0, :5] = True
    alive[1, :] = True
    y = torch.tensor([1.0, 0.0])
    l = masked_bce(logits, y, alive, mode="last_step")
    expected = (nn.functional.softplus(torch.tensor(-5.0)) + nn.functional.softplus(torch.tensor(0.0))) / 2
    assert torch.allclose(l, expected, atol=1e-6)


def test_last_step_loss_with_late_registration():
    """Bloque activo que no empieza en la semana 1 (matrícula tardía)."""
    logits = torch.zeros(1, T)
    logits[0, 6] = 3.0                                              # última semana activa
    alive = torch.zeros(1, T, dtype=torch.bool)
    alive[0, 2:7] = True
    y = torch.tensor([1.0])
    l = masked_bce(logits, y, alive, mode="last_step")
    assert torch.allclose(l, nn.functional.softplus(torch.tensor(-3.0)), atol=1e-6)


def test_padding_suffix_invariance_transformer():
    """Lo que haya después del retiro (sufijo no vivo) no afecta las semanas vivas."""
    m = CausalMultiHorizonTransformer(F, S, T).eval()
    x, s = torch.randn(1, T, F), torch.randn(1, S)
    L = 6
    xa, xb = x.clone(), x.clone()
    xa[:, L:] = 0.0
    xb[:, L:] = 99.0
    with torch.no_grad():
        assert torch.allclose(m(xa, s)[:, :L], m(xb, s)[:, :L], atol=1e-5)


def test_gradients_finite_full_zero_input():
    m = CausalMultiHorizonTransformer(F, S, T)
    z = m(torch.zeros(B, T, F), torch.zeros(B, S))
    z.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
