"""
attention.py — Atención multi-cabeza causal implementada desde cero.
====================================================================

Formas (shapes) que conviene memorizar:
    B = batch, T = semanas, D = d_model, H = cabezas, dk = D / H

    x            [B, T, D]
    Q, K, V      [B, H, T, dk]
    scores       [B, H, T, T]     scores[b,h,i,j] = cuánto mira la semana i a la semana j
    attn         [B, H, T, T]     softmax por filas (cada fila suma 1)
    salida       [B, T, D]

Máscara causal: la semana i solo puede mirar semanas j <= i.
    mask[i, j] = True  si j > i  (futuro)  -> score = -inf -> peso 0 tras softmax

¿Puede una fila quedar entera en -inf (y producir NaN)? No: la diagonal j = i
nunca se enmascara. Por eso NO necesitamos máscara de padding: el padding
(semanas tras el retiro) siempre está al FINAL de la secuencia, y la máscara
causal ya impide que las semanas válidas lo vean (ver tests/test_models.py).
"""
import math

import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, max_len: int = 512):
        super().__init__()
        assert d_model % n_heads == 0, "d_model debe ser divisible por n_heads"
        self.h, self.dk = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)        # Q, K, V en una sola multiplicación
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        future = torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("future_mask", future, persistent=False)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)                       # 3 x [B,T,D]
        # [B,T,D] -> [B,T,H,dk] -> [B,H,T,dk]
        q = q.view(B, T, self.h, self.dk).transpose(1, 2)
        k = k.view(B, T, self.h, self.dk).transpose(1, 2)
        v = v.view(B, T, self.h, self.dk).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk)      # [B,H,T,T]
        scores = scores.masked_fill(self.future_mask[:T, :T], float("-inf"))
        attn = torch.softmax(scores, dim=-1)                         # filas suman 1
        y = self.drop(attn) @ v                                      # [B,H,T,dk]
        y = y.transpose(1, 2).contiguous().view(B, T, D)             # [B,T,D]
        y = self.out(y)
        return (y, attn) if return_attn else (y, None)


class TransformerBlock(nn.Module):
    """Bloque pre-LN:  x = x + Attn(LN(x));  x = x + FFN(LN(x))."""

    def __init__(self, d_model, n_heads, d_ff, dropout, max_len=512):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout, max_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, return_attn=False):
        a, w = self.attn(self.ln1(x), return_attn)
        x = x + self.drop(a)
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x, w
