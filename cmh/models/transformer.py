"""
transformer.py — Transformer causal multi-horizonte (CMH-Transformer).
======================================================================

Diferencias con el borrador "SAKT Modificado":

1) Proyección de entrada = UNA capa Linear(F -> D).
   La "suma de embeddings" del borrador,  e_t = W_x x_t + W_a a_t + W_δ δ_t,
   es exactamente  e_t = [W_x | W_a | W_δ] · [x_t, a_t, δ_t]^T,  es decir, una
   Linear(3 -> D) sobre los canales concatenados (demostrado en
   tests/test_models.py::test_summed_embeddings_equal_concat_linear).
   Se mantiene la idea, pero se describe con honestidad: no es una innovación.

2) Una predicción POR SEMANA (logits [B, T]), no solo en la última.
   La ecuación (3.1) del borrador ya define ŷ_t para cada t; entrenar solo con
   ŷ_T y luego evaluar secuencias truncadas genera un desajuste entre
   entrenamiento y prueba. Aquí la pérdida se suma sobre todas las semanas válidas.

3) Embedding aprendido de la semana del curso (opcional, se ablaciona).
   Sin información de posición, 3 clics en la semana 2 y en la semana 25 se
   ven igual. δ_t (racha de inactividad) NO codifica la posición.

4) Contexto estático (demografía, créditos, registro, clics previos) proyectado
   y sumado a cada paso: es información conocida desde la semana 0, así que
   no rompe la causalidad.
"""
import torch
import torch.nn as nn

from .attention import TransformerBlock


class CausalMultiHorizonTransformer(nn.Module):
    def __init__(self, f_dyn, f_static, n_weeks, d_model=64, n_heads=4, n_layers=2,
                 d_ff=128, dropout=0.2, use_week_embedding=True, use_static=True):
        super().__init__()
        self.input_proj = nn.Linear(f_dyn, d_model)
        self.use_static = use_static and f_static > 0
        if self.use_static:
            self.static_proj = nn.Linear(f_static, d_model)
        self.week_emb = nn.Embedding(n_weeks, d_model) if use_week_embedding else None
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout, max_len=n_weeks)
             for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x_dyn, x_static=None, return_attn=False):
        """
        x_dyn    [B, T, F_dyn]
        x_static [B, F_static]
        return   logits [B, T]   (logit de "en riesgo" al final de cada semana)
        """
        B, T, _ = x_dyn.shape
        h = self.input_proj(x_dyn)                                   # [B,T,D]
        if self.use_static:
            h = h + self.static_proj(x_static).unsqueeze(1)          # [B,1,D] -> broadcast en T
        if self.week_emb is not None:
            pos = torch.arange(T, device=x_dyn.device)
            h = h + self.week_emb(pos).unsqueeze(0)                  # [1,T,D]
        h = self.drop(h)
        attns = []
        for blk in self.blocks:
            h, w = blk(h, return_attn)
            attns.append(w)
        logits = self.head(self.ln_f(h)).squeeze(-1)                 # [B,T]
        return (logits, attns) if return_attn else logits
