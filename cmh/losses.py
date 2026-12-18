"""
losses.py — Pérdidas enmascaradas.
==================================

multi_horizon (propuesta):
    L = (1 / Σ_n Σ_t m_nt) · Σ_n Σ_t m_nt · BCE(z_nt, y_n; pw)
    m_nt = alive[n, t]  (solo semanas en que el estudiante sigue matriculado)

last_step (réplica del borrador, como ablación):
    L = (1/N) · Σ_n BCE(z_{n, t_n}, y_n; pw),   t_n = última semana válida de n

Con pos_weight pw, BCEWithLogits calcula:
    -[ pw · y · log σ(z) + (1 - y) · log(1 - σ(z)) ]
(nota para la tesis: en la ec. 3.6 del borrador falta el σ y debería escribirse
sobre el logit z; además pw multiplica solo al término positivo, como arriba.)
"""
import torch
import torch.nn.functional as F


def masked_bce(logits, y, alive, pos_weight=None, mode="multi_horizon"):
    """
    logits [B,T]  y [B]  alive [B,T] (bool)
    """
    if mode == "multi_horizon":
        target = y.unsqueeze(1).expand_as(logits)                    # [B,T]
        loss = F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=pos_weight, reduction="none")
        m = alive.float()
        return (loss * m).sum() / m.sum().clamp_min(1.0)
    if mode == "last_step":
        # alive es un bloque contiguo de Trues => última semana válida = último True
        T = alive.shape[1]
        idx = torch.arange(T, device=alive.device).expand_as(alive)
        last = torch.where(alive, idx, torch.zeros_like(idx)).max(1).values   # [B]
        z = logits.gather(1, last.unsqueeze(1)).squeeze(1)           # [B]
        return F.binary_cross_entropy_with_logits(z, y, pos_weight=pos_weight)
    raise ValueError(mode)
