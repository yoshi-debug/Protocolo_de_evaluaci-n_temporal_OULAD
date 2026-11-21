"""
train.py — Bucle de entrenamiento genérico para modelos secuenciales.
====================================================================

- AdamW + recorte de gradiente.
- pos_weight = n_neg / n_pos calculado en TRAIN (clase positiva = en riesgo).
- Early stopping con la AUC media sobre las semanas de evaluación en VALIDACIÓN
  (no con la pérdida: lo que nos importa es la discriminación en los cortes).
- Semillas fijadas en numpy, random y torch para reproducibilidad.
"""
import copy
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .losses import masked_bce
from .metrics import mean_auc


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _tensors(arrs):
    Xd, Xs, alive, y = arrs
    return (torch.from_numpy(Xd), torch.from_numpy(Xs),
            torch.from_numpy(alive.astype(bool)), torch.from_numpy(y))


@torch.no_grad()
def predict_proba(model, arrs, batch_size=512, device="cpu"):
    """Devuelve probabilidades [N, T] (sigmoide de los logits)."""
    model.eval()
    Xd, Xs, _, _ = _tensors(arrs)
    out = []
    for i in range(0, len(Xd), batch_size):
        z = model(Xd[i:i + batch_size].to(device), Xs[i:i + batch_size].to(device))
        out.append(torch.sigmoid(z).cpu().numpy())
    return np.concatenate(out, axis=0)


def train_model(model, data, tcfg, eval_weeks, seed, device="cpu", verbose=True):
    set_seed(seed)
    if tcfg.num_threads:
        torch.set_num_threads(tcfg.num_threads)
    model.to(device)
    tr = _tensors(data["train"])
    y_tr = tr[3]
    pos_weight = ((y_tr == 0).sum() / (y_tr == 1).sum().clamp_min(1)).to(device)

    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(*tr), batch_size=tcfg.batch_size, shuffle=True,
                        generator=g, drop_last=False)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)

    best, best_state, bad, hist = -np.inf, None, 0, []
    for ep in range(1, tcfg.epochs + 1):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for xd, xs, al, yy in loader:
            xd, xs, al, yy = xd.to(device), xs.to(device), al.to(device), yy.to(device)
            logits = model(xd, xs)
            loss = masked_bce(logits, yy, al, pos_weight, tcfg.loss_mode)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        p_va = predict_proba(model, data["val"], device=device)
        _, _, al_va, y_va = data["val"]
        val_auc = mean_auc(p_va, y_va, al_va, eval_weeks)
        hist.append({"epoch": ep, "train_loss": tot / max(nb, 1), "val_mean_auc": val_auc,
                     "sec": time.time() - t0})
        if verbose:
            print(f"    ep {ep:02d}  loss={tot / max(nb, 1):.4f}  val_AUC(media)={val_auc:.4f}")
        if val_auc > best + 1e-4:
            best, best_state, bad = val_auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= tcfg.patience:
                break
    model.load_state_dict(best_state)
    return model, hist
