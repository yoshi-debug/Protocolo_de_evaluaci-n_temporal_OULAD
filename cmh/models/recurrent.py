"""
recurrent.py — Líneas base recurrentes (LSTM / GRU) UNIDIRECCIONALES.
=====================================================================

Unidireccional = causal: h_t depende solo de x_0..x_t. (Un BiLSTM vería el
futuro y sería una comparación inválida para alerta temprana.)
Mismo contrato que el Transformer: devuelve logits [B, T].
"""
import torch
import torch.nn as nn


class RecurrentBaseline(nn.Module):
    def __init__(self, f_dyn, f_static, cell="lstm", hidden=64, n_layers=1,
                 dropout=0.3, use_static=True):
        super().__init__()
        self.use_static = use_static and f_static > 0
        f_in = f_dyn + (f_static if self.use_static else 0)
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(f_in, hidden, num_layers=n_layers, batch_first=True,
                           dropout=dropout if n_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_dyn, x_static=None):
        x = x_dyn
        if self.use_static:
            T = x_dyn.shape[1]
            x = torch.cat([x_dyn, x_static.unsqueeze(1).expand(-1, T, -1)], dim=-1)
        h, _ = self.rnn(x)                                           # [B,T,hidden]
        return self.head(self.drop(h)).squeeze(-1)                   # [B,T]
