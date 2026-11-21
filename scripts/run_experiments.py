"""
run_experiments.py — Corre la matriz de experimentos  modelos × semillas × partición.
====================================================================================

Ejemplos:
    # Experimento principal (validación temporal 2013/2014B -> 2014J)
    python scripts/run_experiments.py --split temporal \
        --models cmh_transformer,transformer_last,sakt_mod_replica,lstm,gru,logreg,hgb

    # Ablaciones de la propuesta
    python scripts/run_experiments.py --split temporal \
        --models cmh_transformer,cmh_no_week_emb,cmh_no_static,cmh_clicks_only

    # Prueba rápida
    python scripts/run_experiments.py --split random --seeds 2 --epochs 3

Salidas en results/<split>/:
    metrics.csv                 formato largo: model, seed, week, n, prev, auc, prauc, brier, ece
    history.csv                 curvas de entrenamiento
    preds/<model>_s<seed>.npz   probabilidades de test (para bootstrap y calibración)
"""
import argparse
import os
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cmh.baselines import fit_predict_tabular  # noqa: E402
from cmh.config import ExperimentConfig  # noqa: E402
from cmh.dataset import load_processed, make_split, prepare_arrays  # noqa: E402
from cmh.metrics import week_metrics  # noqa: E402
from cmh.models import CausalMultiHorizonTransformer, RecurrentBaseline  # noqa: E402
from cmh.train import predict_proba, set_seed, train_model  # noqa: E402

# Registro de modelos: cada entrada es una configuración completa y reproducible.
MODELS = {
    # --- Propuesta ---
    "cmh_transformer":  dict(kind="transformer", loss="multi_horizon", fs="all", week_emb=True, static=True),
    # --- Ablaciones de la propuesta ---
    "transformer_last": dict(kind="transformer", loss="last_step", fs="all", week_emb=True, static=True),
    "cmh_no_week_emb":  dict(kind="transformer", loss="multi_horizon", fs="all", week_emb=False, static=True),
    "cmh_no_static":    dict(kind="transformer", loss="multi_horizon", fs="all", week_emb=True, static=False),
    "cmh_clicks_only":  dict(kind="transformer", loss="multi_horizon", fs="clicks", week_emb=True, static=False),
    # --- Réplica fiel del borrador "SAKT Modificado" (3 canales, sin PE, último paso) ---
    "sakt_mod_replica": dict(kind="transformer", loss="last_step", fs="sakt3", week_emb=False, static=False),
    # --- Líneas base secuenciales ---
    "lstm": dict(kind="lstm", loss="multi_horizon", fs="all", static=True),
    "gru":  dict(kind="gru", loss="multi_horizon", fs="all", static=True),
    # --- Líneas base tabulares por corte ---
    "logreg": dict(kind="logreg", fs="all"),
    "hgb":    dict(kind="hgb", fs="all"),
}


def build_model(spec, f_dyn, f_static, T, mcfg):
    if spec["kind"] == "transformer":
        return CausalMultiHorizonTransformer(
            f_dyn, f_static, T, d_model=mcfg.d_model, n_heads=mcfg.n_heads,
            n_layers=mcfg.n_layers, d_ff=mcfg.d_ff, dropout=mcfg.dropout,
            use_week_embedding=spec["week_emb"], use_static=spec["static"])
    return RecurrentBaseline(f_dyn, f_static, cell=spec["kind"], hidden=mcfg.rnn_hidden,
                             dropout=0.3, use_static=spec["static"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/oulad_weekly.npz")
    ap.add_argument("--split", default="temporal", choices=["random", "temporal", "module"])
    ap.add_argument("--test-module", default=None)
    ap.add_argument("--models", default="cmh_transformer,lstm,logreg")
    ap.add_argument("--seeds", type=int, default=None, help="número de semillas (def. config)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    cfg = ExperimentConfig()
    seeds = list(range(a.seeds)) if a.seeds else list(cfg.seeds)
    tcfg = cfg.train if a.epochs is None else replace(cfg.train, epochs=a.epochs)
    d = load_processed(a.data)
    T = d["X_dyn"].shape[1]
    weeks = [w for w in cfg.eval_weeks if w <= T]
    tag = a.split if a.split != "module" else f"module_{a.test_module}"
    out_dir = os.path.join(a.out, tag)
    os.makedirs(os.path.join(out_dir, "preds"), exist_ok=True)

    rows, hist_rows = [], []
    for seed in seeds:
        split = make_split(d, a.split, seed, cfg.val_frac, cfg.test_frac, a.test_module)
        cache = {}
        print(f"\n=== semilla {seed} | train={len(split.train)} val={len(split.val)} "
              f"test={len(split.test)} ===")
        for name in a.models.split(","):
            spec = MODELS[name]
            if spec["fs"] not in cache:
                cache[spec["fs"]] = prepare_arrays(d, split, spec["fs"])
            data = cache[spec["fs"]]
            t0 = time.time()
            print(f"  -> {name}")
            n_epochs = 0
            if spec["kind"] in ("logreg", "hgb"):
                prob = fit_predict_tabular(spec["kind"], data, weeks, seed)
            else:
                set_seed(seed)
                f_dyn, f_static = data["train"][0].shape[2], data["train"][1].shape[1]
                model = build_model(spec, f_dyn, f_static, T, cfg.model)
                model, hist = train_model(model, data, replace(tcfg, loss_mode=spec["loss"]),
                                          weeks, seed, verbose=not a.quiet)
                prob = predict_proba(model, data["test"])
                hist_rows += [dict(model=name, seed=seed, **h) for h in hist]
                n_epochs = len(hist)
            train_sec = time.time() - t0          # costo de cómputo (para la tabla de eficiencia)
            _, _, al_te, y_te = data["test"]
            for r in week_metrics(prob, y_te, al_te, weeks):
                rows.append(dict(model=name, seed=seed, train_sec=train_sec, epochs=n_epochs, **r))
            np.savez_compressed(os.path.join(out_dir, "preds", f"{name}_s{seed}.npz"),
                                prob=prob, y=y_te, alive=al_te, test_idx=split.test)
            last = [r for r in rows if r["model"] == name and r["seed"] == seed]
            msg = "  ".join(f"w{r['week']}:{r['auc']:.3f}" for r in last[:5])
            print(f"     AUC test  {msg} ...  ({time.time() - t0:.1f}s)")
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "metrics.csv"), index=False)
        pd.DataFrame(hist_rows).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    print(f"\nListo. Resultados en {out_dir}/")


if __name__ == "__main__":
    main()
