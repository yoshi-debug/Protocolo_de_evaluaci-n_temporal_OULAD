"""
run_hpo.py — Búsqueda pequeña de hiperparámetros, igual para todos los modelos.
================================================================================

Responde a la observación "los hiperparámetros fijos limitan las conclusiones".
Para que la comparación sea justa, cada modelo recibe el MISMO tipo de búsqueda:

  1. Rejilla pequeña (4 a 8 configuraciones por modelo), entrenada con la semilla 0.
  2. Criterio de selección: ROC-AUC medio en VALIDACIÓN (semanas 4, 8 y 12).
     El semestre de prueba (2014J) no se usa para elegir nada.
  3. La mejor configuración se reentrena con las semillas 0..S-1 y se evalúa en 2014J.

Salidas en results_hpo/:
    busqueda.csv   una fila por configuración (AUC de validación)
    metrics.csv    métricas de prueba de la mejor configuración (formato de run_experiments)

    python scripts/run_hpo.py --models logreg,hgb,lstm,gru,cmh_transformer --seeds 5
"""
import argparse
import itertools
import os
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cmh.baselines import cutoff_features  # noqa: E402
from cmh.config import ExperimentConfig  # noqa: E402
from cmh.dataset import load_processed, make_split, prepare_arrays  # noqa: E402
from cmh.metrics import week_metrics  # noqa: E402
from cmh.models import CausalMultiHorizonTransformer, RecurrentBaseline  # noqa: E402
from cmh.train import predict_proba, set_seed, train_model  # noqa: E402

SEL_WEEKS = [4, 8, 12]

# Rejillas (todas pequeñas y del mismo orden de tamaño)
GRIDS = {
    "logreg": dict(C=[0.01, 0.1, 1.0, 10.0]),
    "hgb": dict(learning_rate=[0.03, 0.1], max_leaf_nodes=[15, 31], l2_regularization=[0.0, 1.0]),
    "lstm": dict(hidden=[32, 64, 128], dropout=[0.1, 0.3]),
    "gru": dict(hidden=[32, 64, 128], dropout=[0.1, 0.3]),
    "cmh_transformer": dict(d_model=[32, 64], n_layers=[2], dropout=[0.1, 0.2]),
}


def configs(name):
    g = GRIDS[name]
    keys = list(g)
    for vals in itertools.product(*[g[k] for k in keys]):
        yield dict(zip(keys, vals))


def tabular(name, cfg, data, weeks, seed, split_name):
    """Ajusta un modelo por corte y devuelve probabilidades [N, T] del split pedido."""
    Xd_tr, Xs_tr, al_tr, y_tr = data["train"]
    Xd, Xs, _, _ = data[split_name]
    prob = np.full((len(Xd), Xd_tr.shape[1]), np.nan, dtype=np.float32)
    for w in weeks:
        t = w - 1
        m = al_tr[:, t]
        if name == "logreg":
            clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=cfg["C"])
        else:
            clf = HistGradientBoostingClassifier(max_iter=300, class_weight="balanced", early_stopping=True,
                                                 validation_fraction=0.15, random_state=seed, **cfg)
        clf.fit(cutoff_features(Xd_tr[m], Xs_tr[m], t), y_tr[m].astype(int))
        prob[:, t] = clf.predict_proba(cutoff_features(Xd, Xs, t))[:, 1]
    return prob


def neural(name, cfg, data, weeks, seed, base):
    T = data["train"][0].shape[1]
    f_dyn, f_s = data["train"][0].shape[2], data["train"][1].shape[1]
    if name == "cmh_transformer":
        model = CausalMultiHorizonTransformer(f_dyn, f_s, T, d_model=cfg["d_model"], n_heads=4,
                                              n_layers=cfg["n_layers"], d_ff=2 * cfg["d_model"],
                                              dropout=cfg["dropout"], use_week_embedding=True, use_static=True)
    else:
        model = RecurrentBaseline(f_dyn, f_s, cell=name, hidden=cfg["hidden"], dropout=cfg["dropout"],
                                  use_static=True)
    set_seed(seed)
    model, hist = train_model(model, data, replace(base.train, loss_mode="multi_horizon",
                                                   num_threads=int(os.environ.get("CMH_THREADS", "1"))),
                              weeks, seed, verbose=False)
    return model


def val_auc(prob, data):
    _, _, al, y = data["val"]
    return float(np.mean([roc_auc_score(y[al[:, w - 1]], prob[al[:, w - 1], w - 1]) for w in SEL_WEEKS]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="logreg,hgb,lstm,gru,cmh_transformer")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results_hpo")
    a = ap.parse_args()
    base = ExperimentConfig()
    d = load_processed("data/processed/oulad_weekly.npz")
    weeks = list(base.eval_weeks)
    os.makedirs(a.out, exist_ok=True)
    f_bus, f_met = os.path.join(a.out, "busqueda.csv"), os.path.join(a.out, "metrics.csv")
    bus = pd.read_csv(f_bus).to_dict("records") if os.path.exists(f_bus) else []
    met = pd.read_csv(f_met).to_dict("records") if os.path.exists(f_met) else []
    data0 = prepare_arrays(d, make_split(d, "temporal", 0, base.val_frac, base.test_frac), "all")
    for name in a.models.split(","):
        # 1) búsqueda en validación con la semilla 0
        res = []
        for cfg in configs(name):
            t0 = time.time()
            if name in ("logreg", "hgb"):
                pv = tabular(name, cfg, data0, SEL_WEEKS, 0, "val")
            else:
                pv = predict_proba(neural(name, cfg, data0, weeks, 0, base), data0["val"])
            auc = val_auc(pv, data0)
            res.append((auc, cfg))
            bus.append(dict(model=name, config=str(cfg), val_auc=auc, seg=time.time() - t0))
            print(f"{name} {cfg}: AUC val = {auc:.4f} ({time.time() - t0:.0f}s)", flush=True)
            pd.DataFrame(bus).to_csv(f_bus, index=False)
        best = max(res, key=lambda r: r[0])[1]
        print(f"==> {name}: mejor {best}", flush=True)
        # 2) reentrenar la mejor configuración con varias semillas y evaluar en 2014J
        for seed in range(a.seeds):
            data = prepare_arrays(d, make_split(d, "temporal", seed, base.val_frac, base.test_frac), "all")
            if name in ("logreg", "hgb"):
                prob = tabular(name, best, data, weeks, seed, "test")
            else:
                prob = predict_proba(neural(name, best, data, weeks, seed, base), data["test"])
            _, _, al, y = data["test"]
            for r in week_metrics(prob, y, al, weeks):
                met.append(dict(model=name, seed=seed, config=str(best), **r))
            pd.DataFrame(met).to_csv(f_met, index=False)
    print("Listo.")


if __name__ == "__main__":
    main()
