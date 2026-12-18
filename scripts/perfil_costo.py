"""
perfil_costo.py — Costo computacional de cada modelo (observación del revisor).
===============================================================================

Para cada modelo mide, con la partición temporal (semilla 0):
  * número de parámetros entrenables (redes) o de coeficientes / nodos (tabulares);
  * memoria máxima del proceso (RSS) durante 1 época de entrenamiento + inferencia;
  * tiempo de inferencia sobre toda la cohorte de prueba de 2014J (mediana de 5 repeticiones),
    y su equivalente por matrícula.
Cada modelo se mide en un proceso aparte para que la memoria de uno no contamine al otro.

    python scripts/perfil_costo.py            # todos los modelos
"""
import json
import os
import resource
import subprocess
import sys
import time
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODELOS = ["cmh_transformer", "sakt_mod_replica", "lstm", "gru", "logreg", "hgb"]


def medir(nombre):
    import torch
    from cmh.baselines import _make, cutoff_features
    from cmh.config import ExperimentConfig
    from cmh.dataset import load_processed, make_split, prepare_arrays
    from cmh.train import predict_proba, train_model
    from run_experiments import MODELS, build_model

    torch.set_num_threads(1)
    cfg = ExperimentConfig()
    d = load_processed("data/processed/oulad_weekly.npz")
    T = d["X_dyn"].shape[1]
    sp = make_split(d, "temporal", 0, cfg.val_frac, cfg.test_frac)
    spec = MODELS[nombre]
    data = prepare_arrays(d, sp, spec["fs"])
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # MB (datos cargados)
    res = dict(modelo=nombre, n_test=len(sp.test))
    weeks = list(cfg.eval_weeks)
    if spec["kind"] in ("logreg", "hgb"):
        Xd_tr, Xs_tr, al_tr, y_tr = data["train"]
        Xd_te, Xs_te, _, _ = data["test"]
        clfs, npar = {}, 0
        for w in weeks:
            t = w - 1
            m = al_tr[:, t]
            clf = _make(spec["kind"], 0)
            clf.fit(cutoff_features(Xd_tr[m], Xs_tr[m], t), y_tr[m].astype(int))
            clfs[t] = clf
            if spec["kind"] == "logreg":
                npar += clf.coef_.size + clf.intercept_.size
            else:
                npar += sum(p.nodes.shape[0] for pred in clf._predictors for p in pred)
        res["parametros"] = int(npar)
        res["nota_parametros"] = "coeficientes" if spec["kind"] == "logreg" else "nodos de árboles"
        tiempos = []
        for _ in range(5):
            t0 = time.perf_counter()
            for t, clf in clfs.items():
                clf.predict_proba(cutoff_features(Xd_te, Xs_te, t))
            tiempos.append(time.perf_counter() - t0)
    else:
        model = build_model(spec, data["train"][0].shape[2], data["train"][1].shape[1], T, cfg.model)
        res["parametros"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        res["nota_parametros"] = "pesos entrenables"
        tcfg = replace(cfg.train, epochs=1, loss_mode=spec["loss"], num_threads=1)
        model, _ = train_model(model, data, tcfg, weeks, 0, verbose=False)
        tiempos = []
        with torch.no_grad():
            for _ in range(5):
                t0 = time.perf_counter()
                predict_proba(model, data["test"])
                tiempos.append(time.perf_counter() - t0)
    res["inferencia_s"] = float(np.median(tiempos))
    res["inferencia_ms_por_matricula"] = 1000 * res["inferencia_s"] / len(sp.test)
    res["rss_datos_mb"] = rss0
    res["rss_max_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    res["rss_modelo_mb"] = res["rss_max_mb"] - rss0
    print(json.dumps(res))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        medir(sys.argv[1])
    else:
        filas = []
        for m in MODELOS:
            out = subprocess.run([sys.executable, __file__, m], capture_output=True, text=True)
            linea = [l for l in out.stdout.splitlines() if l.startswith("{")]
            if not linea:
                print(out.stderr[-2000:])
                continue
            filas.append(json.loads(linea[-1]))
            print(filas[-1], flush=True)
        os.makedirs("results_extra", exist_ok=True)
        import pandas as pd
        pd.DataFrame(filas).to_csv("results_extra/perfil_costo.csv", index=False)
