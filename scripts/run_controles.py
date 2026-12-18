"""
run_controles.py — Experimentos de control con la MISMA cohorte de prueba.
==========================================================================

La comparación "partición aleatoria vs. temporal" del experimento principal cambia a la vez
la cohorte de prueba, su tamaño y los periodos de entrenamiento. Aquí se aísla cada decisión:

E2  Mezcla de periodos.  Prueba FIJA = mitad de los estudiantes de 2014J (siempre la misma).
      brazo "temporal": entrena solo con semestres anteriores (2013B, 2013J, 2014B).
      brazo "mezclado": entrena con semestres anteriores + la otra mitad de 2014J,
                        submuestreado al MISMO tamaño que el brazo temporal.
    Lo único que cambia es si el entrenamiento contiene estudiantes del semestre de prueba.

E3  Cohorte activa.  Con las predicciones del brazo temporal, se calcula el AUC
      (a) solo sobre las matrículas activas en la semana t (protocolo de la tesis), y
      (b) sobre todas las matrículas, incluidas las ya retiradas (error frecuente).

    python scripts/run_controles.py --seeds 3 --models logreg,hgb,lstm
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
from cmh.dataset import Split, _student_level_split, load_processed, prepare_arrays  # noqa: E402
from cmh.metrics import week_metrics  # noqa: E402
from cmh.train import predict_proba, set_seed, train_model  # noqa: E402
from run_experiments import MODELS, build_model  # noqa: E402


def splits(d, seed, val_frac):
    ids, y, pres = d["meta_id_student"], d["y"], d["meta_code_presentation"]
    idx = np.arange(len(y))
    j = idx[pres == "2014J"]
    # prueba fija (misma para todas las semillas y ambos brazos)
    otra_mitad, test = _student_level_split(ids, y, j, 0.5, 777)
    pasado = idx[pres != "2014J"]
    pasado = pasado[~np.isin(ids[pasado], ids[test])]
    mezcla = np.concatenate([pasado, otra_mitad[~np.isin(ids[otra_mitad], ids[test])]])
    rng = np.random.default_rng(seed)
    # mismo tamaño: se submuestrea por estudiante hasta igualar el número de matrículas
    stu = np.unique(ids[mezcla])
    rng.shuffle(stu)
    keep, n = [], 0
    pos = {s: [] for s in stu}
    for i in mezcla:
        pos[ids[i]].append(i)
    for s in stu:
        if n >= len(pasado):
            break
        keep += pos[s]
        n += len(pos[s])
    mezcla = np.array(sorted(keep))
    out = {}
    for arm, pool in (("temporal", pasado), ("mezclado", mezcla)):
        tr, va = _student_level_split(ids, y, pool, val_frac, seed + 1000)
        out[arm] = Split(tr, va, test)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/oulad_weekly.npz")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--models", default="logreg,hgb,lstm")
    ap.add_argument("--out", default="results_extra/controles")
    a = ap.parse_args()
    cfg = ExperimentConfig()
    tcfg = replace(cfg.train, num_threads=int(os.environ.get("CMH_THREADS", "0")))
    d = load_processed(a.data)
    T = d["X_dyn"].shape[1]
    weeks = [4, 8, 12]
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for seed in range(a.seed_start, a.seed_start + a.seeds):
        for arm, sp in splits(d, seed, cfg.val_frac / (1 - cfg.test_frac)).items():
            data = prepare_arrays(d, sp, "all")
            n_2014j = int(np.isin(sp.train, np.where(d["meta_code_presentation"] == "2014J")[0]).sum())
            print(f"s{seed} {arm}: train={len(sp.train)} (de 2014J: {n_2014j}) test={len(sp.test)}", flush=True)
            for name in a.models.split(","):
                spec = MODELS[name]
                t0 = time.time()
                if spec["kind"] in ("logreg", "hgb"):
                    prob = fit_predict_tabular(spec["kind"], data, weeks, seed)
                else:
                    set_seed(seed)
                    model = build_model(spec, data["train"][0].shape[2], data["train"][1].shape[1], T, cfg.model)
                    model, _ = train_model(model, data, replace(tcfg, loss_mode=spec["loss"]), weeks, seed, verbose=False)
                    prob = predict_proba(model, data["test"])
                _, _, al, y = data["test"]
                for r in week_metrics(prob, y, al, weeks):                       # cohorte activa
                    rows.append(dict(exp="E2", arm=arm, eval="activa", model=name, seed=seed, **r))
                if arm == "temporal":                                            # E3: evaluar a todos
                    todos = np.ones_like(al)
                    for r in week_metrics(prob, y, todos, weeks):
                        rows.append(dict(exp="E3", arm=arm, eval="todos", model=name, seed=seed, **r))
                print(f"   {name}: {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(os.path.join(a.out, "controles.csv"), index=False)
    print("Listo.")


if __name__ == "__main__":
    main()
