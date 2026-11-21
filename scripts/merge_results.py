"""
merge_results.py — Une las ablaciones (corridas aparte) al experimento principal.

    python scripts/merge_results.py --main results/temporal --extra results_ablation/temporal
Las corridas de la propuesta del archivo extra se descartan: ya están en el principal.
"""
import argparse
import glob
import os
import shutil

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--main", required=True)
ap.add_argument("--extra", required=True)
ap.add_argument("--skip", default="cmh_transformer")
a = ap.parse_args()
m = pd.read_csv(os.path.join(a.main, "metrics.csv"))
x = pd.read_csv(os.path.join(a.extra, "metrics.csv"))
x = x[(x.model != a.skip) & ~x.model.isin(m.model.unique())]
pd.concat([m, x]).to_csv(os.path.join(a.main, "metrics.csv"), index=False)
for f in glob.glob(os.path.join(a.extra, "preds", "*.npz")):
    if not os.path.basename(f).startswith(a.skip + "_s"):
        shutil.copy(f, os.path.join(a.main, "preds"))
print(f"Unidos {x.model.nunique()} modelos de {a.extra} en {a.main}")
