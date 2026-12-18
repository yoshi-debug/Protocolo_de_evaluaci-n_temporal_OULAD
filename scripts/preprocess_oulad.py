"""
Uso:
    python scripts/preprocess_oulad.py --raw data/raw --out data/processed/oulad_weekly.npz --weeks 32

Descarga OULAD (CC-BY 4.0) desde https://analyse.kmi.open.ac.uk/open-dataset
y descomprime los CSV en data/raw/.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cmh.config import DataConfig  # noqa: E402
from cmh.preprocess import build_dataset, save_dataset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/raw")
ap.add_argument("--out", default="data/processed/oulad_weekly.npz")
ap.add_argument("--weeks", type=int, default=32)
ap.add_argument("--score-lag-days", type=int, default=14)
ap.add_argument("--score-anchor", default="entrega", choices=["entrega", "limite"])
ap.add_argument("--no-scores", action="store_true", help="no usar notas (protocolo más estricto)")
ap.add_argument("--no-module-onehot", action="store_true")
a = ap.parse_args()

cfg = DataConfig(raw_dir=a.raw, out_path=a.out, n_weeks=a.weeks, score_lag_days=a.score_lag_days, score_anchor=a.score_anchor,
                 use_scores=not a.no_scores, include_module_onehot=not a.no_module_onehot)
save_dataset(build_dataset(cfg), cfg.out_path)
