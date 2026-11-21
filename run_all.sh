#!/usr/bin/env bash
# run_all.sh — Corre todo el plan experimental de la tesis y genera el panel HTML.
#
#   bash run_all.sh            # completo: 10 semillas (~5-7 h en una laptop sin GPU)
#   bash run_all.sh rapido     # primera mirada: 3 semillas, 15 épocas (~45-60 min)
#
# Requisito: los 7 CSV de OULAD en data/raw/
set -euo pipefail
cd "$(dirname "$0")"

# Usa el Python del entorno virtual del proyecto (lo crea setup_env.sh).
if [ -x .venv/bin/python ]; then PY=.venv/bin/python
elif command -v python3 >/dev/null 2>&1; then PY=python3
else echo "Primero ejecuta: bash setup_env.sh"; exit 1; fi
"$PY" -c "import torch, sklearn, pandas, scipy, matplotlib" 2>/dev/null || {
  echo "Faltan librerías en $PY. Ejecuta primero: bash setup_env.sh"; exit 1; }
echo "Python: $PY"

MODO="${1:-completo}"
if [ "$MODO" = "rapido" ]; then EXTRA="--seeds 3 --epochs 15 --quiet"; else EXTRA="--quiet"; fi
MAIN="cmh_transformer,sakt_mod_replica,transformer_last,lstm,gru,logreg,hgb"
ABL="cmh_transformer,cmh_no_week_emb,cmh_no_static,cmh_clicks_only"

echo "== 0/5 Tests de tensores ==";               "$PY" -m pytest -q
if [ ! -f data/processed/oulad_weekly.npz ]; then
  echo "== 1/5 Preprocesamiento ==";              "$PY" scripts/preprocess_oulad.py --raw data/raw
fi
echo "== 2/5 Experimento principal (temporal) =="; time "$PY" scripts/run_experiments.py --split temporal --models "$MAIN" $EXTRA
echo "== 3/5 Ablaciones (temporal) ==";           time "$PY" scripts/run_experiments.py --split temporal --models "$ABL" --out results_ablation $EXTRA
echo "== 4/5 Partición aleatoria (PI4) ==";        time "$PY" scripts/run_experiments.py --split random --models cmh_transformer,sakt_mod_replica,lstm,logreg $EXTRA
# Las ablaciones se guardan aparte para no mezclar semillas; se unen aquí al temporal.
"$PY" scripts/merge_results.py --main results/temporal --extra results_ablation/temporal
echo "== 5/5 Panel de estadísticas ==";            "$PY" scripts/report.py --results results
echo "Abre results/reporte.html en el navegador."
