#!/usr/bin/env bash
# generar_tablas_figuras.sh — Regenera TODAS las tablas y figuras de la tesis a partir de los
# resultados guardados (results*/), sin reentrenar ningún modelo.
#
#   bash scripts/generar_tablas_figuras.sh            # escribe en tesis/latex
#   bash scripts/generar_tablas_figuras.sh otra/ruta  # o en otra copia del código LaTeX
#
# Requisitos: los resultados de results*/ (incluidas las predicciones de results_fuga, que se
# guardan aparte en results_fuga_preds.zip: descomprimir en la raíz antes de ejecutar).
# El orden importa: algunas tablas se escriben dos veces y la última versión es la de la tesis.
set -euo pipefail
cd "$(dirname "$0")/.."
TES="${1:-tesis/latex}"
if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
else PY=python3; fi

if [ ! -d results_fuga/P0/base/temporal/preds ]; then
  echo "Faltan las predicciones de results_fuga: ejecuta  unzip results_fuga_preds.zip" >&2
  exit 1
fi

$PY scripts/tablas_obs3.py "$TES"            # protocolos, supervisión, HPO, costo, ablación, anual...
$PY scripts/analisis_obs4.py "$TES"          # fuga P0–P3, notas, cohorte, mezcla, crono, familias
$PY scripts/rangos_mascara.py "$TES"         # orden de modelos (tab_rangos, fig_rangos_*)
$PY scripts/tablas_mascara.py "$TES"         # corrección de la cohorte, bootstrap por estudiante, auditoría
$PY scripts/tablas_principal_v5.py "$TES"    # comparación principal: tab_principal, tab_prauc, tab_brier...
$PY scripts/figura_roc_pr.py "$TES/figuras/fig_roc_pr.pdf"
RAIZ="$PWD"; PYABS="$(command -v "$PY" 2>/dev/null || echo "$RAIZ/$PY")"
( cd "$TES" && "$PYABS" "$RAIZ/scripts/agregar_separadores.py" )   # líneas entre filas
echo "Tablas y figuras regeneradas en $TES"
