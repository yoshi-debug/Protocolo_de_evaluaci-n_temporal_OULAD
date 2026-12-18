#!/usr/bin/env bash
# subir_a_github.sh — Registra la versión final de la tesis y la sube al repositorio del protocolo.
#
#   bash subir_a_github.sh
#
# Qué hace:
#   1. Vuelve a indexar todo respetando .gitignore: deja de seguir .venv, __pycache__, aprende/,
#      los PDF y zip de tesis/ y la carátula firmada (los archivos NO se borran de tu computadora).
#   2. Crea un commit con todos los cambios y mueve la etiqueta tesis-v6 (la que cita la tesis).
#   3. Añade el repositorio como remoto "protocolo" y sube la rama main y la etiqueta.
#   4. Si tienes la CLI de GitHub (gh) con sesión iniciada, publica results_fuga_preds.zip como
#      archivo de la release tesis-v6 (es demasiado grande para git).
# El remoto "origin" (Transformer-Causal-Multihorizonte) no se toca.
set -euo pipefail
cd "$(dirname "$0")"
REMOTO=https://github.com/yoshi-debug/Protocolo_de_evaluaci-n_temporal_OULAD.git

git rm -r -q --cached .            # vuelve a indexar respetando .gitignore (no borra archivos)
git add -A
git commit -m "Versión final de la tesis (tesis-v6): reproducibilidad de tablas y figuras

- Comparación principal con la cohorte corregida, bootstrap por estudiante y 21 pruebas
- scripts/generar_tablas_figuras.sh regenera las 24 tablas y 16 figuras de la tesis desde results*/
  (idénticas a las de la tesis); rutas de los scripts corregidas (results, data/raw, tesis/latex)
- data/processed/meta_v4.npz alinea las predicciones de los experimentos con la versión anterior
- Predicciones de results_anual*, results_leap; código LaTeX de la tesis en tesis/latex
- .gitignore: aprende/, versiones de la tesis y carátula firmada fuera del repositorio

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_011qXcT6iDaZGvUizmcYLa3H" || echo "(no había cambios nuevos que registrar)"
git tag -f -a tesis-v6 -m "Versión final de la tesis: código, resultados y generación de tablas y figuras"

git remote get-url protocolo >/dev/null 2>&1 || git remote add protocolo "$REMOTO"
git push -u protocolo main
git push -f protocolo tesis-v6

if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
  gh release view tesis-v6 -R yoshi-debug/Protocolo_de_evaluaci-n_temporal_OULAD >/dev/null 2>&1 || \
    gh release create tesis-v6 -R yoshi-debug/Protocolo_de_evaluaci-n_temporal_OULAD --title "Versión final de la tesis" \
      --notes "Predicciones del experimento de fuga (descomprimir en la raíz del repositorio)."
  gh release upload tesis-v6 results_fuga_preds.zip -R yoshi-debug/Protocolo_de_evaluaci-n_temporal_OULAD --clobber
else
  echo "Aviso: sin la CLI 'gh' no se subió results_fuga_preds.zip. Súbelo a mano como archivo de la"
  echo "release tesis-v6 en GitHub (Releases → Draft a new release → etiqueta tesis-v6)."
fi

echo "Archivos de aprende/ en el repositorio: $(git ls-files aprende | wc -l) (debe ser 0)"
echo "Listo: $REMOTO"
