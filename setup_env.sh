#!/usr/bin/env bash
# setup_env.sh — Crea un entorno virtual (.venv) solo para este proyecto e instala todo.
#
#   bash setup_env.sh
#
# ¿Por qué? Ubuntu/Debian protege el Python del sistema (PEP 668: "externally-managed-environment").
# Un entorno virtual es una carpeta con su propio Python y sus propias librerías: no toca el sistema.
# Se instala PyTorch SOLO-CPU (~200 MB) en lugar de la versión con CUDA (~2-3 GB), porque la
# laptop no tiene GPU NVIDIA.
set -euo pipefail
cd "$(dirname "$0")"

# 1) Elegir un intérprete: primero el python3 del sistema; si no existe, el 3.10 de pyenv.
if command -v python3 >/dev/null 2>&1; then
  PYBIN="$(command -v python3)"
elif [ -x "$HOME/.pyenv/versions/3.10.16/bin/python" ]; then
  PYBIN="$HOME/.pyenv/versions/3.10.16/bin/python"
else
  echo "No encontré python3. Instala con: sudo apt install python3 python3-venv"; exit 1
fi
echo "Usando $PYBIN ($($PYBIN --version))"

# 2) Crear el entorno (si falla, falta el paquete python3-venv)
if [ ! -d .venv ]; then
  "$PYBIN" -m venv .venv || { echo "Falta venv: sudo apt install python3-venv python3-full"; exit 1; }
fi

# 3) Instalar dependencias dentro del entorno
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt

echo
echo "Listo. Ahora ejecuta:  bash run_all.sh rapido"
