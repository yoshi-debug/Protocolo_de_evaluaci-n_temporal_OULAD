# Protocolo de evaluación temporal para la predicción temprana del riesgo en OULAD

Código de la tesis "Protocolo de evaluación temporal para la predicción temprana del riesgo académico en OULAD: control de fuga de información y validación en un semestre posterior". El protocolo es el aporte principal; el CMH-Transformer (Transformer causal estándar adaptado a la secuencia semanal) es uno de los cinco modelos evaluados.

Código de experimentación de la tesis (pivote desde "SAKT Modificado").
Es PyTorch modular, y la atención causal está implementada desde cero.

Repositorio: https://github.com/yoshi-debug/Protocolo_de_evaluaci-n_temporal_OULAD
Versión de la tesis: etiqueta `tesis-v6`.

## Reproducir la tesis (versión final)

Hay dos niveles. El segundo no reentrena nada y tarda unos 2 minutos.

**1. Desde cero (reentrena todo, varias horas en CPU).** Instala el entorno, descarga OULAD en `data/raw/`
y sigue los comandos del Anexo B de la tesis (o las secciones 1, 2, 2b y 2c de este README).

**2. Tablas y figuras desde los resultados guardados.**

```bash
unzip -n results_fuga_preds.zip           # predicciones del experimento de fuga (no van en git: > 50 MB)
bash scripts/generar_tablas_figuras.sh    # escribe las 24 tablas y 16 figuras en tesis/latex
cd tesis/latex && latexmk -pdf main.tex   # compila la tesis (o: pdflatex, bibtex, pdflatex ×3)
```

Con los resultados de este repositorio, las 24 tablas generadas son idénticas a las de la tesis,
las 16 figuras coinciden píxel a píxel y el texto del PDF compilado es idéntico al de la versión
entregada. `results_fuga_preds.zip` se publica aparte (por ejemplo, como archivo de la *release*
`tesis-v6` en GitHub).

| Script | Lee | Escribe en `tesis/latex` |
|---|---|---|
| `tablas_obs3.py` | `results/`, `results_extra/`, `results_hpo/`, `results_anual*/`, `results_leap/`, `results_lim/`, `results_rnnlast_*/` | protocolos, supervisión, HPO, costo, optimismo, anual, ablación; figuras de literatura, protocolos y supervisión |
| `analisis_obs4.py` | `results_fuga/` (con predicciones), `results_retraso*/`, `results_extra/`, `results_crono/`, `results_familias/`, `results_auditoria/` | fuga P0–P3, notas, cohorte, mezcla, crono, familias |
| `rangos_mascara.py` | `results/temporal`, `results_v5/temporal` | `tab_rangos`, `fig_rangos_*` |
| `tablas_mascara.py` | `results_mascara/`, `results_v5/`, `results_auditoria/` | `tab_mascara`, `tab_boot_estudiante`, `tab_auditoria` |
| `tablas_principal_v5.py` | `results_v5/temporal` | `tab_principal`, `tab_prauc`, `tab_brier`, `tab_significancia`; `fig_auc_principal`, `fig_calibracion_w8`, `fig_cohorte` |
| `figura_roc_pr.py` | `results_v5/temporal/preds` | `fig_roc_pr` |
| `agregar_separadores.py` | las tablas | líneas entre filas |

Qué resultado corresponde a cada experimento:

| Carpeta | Experimento |
|---|---|
| `results_v5/temporal` | **Comparación principal** (máscara corregida, 10 semillas; copia de `results_mascara_s0` y `_s5`) |
| `results/temporal` | Comparación con la máscara anterior, ablaciones del CMH y prototipo SAKT |
| `results/random` | Partición aleatoria |
| `results_fuga/P0..P3` | Fuga de actividad, de evaluaciones y de ambas (P0 = protocolo) |
| `results_retraso*`, `results_extra/e1_*` | Disponibilidad de las notas (0, 7, 14, 21 días, desde la fecha límite, sin notas) |
| `results_extra/controles*` | Mezcla de periodos (E2) y cohorte evaluada (E3) |
| `results_crono` | Validación cronológica estricta (2014B y 2014J sin CCC) |
| `results_familias` | Familias de variables en los cinco modelos |
| `results_rnnlast_*` | Supervisión en el último paso (LSTM y GRU) |
| `results_anual*`, `results_leap`, `results_lim` | Protocolos publicados (Wu et al., LEAP, Lim) |
| `results_hpo`, `results_extra/perfil_costo.csv` | Búsqueda de hiperparámetros y costo |
| `results_auditoria`, `results_mascara` | Auditoría y corrección de la cohorte |

**Dos versiones del preprocesamiento.** La comparación principal usa `data/processed/oulad_weekly.npz`
(29 195 matrículas, máscara corregida). Los experimentos marcados como *anterior* en la tesis se
ejecutaron con la versión previa (29 196 matrículas); sus predicciones guardan índices de esa versión.
`data/processed/meta_v4.npz` conserva los metadatos de esa versión (módulo, presentación, estudiante y
etiqueta) para que `analisis_obs4.py`, `bootstrap_estudiante.py` y `reevaluar_mascara.py` puedan
alinear esos índices.

## Instalación

```bash
bash setup_env.sh          # entorno virtual .venv con las versiones exactas de requirements.txt
.venv/bin/python -m pytest -q   # 21 pruebas automáticas
```

## Cambios de la versión tesis-v6

- La comparación principal usa la máscara corregida: `results_v5/temporal` (copia de
  `results_mascara_s0` y `results_mascara_s5`, 10 semillas). Tablas y figuras:
  `python scripts/analyze.py --dir results_v5/temporal` y `python scripts/tablas_principal_v5.py <tesis>`.
- Orden de los modelos con el bloque de la máscara: `python scripts/rangos_mascara.py <tesis>`.
- Separadores entre todas las filas de las tablas: `python scripts/agregar_separadores.py` (en la carpeta de la tesis).

## Cambios de la versión tesis-v5 (observaciones de los asesores)

- **Cohorte activa corregida (control D2).** `cmh/features.py::alive_mask` ahora exige que la
  matrícula ya exista al cierre de la semana (`r_n < 7t`) además de que no se haya retirado.
  Antes solo se comprobaba el retiro y 90 de 107 946 pares matrícula–semana (cortes 2, 4, 8, 12)
  se trataban como activos antes de la matrícula. Quedan 29 195 matrículas (antes 29 196).
  La pérdida de último paso (`cmh/losses.py`) usa ahora la última semana activa aunque el bloque
  no empiece en la semana 1. Tres pruebas nuevas en `tests/` (21 en total), incluida una que verifica que las semanas inactivas no transmiten información.
- **Efecto de la corrección.** `scripts/reevaluar_mascara.py` reevalúa todas las predicciones
  guardadas con la máscara corregida; `results_mascara_s0` y `results_mascara_s5` contienen la
  comparación principal reentrenada (5 modelos, 10 semillas) con la máscara corregida.
- **Bootstrap agrupado por estudiante.** `scripts/bootstrap_estudiante.py` repite las
  comparaciones remuestreando estudiantes (con todas sus matrículas) en lugar de matrículas.
- `scripts/tablas_mascara.py` genera las tablas de la tesis de estos dos análisis.
- Auditoría repetida con la máscara corregida (`results_auditoria/`).

## 1. Datos

Descarga OULAD (CC-BY 4.0) desde https://analyse.kmi.open.ac.uk/open-dataset y
descomprime los 7 CSV en `data/raw/`.

```bash
python scripts/preprocess_oulad.py --raw data/raw --out data/processed/oulad_weekly.npz --weeks 32
# protocolo más estricto (sin notas):  --no-scores
# para leave-one-module-out:           --no-module-onehot
```

## 2. Experimentos

```bash
# Principal: validación temporal (train 2013B/2013J/2014B -> test 2014J), 10 semillas
python scripts/run_experiments.py --split temporal \
  --models cmh_transformer,transformer_last,sakt_mod_replica,lstm,gru,logreg,hgb

# Ablaciones de la propuesta
python scripts/run_experiments.py --split temporal \
  --models cmh_transformer,cmh_no_week_emb,cmh_no_static,cmh_clicks_only

# Partición aleatoria (para medir cuánto infla los resultados) y transferencia entre módulos
python scripts/run_experiments.py --split random --models cmh_transformer,lstm,logreg
python scripts/run_experiments.py --split module --test-module GGG --models cmh_transformer,logreg
```

## 2b. Experimentos de la versión final (observaciones del revisor)

```bash
# Supervisión en el último paso también para LSTM y GRU (¿arquitectura o entrenamiento?)
python scripts/run_experiments.py --split temporal --models lstm_last,gru_last

# Sensibilidad al retraso de las notas (0, 7, 14, 21 días; o contado desde la fecha límite)
python scripts/preprocess_oulad.py --raw data/raw --score-lag-days 0  --out data/processed/oulad_lag0_entrega.npz
python scripts/preprocess_oulad.py --raw data/raw --score-lag-days 14 --score-anchor limite --out data/processed/oulad_lag14_limite.npz
python scripts/run_experiments.py --data data/processed/oulad_lag0_entrega.npz --split temporal --models logreg,hgb,lstm,cmh_transformer --seeds 3 --out results_retraso/lag0_entrega

# E2 (mezcla de periodos) y E3 (cohorte evaluada), 10 semillas
python scripts/run_controles.py --seeds 10 --models logreg,hgb,lstm

# Protocolos publicados reproducidos en el mismo pipeline
python scripts/run_experiments.py --split anual --models logreg,hgb,lstm,gru,cmh_transformer          # 2013 -> 2014 (Wu et al.; Lê et al.)
python scripts/run_experiments.py --data data/processed/oulad_lag0_entrega.npz --split random --models logreg,hgb   # tipo LEAP
python scripts/preprocess_oulad.py --raw data/raw --no-module-onehot --no-scores --out data/processed/oulad_nomod_sinnotas.npz
python scripts/run_experiments.py --data data/processed/oulad_nomod_sinnotas.npz --split module --test-module AAA --models logreg,hgb  # tipo Lim

# Búsqueda de hiperparámetros (igual para todos; selección por AUC de validación) y costo computacional
python scripts/run_hpo.py --models logreg,hgb,lstm,gru,cmh_transformer --seeds 3
python scripts/perfil_costo.py

# Tablas y figuras de la tesis
python scripts/tablas_obs3.py <carpeta_de_la_tesis>
```

## 2c. Experimentos sobre el protocolo (versión que atiende las 10 observaciones del asesor)

```bash
# Experimento factorial de fuga P0–P3 (mismas variables y dimensión; agregados calculados con todo el curso)
python scripts/build_fuga.py --raw data/raw --out-dir data/processed        # crea fuga_P0..P3.npz (P0 = oulad_weekly.npz)
for c in P0 P1 P2 P3; do
  python scripts/run_experiments.py --data data/processed/fuga_$c.npz --split temporal \
    --models logreg,hgb,lstm,gru,cmh_transformer --seeds 5 --out results_fuga/$c/base
done
# (en los resultados guardados, el CMH se corrió aparte con --out results_fuga/$c/cmh)

# Validación cronológica estricta (solo presentaciones terminadas antes de la prueba)
python scripts/run_experiments.py --split crono:2014B:2013B       --models logreg,hgb,lstm,gru,cmh_transformer --seeds 5 --out results_crono
python scripts/run_experiments.py --split crono:2014J:2013B+2013J --models logreg,hgb,lstm,gru,cmh_transformer --seeds 5 --out results_crono

# Familias de variables en los cinco modelos: <modelo>__<act|act_ent|all>__<est|noest>
python scripts/run_experiments.py --split temporal --models logreg__act__est,hgb__act__noest,... --seeds 3 --out results_familias/base

# Auditoría del procesamiento completo sobre los CSV reales (tabla regla/prueba/casos/incumplimientos)
python scripts/auditoria.py --raw data/raw --out results_auditoria

# Tablas y figuras: fuga, ablaciones (notas, cohorte, mezcla), orden de modelos, periodos, familias, auditoría
python scripts/analisis_obs4.py <carpeta_de_la_tesis>
```

En los resultados que acompañan este repositorio, `results_fuga/` guarda las cuatro condiciones en dos
subcarpetas (`cmh/` y `base/`) porque se corrieron en paralelo; `analisis_obs4.py` lee ambas.

## 3. Análisis

```bash
python scripts/analyze.py --dir results/temporal --ref cmh_transformer --weeks 4,8,12
```

Genera `summary.md`, `significance.csv` (bootstrap pareado + Wilcoxon por semilla,
con corrección de Holm) y las figuras AUC(t), PR-AUC(t) y de calibración.

## 3b. Panel de estadísticas (propuesta vs. base y todos los modelos)

```bash
python scripts/report.py --results results     # -> results/reporte.html (doble clic para abrir)
```

El panel incluye: propuesta vs. réplica de SAKT Modificado (Δ AUC, IC 95 %, p de Holm), ranking de
todos los modelos por semana, PR-AUC/Brier/ECE, ablaciones, costo de entrenamiento, optimismo de la
partición aleatoria frente a la temporal y todas las figuras.

## Todo de una vez

```bash
bash run_all.sh rapido     # 3 semillas, 15 épocas: primera mirada (~1 h en laptop sin GPU)
bash run_all.sh            # plan completo de la tesis, 10 semillas (~5-7 h; déjalo de noche)
```

Tiempos medidos: una época del Transformer con 22 800 matrículas de entrenamiento tarda unos 14 s con 2 hilos de CPU
(LSTM unos 2.5 s). Con los 6 núcleos de un Ryzen 5 se espera de 2 a 3 veces menos.

## 4. Verificar la matemática de los tensores

```bash
pytest -q
```

Los tests comprueban estas propiedades:

- causalidad: cambiar el futuro no cambia las predicciones pasadas (Transformer, LSTM y GRU);
- cada fila de atención suma 1 y la parte del futuro vale 0;
- la "suma de embeddings" del borrador es igual a `Linear(3→D)` sobre los canales concatenados;
- la pérdida ignora las semanas posteriores al retiro;
- la característica de intensidad relativa es causal (y su versión con fuga no lo es);
- la máscara `alive` siempre es un prefijo.

## Prueba de humo con datos sintéticos

```bash
python scripts/make_synthetic_oulad.py --out data/synthetic --n 500
python scripts/preprocess_oulad.py --raw data/synthetic --out data/processed/synth.npz
python scripts/run_experiments.py --data data/processed/synth.npz --seeds 6 --epochs 6 --quiet
```

> Los números que salen con datos sintéticos **no son resultados**. Solo sirven
> para comprobar que el pipeline corre sin errores.

## Estructura

| Archivo | Rol |
|---|---|
| `cmh/config.py` | Todas las decisiones experimentales |
| `cmh/features.py` | Características causales (racha de inactividad, intensidad relativa, máscara alive) |
| `cmh/preprocess.py` | CSV de OULAD → tensores semanales |
| `cmh/dataset.py` | Particiones student-disjoint (random/temporal/module) y normalización solo con train |
| `cmh/models/attention.py` | Atención multi-cabeza causal desde cero |
| `cmh/models/transformer.py` | CMH-Transformer (una predicción por semana) |
| `cmh/models/recurrent.py` | LSTM/GRU unidireccionales |
| `cmh/losses.py` | BCE enmascarada multi-horizonte / último paso |
| `cmh/baselines.py` | Regresión logística y gradient boosting por corte |
| `cmh/metrics.py` | AUC, PR-AUC, Brier y ECE por semana sobre la cohorte aún matriculada |
| `cmh/stats.py` | IC 95 %, Wilcoxon, bootstrap pareado, Holm |
