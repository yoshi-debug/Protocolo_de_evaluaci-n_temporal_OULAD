# CMH-Transformer sobre OULAD: alerta temprana sin fuga temporal

Código de experimentación de la tesis (pivote desde "SAKT Modificado").
Es PyTorch modular, y la atención causal está implementada desde cero.

## Instalación

```bash
pip install -r requirements.txt
```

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
