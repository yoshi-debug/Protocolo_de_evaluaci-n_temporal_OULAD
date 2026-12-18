"""
reevaluar_mascara.py — Efecto de la corrección de la cohorte activa (control D2) en los
resultados ya calculados.
=========================================================================================

Hasta la versión v4 de la tesis, la máscara `alive` solo comprobaba la fecha de RETIRO.
La auditoría detectó 90 pares matrícula–semana (de 107 946 en las semanas 2, 4, 8 y 12)
de estudiantes que todavía no se habían matriculado. La máscara corregida exige además

        r_n < 7(w+1)      (fecha de matrícula anterior al cierre de la semana w).

Este script toma TODAS las predicciones guardadas (`*/preds/*.npz`, que incluyen
`test_idx` y la máscara usada) y recalcula el ROC-AUC de cada semana con la máscara
corregida, sin reentrenar. Así se mide el efecto de la corrección en la EVALUACIÓN de
cada experimento. (El efecto en el ENTRENAMIENTO se mide reentrenando la comparación
principal: ver results_mascara_*).

Uso:
    python scripts/reevaluar_mascara.py --raw data/raw --out results_mascara/reevaluacion.csv

Salida: una fila por (experimento, modelo, semilla, semana) con el AUC original, el AUC
con la máscara corregida, la diferencia y el número de pares excluidos.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KEY = ["code_module", "code_presentation", "id_student"]
WEEKS = [2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32]


def fechas_matricula_v4(raw):
    """Fecha de matrícula alineada con el índice de los .npz de la v4 (N = 29 196).

    Reproduce el filtro de la v4: se conservaban las matrículas con al menos una semana
    sin retiro (retiro ausente o >= día 7), en el orden de studentInfo ⋈ studentRegistration.
    """
    info = pd.read_csv(os.path.join(raw, "studentInfo.csv"))
    reg = pd.read_csv(os.path.join(raw, "studentRegistration.csv"))
    enr = info.merge(reg, on=KEY, how="left")
    u = enr["date_unregistration"].to_numpy(float)
    keep = np.isnan(u) | (u >= 7)
    enr = enr.loc[keep].reset_index(drop=True)
    return enr["date_registration"].to_numpy(float), enr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="results_mascara/reevaluacion.csv")
    ap.add_argument("--ref", default="data/processed/meta_v4.npz",
                    help="npz de la v4, solo para verificar el alineamiento de índices")
    a = ap.parse_args()

    r, enr = fechas_matricula_v4(a.raw)
    if os.path.exists(a.ref):                                # comprobación de alineamiento
        old = np.load(a.ref, allow_pickle=True)
        assert len(old["y"]) == len(enr)
        assert (old["meta_id_student"] == enr["id_student"].to_numpy()).all()
    r = np.where(np.isnan(r), -np.inf, r)
    week_end = 7.0 * (np.arange(32) + 1)
    registrado = r[:, None] < week_end[None, :]              # [N, 32]

    filas = []
    for f in sorted(glob.glob("results*/**/preds/*.npz", recursive=True)):
        if "results_mascara" in f:
            continue
        z = np.load(f)
        if "test_idx" not in z.files:
            continue
        idx, prob, y, al = z["test_idx"], z["prob"], z["y"], z["alive"].astype(bool)
        if idx.max() >= len(r) or prob.shape[1] != 32:
            continue
        al_new = al & registrado[idx]
        exp = os.path.dirname(os.path.dirname(f))
        modelo_semilla = os.path.basename(f)[:-4]
        for w in WEEKS:
            m0, m1 = al[:, w - 1], al_new[:, w - 1]
            if m0.sum() == 0 or len(np.unique(y[m0])) < 2:
                continue
            a0 = roc_auc_score(y[m0], prob[m0, w - 1])
            a1 = roc_auc_score(y[m1], prob[m1, w - 1])
            filas.append(dict(experimento=exp, archivo=modelo_semilla, semana=w,
                              n_original=int(m0.sum()), excluidos=int(m0.sum() - m1.sum()),
                              auc_original=a0, auc_corregida=a1, diferencia=a1 - a0))
    df = pd.DataFrame(filas)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} filas en {a.out}")
    df["absdif"] = df["diferencia"].abs()
    res = df.groupby("experimento").agg(predicciones=("archivo", "nunique"),
                                        pares_excluidos_max=("excluidos", "max"),
                                        dif_abs_max=("absdif", "max"))
    print(res.to_string())
    print("Máxima |diferencia| global:", df["absdif"].max())
    p = df[df.semana.isin([4, 8, 12])]
    print("Máxima |diferencia| en semanas 4, 8 y 12:", p["absdif"].max())


if __name__ == "__main__":
    main()
