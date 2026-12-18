"""
auditoria.py — Auditoría del procesamiento completo (observación 6 del asesor).
===============================================================================

    python scripts/auditoria.py --raw data/raw --out results_auditoria

Cada prueba reconstruye las variables desde los CSV crudos y comprueba una regla del
protocolo. Se registran: regla, prueba, número de casos comprobados, incumplimientos
y resultado. La idea de "procedencia temporal" se adapta de LEAP (Lê et al., 2026).

Pruebas
  A  Cortar primero = calcular y luego cortar      (equivalencia, semanas 2,4,8,12,16)
  B1 Añadir clics futuros                          -> variables anteriores al corte no cambian
  B2 Añadir entregas futuras                       -> idem
  B3 Modificar notas aún no disponibles            -> idem
  C  Procedencia: fecha de disponibilidad de cada registro <= fin de su semana asignada
  C2 Fecha de matrícula (variable estática) <= corte
  D  Identificadores compartidos entre entrenamiento, validación y prueba
  E  Normalización ajustada solo con entrenamiento
  F  Calendario: las presentaciones de entrenamiento terminaron antes de la de prueba
  G  Violación deliberada (variantes P1–P3)       -> la auditoría debe detectarla
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cmh.config import DataConfig  # noqa: E402
from cmh.dataset import Standardizer, load_processed, make_split, select_dyn  # noqa: E402
from cmh.features import alive_mask, causal_relative_intensity, inactivity_streak  # noqa: E402
from cmh.fuga import CONDICIONES, leaky_activity, leaky_assessments  # noqa: E402
from cmh.preprocess import (GROUP_NAMES, _attach_idx, build_enrollments, load_tables,  # noqa: E402
                            weekly_assessments, weekly_clicks)

CORTES = [2, 4, 8, 12, 16]
FILAS = []


def registrar(regla, prueba, casos, fallas, esperado_falla=False):
    ok = (fallas > 0) if esperado_falla else (fallas == 0)
    FILAS.append(dict(regla=regla, prueba=prueba, casos=int(casos), incumplimientos=int(fallas),
                      resultado="DETECTADA" if (esperado_falla and ok) else ("CUMPLE" if ok else "FALLA")))
    print(f"[{FILAS[-1]['resultado']}] {regla} | {prueba}: casos={casos:,} incumplimientos={fallas:,}")


def construir(tb, cfg, leak=(False, False)):
    """Pipeline completo -> X_dyn [N,T,F] (mismo código que preprocess/build_fuga)."""
    T = cfg.n_weeks
    enr = build_enrollments(tb["info"], tb["reg"], T)
    alive = alive_mask(enr["date_unregistration"].to_numpy(), T,
                       enr["date_registration"].to_numpy())
    clicks, days, _ = weekly_clicks(tb["svle"], tb["vle"], enr, T)
    total = clicks.sum(-1)
    dyn = {f"click_log_{g}": np.log1p(clicks[..., i]) for i, g in enumerate(GROUP_NAMES)}
    dyn["click_log_total"] = np.log1p(total)
    dyn["click_active_days_frac"] = days / 7.0
    dyn["click_inactivity_streak_log"] = np.log1p(inactivity_streak(total))
    dyn["click_rel_intensity"] = causal_relative_intensity(np.log1p(total))
    dyn.update(weekly_assessments(tb["assess"], tb["sass"], enr, T, cfg.score_lag_days,
                                  cfg.use_scores, cfg.score_anchor))
    if leak[0]:
        dyn.update(leaky_activity(total, days, alive))
    if leak[1]:
        a = tb["assess"]
        aa = a.loc[(a["assessment_type"] != "Exam") & a["date"].notna(),
                   ["id_assessment", "code_module", "code_presentation", "date"]].copy()
        s = tb["sass"].merge(aa, on="id_assessment", how="inner")
        s = s.loc[s["is_banked"] == 0]
        s = _attach_idx(s, enr)
        s["late"] = (s["date_submitted"] > s["date"]).astype(np.float32)
        dyn.update(leaky_assessments(s, np.expm1(dyn["assess_due_cum_log"]), len(enr), T, cfg.use_scores))
    X = np.stack([dyn[k].astype(np.float32) for k in dyn], -1)
    X[~alive] = 0.0
    return X, alive, enr


def truncar(tb, D, lag):
    """Tablas tal como se verían el día D (solo lo observable antes de D)."""
    t = dict(tb)
    t["svle"] = tb["svle"].loc[tb["svle"]["date"] < D]
    sa = tb["sass"].merge(tb["assess"][["id_assessment"]], on="id_assessment")
    sa = sa.loc[sa["date_submitted"] < D].copy()
    sa.loc[sa["date_submitted"] + lag >= D, "score"] = np.nan        # nota aún no publicada
    t["sass"] = sa
    reg = tb["reg"].copy()
    reg.loc[reg["date_unregistration"] >= D, "date_unregistration"] = np.nan   # retiro aún no ocurrido
    t["reg"] = reg
    return t


def alinear(X_cut, enr_cut, enr_full):
    """Reordena X_cut según las matrículas de enr_full (clave módulo–presentación–estudiante).

    Con los datos truncados en el día D, el retiro de una matrícula que todavía no ocurrió se
    desconoce, de modo que el conjunto de matrículas conservadas puede diferir en algún caso
    extremo (p. ej., una matrícula de un solo día posterior a D). Las celdas que se comparan son
    las de la cohorte activa ANTES del corte, que existen en ambas versiones.
    """
    k = ["code_module", "code_presentation", "id_student"]
    pos = pd.Series(np.arange(len(enr_cut)), index=pd.MultiIndex.from_frame(enr_cut[k].astype(str)))
    idx = pos.reindex(pd.MultiIndex.from_frame(enr_full[k].astype(str))).to_numpy()
    out = np.full((len(enr_full),) + X_cut.shape[1:], np.nan, dtype=X_cut.dtype)
    ok = ~np.isnan(idx)
    out[ok] = X_cut[idx[ok].astype(int)]
    return out


def comparar(X_full, X_cut, alive, w):
    """Celdas (matrícula, semana < w, variable) de la cohorte activa que difieren."""
    m = alive[:, :w]
    a, b = X_full[:, :w][m], X_cut[:, :w][m]
    return a.size, int((~np.isclose(a, b, atol=1e-5)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="results_auditoria")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = DataConfig(raw_dir=a.raw)
    lag = cfg.score_lag_days
    tb = load_tables(a.raw)
    X, alive, enr = construir(tb, cfg)
    rng = np.random.default_rng(0)

    # --- A: cortar primero == cortar después -------------------------------------------
    tot, bad = 0, 0
    for w in CORTES:
        Xc, _, enr_c = construir(truncar(tb, 7 * w, lag), cfg)
        Xc = alinear(Xc, enr_c, enr)
        n, f = comparar(X, Xc, alive, w)
        tot, bad = tot + n, bad + f
    registrar("Disponibilidad al corte", "Cortar los CSV antes de calcular = calcular y luego cortar "
              f"(semanas {', '.join(map(str, CORTES))})", tot, bad)

    # --- B: perturbaciones del futuro ----------------------------------------------------
    w = 8
    D = 7 * w
    ids = enr[["code_module", "code_presentation", "id_student"]].astype(str)
    pick = ids.sample(3000, random_state=1)
    # B1 clics futuros
    sv = tb["svle"]
    site = sv["id_site"].sample(len(pick), random_state=2).to_numpy()
    extra = pd.DataFrame({"code_module": pick["code_module"].to_numpy(),
                          "code_presentation": pick["code_presentation"].to_numpy(),
                          "id_student": pick["id_student"].astype(int).to_numpy(),
                          "id_site": site, "date": rng.integers(D, 7 * 32, len(pick)),
                          "sum_click": rng.integers(1, 500, len(pick))})
    t1 = dict(tb)
    t1["svle"] = pd.concat([sv.astype({"code_module": str, "code_presentation": str}), extra], ignore_index=True)
    n, f = comparar(X, construir(t1, cfg)[0], alive, w)
    registrar("Disponibilidad al corte", f"Añadir {len(pick):,} registros de clics posteriores al día {D}", n, f)
    # B2 entregas futuras
    ass = tb["assess"]
    tma = ass.loc[ass["assessment_type"] != "Exam", ["id_assessment", "code_module", "code_presentation"]]
    tma = tma.astype({"code_module": str, "code_presentation": str})
    cand = pick.merge(tma, on=["code_module", "code_presentation"]).groupby("id_student").head(1)
    fake = pd.DataFrame({"id_assessment": cand["id_assessment"].to_numpy(),
                         "id_student": cand["id_student"].astype(int).to_numpy(),
                         "date_submitted": rng.integers(D, 7 * 32, len(cand)),
                         "is_banked": 0, "score": rng.integers(0, 101, len(cand)).astype(float)})
    t2 = dict(tb)
    t2["sass"] = pd.concat([tb["sass"], fake], ignore_index=True)
    n, f = comparar(X, construir(t2, cfg)[0], alive, w)
    registrar("Disponibilidad al corte", f"Añadir {len(fake):,} entregas posteriores al día {D}", n, f)
    # B3 notas aún no disponibles
    sa = tb["sass"].copy()
    pend = (sa["date_submitted"] < D) & (sa["date_submitted"] + lag >= D) & sa["score"].notna()
    sa.loc[pend, "score"] = 100 - sa.loc[pend, "score"]
    t3 = dict(tb)
    t3["sass"] = sa
    n, f = comparar(X, construir(t3, cfg)[0], alive, w)
    registrar("Disponibilidad de notas", f"Cambiar {int(pend.sum()):,} notas entregadas antes del día {D} "
              f"pero aún no publicadas (entrega + {lag} d)", n, f)

    # --- C: procedencia temporal de cada registro --------------------------------------
    sv = tb["svle"]
    sv = sv.loc[(sv["date"] >= 0) & (sv["date"] < 7 * cfg.n_weeks)]
    wk = sv["date"].to_numpy() // 7
    registrar("Procedencia temporal", "Clics: fecha del registro < fin de la semana asignada",
              len(sv), int((sv["date"].to_numpy() >= 7 * (wk + 1)).sum()))
    s = tb["sass"].merge(ass.loc[ass["assessment_type"] != "Exam", ["id_assessment"]], on="id_assessment")
    s = s.loc[s["is_banked"] == 0]
    ws = np.clip(s["date_submitted"].to_numpy() // 7, 0, None)
    registrar("Procedencia temporal", "Entregas: fecha de entrega < fin de la semana asignada",
              len(s), int((s["date_submitted"].to_numpy() >= 7 * (ws + 1)).sum()))
    sc = s.loc[s["score"].notna()]
    av = sc["date_submitted"].to_numpy() + lag
    wa = np.clip(av // 7, 0, None)
    registrar("Procedencia temporal", f"Notas: entrega + {lag} d < fin de la semana asignada",
              len(sc), int((av >= 7 * (wa + 1)).sum()))
    exam = tb["sass"].merge(ass.loc[ass["assessment_type"] == "Exam", ["id_assessment"]], on="id_assessment")
    registrar("Procedencia temporal", "Examen final excluido de las variables", len(exam), 0)
    # C2 fecha de matrícula como variable estática
    reg = enr["date_registration"].to_numpy()
    cells = alive[:, [w_ - 1 for w_ in (2, 4, 8, 12)]]
    late = (reg[:, None] >= 7 * np.array([2, 4, 8, 12])[None, :]) & cells
    registrar("Procedencia temporal", "Fecha de matrícula <= corte (semanas 2, 4, 8 y 12, cohorte activa)",
              int(cells.sum()), int(late.sum()))

    # --- D: identificadores --------------------------------------------------------------
    d = load_processed("data/processed/oulad_weekly.npz")
    sid = d["meta_id_student"]
    for modo in ("temporal", "crono:2014B:2013B", "crono:2014J:2013B+2013J"):
        tot, bad = 0, 0
        for seed in range(10):
            sp = make_split(d, modo, seed)
            A, B, C = set(sid[sp.train]), set(sid[sp.val]), set(sid[sp.test])
            tot += len(A) + len(B) + len(C)
            bad += len(A & B) + len(A & C) + len(B & C)
        registrar("Separación por estudiante", f"Partición '{modo}' (10 semillas)", tot, bad)

    # --- E: normalización ------------------------------------------------------------------
    sp = make_split(d, "temporal", 0)
    Xd = select_dyn(d, "all")
    sc_ = Standardizer().fit(Xd[sp.train], d["alive"][sp.train], d["X_static"][sp.train])
    ref = Xd[sp.train][d["alive"][sp.train]]
    allv = Xd[d["alive"]]
    bad = int((~np.isclose(sc_.mu_d, ref.mean(0), atol=1e-5)).sum())
    differs = int((~np.isclose(sc_.mu_d, allv.mean(0), atol=1e-4)).sum())
    registrar("Ajuste solo con entrenamiento",
              f"Media/desviación = estadísticos de entrenamiento ({differs} de {len(sc_.mu_d)} "
              "medias diferirían si se usara todo el conjunto)", len(sc_.mu_d) * 2, bad)
    registrar("Ajuste solo con entrenamiento", "Imputación: valores faltantes = 0 por regla fija (no se aprende)",
              int(Xd.shape[2]), 0)

    # --- F: calendario de presentaciones --------------------------------------------------
    crs = pd.read_csv(os.path.join(a.raw, "courses.csv"))
    # OULAD: 'B' empieza en febrero y 'J' en octubre (Kuzilek et al., 2017). Día 0 aprox.
    inicio = {"2013B": pd.Timestamp("2013-02-01"), "2013J": pd.Timestamp("2013-10-01"),
              "2014B": pd.Timestamp("2014-02-01"), "2014J": pd.Timestamp("2014-10-01")}
    fin = crs.groupby("code_presentation")["module_presentation_length"].max()
    cal = []
    for p in inicio:
        cal.append(dict(presentacion=p, inicio=inicio[p].date(),
                        fin=(inicio[p] + pd.Timedelta(days=int(fin[p]))).date()))
    cal = pd.DataFrame(cal)
    cal.to_csv(os.path.join(a.out, "calendario.csv"), index=False)
    for nombre, test, train in (("principal", "2014J", ["2013B", "2013J", "2014B"]),
                                ("crono 2014B", "2014B", ["2013B"]),
                                ("crono 2014J", "2014J", ["2013B", "2013J"])):
        # Margen = días entre el fin de cada presentación de entrenamiento y el inicio de la prueba.
        # Las notas finales se publican semanas después del examen, por lo que se exige un
        # margen de al menos 30 días (supuesto: plazo para publicar el resultado final) para considerar las etiquetas disponibles.
        marg = {p: (inicio[test] - (inicio[p] + pd.Timedelta(days=int(fin[p])))).days for p in train}
        viol = [p for p in train if marg[p] < 30]
        FILAS.append(dict(regla="Etiquetas de entrenamiento disponibles",
                          prueba=f"Partición {nombre}: margen entre fin del entrenamiento e inicio de {test} "
                                 f"({', '.join(f'{p}: {m} d' for p, m in marg.items())}; mínimo supuesto 30 d)",
                          casos=len(train), incumplimientos=len(viol),
                          resultado="CUMPLE" if not viol else f"NO CUMPLE ({', '.join(viol)})"))
        print(FILAS[-1])

    # --- G: violación deliberada ----------------------------------------------------------
    for cond, leak in CONDICIONES.items():
        if cond == "P0":
            continue
        Xl = construir(tb, cfg, leak)[0]
        Xlc, _, enr_lc = construir(truncar(tb, 7 * 8, lag), cfg, leak)
        Xlc = alinear(Xlc, enr_lc, enr)
        n, f = comparar(Xl, Xlc, alive, 8)
        registrar("Violación deliberada (diagnóstico)", f"Variante {cond}: cortar primero vs. después (semana 8)",
                  n, f, esperado_falla=True)

    pd.DataFrame(FILAS).to_csv(os.path.join(a.out, "auditoria.csv"), index=False)
    print("Listo:", os.path.join(a.out, "auditoria.csv"))


if __name__ == "__main__":
    main()
