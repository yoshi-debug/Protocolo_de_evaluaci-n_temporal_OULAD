"""
preprocess.py — De los CSV crudos de OULAD a tensores semanales sin fuga temporal.
=================================================================================

Entrada (carpeta raw_dir, nombres oficiales de OULAD):
    studentInfo.csv, studentRegistration.csv, studentVle.csv, vle.csv,
    assessments.csv, studentAssessment.csv

Salida (.npz):
    X_dyn     float32 [N, T, F_dyn]   características semanales (SIN normalizar)
    X_static  float32 [N, F_static]   características conocidas en la semana 0
    alive     bool    [N, T]          aún matriculado al final de la semana w
    y         int8    [N]             1 = en riesgo (Withdrawn o Fail), 0 = Pass/Distinction
    dyn_names, static_names           nombres de columnas (para ablaciones por familia)
    meta_*                            code_module, code_presentation, id_student

Nota sobre la etiqueta: la clase POSITIVA es "en riesgo", porque es la clase que
una alerta temprana quiere detectar (recall, PR-AUC y F1 se interpretan sobre ella).
"""
import json
import os

import numpy as np
import pandas as pd

from .config import DataConfig
from .features import (alive_mask, causal_relative_intensity, cumulative,
                       inactivity_streak)

# Agrupamos los ~20 activity_type de OULAD en 5 familias interpretables.
ACTIVITY_GROUPS = {
    "homepage": ["homepage"],
    "content": ["oucontent", "resource", "url", "page", "subpage", "glossary",
                "dualpane", "folder", "htmlactivity", "repeatactivity", "sharedsubpage"],
    "forum": ["forumng", "ouwiki", "oucollaborate", "ouelluminate"],
    "quiz": ["quiz", "externalquiz", "questionnaire"],
}
GROUP_NAMES = list(ACTIVITY_GROUPS) + ["other"]
TYPE2GROUP = {t: g for g, ts in ACTIVITY_GROUPS.items() for t in ts}

KEY = ["code_module", "code_presentation", "id_student"]


def _read(raw_dir, name, **kw):
    path = os.path.join(raw_dir, name)
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path += ".gz"                          # también acepta los CSV comprimidos (studentVle.csv.gz)
    df = pd.read_csv(path, na_values=["?", ""], **kw)
    return df


def load_tables(raw_dir: str) -> dict:
    print(f"[preprocess] leyendo CSV desde {raw_dir} ...")
    t = {
        "info": _read(raw_dir, "studentInfo.csv"),
        "reg": _read(raw_dir, "studentRegistration.csv"),
        "vle": _read(raw_dir, "vle.csv", usecols=["id_site", "activity_type"]),
        "assess": _read(raw_dir, "assessments.csv"),
        "sass": _read(raw_dir, "studentAssessment.csv"),
        # studentVle tiene ~10.6 M filas: tipos compactos para ahorrar RAM.
        "svle": _read(raw_dir, "studentVle.csv",
                      dtype={"id_student": "int32", "id_site": "int32",
                             "date": "int16", "sum_click": "int32",
                             "code_module": "category", "code_presentation": "category"}),
    }
    return t


def build_enrollments(info: pd.DataFrame, reg: pd.DataFrame, n_weeks: int) -> pd.DataFrame:
    """Une demografía + matrícula, define la etiqueta y descarta matrículas sin semanas válidas."""
    enr = info.merge(reg, on=KEY, how="left")
    enr["y"] = enr["final_result"].isin(["Withdrawn", "Fail"]).astype(np.int8)
    alive = alive_mask(enr["date_unregistration"].to_numpy(), n_weeks,
                       enr["date_registration"].to_numpy())
    keep = alive.any(axis=1)          # sin ninguna semana activa (retiro antes del día 7 o matrícula de un solo día)
    n_drop = int((~keep).sum())
    enr = enr.loc[keep].reset_index(drop=True)
    enr["idx"] = np.arange(len(enr), dtype=np.int64)
    print(f"[preprocess] matrículas: {len(enr)} (descartadas {n_drop} sin ninguna semana activa)")
    return enr


def _attach_idx(df: pd.DataFrame, enr: pd.DataFrame) -> pd.DataFrame:
    keys = enr[KEY + ["idx"]].copy()
    for c in ("code_module", "code_presentation"):
        keys[c] = keys[c].astype(str)
        df[c] = df[c].astype(str)
    return df.merge(keys, on=KEY, how="inner")


def weekly_clicks(svle, vle, enr, T):
    """
    Devuelve:
        clicks   [N, T, G]  clics por familia de actividad y semana
        days     [N, T]     días distintos con actividad en la semana
        pre_log  [N]        log(1 + clics antes del inicio del curso)  -> característica estática
    """
    N, G = len(enr), len(GROUP_NAMES)
    s = svle.merge(vle, on="id_site", how="left")
    s["g"] = s["activity_type"].map(TYPE2GROUP).fillna("other").map(
        {g: i for i, g in enumerate(GROUP_NAMES)}).astype(np.int64)
    s = _attach_idx(s, enr)

    # Clics previos al inicio (fecha negativa): se conocen en la semana 0 -> estáticos.
    pre = s.loc[s["date"] < 0].groupby("idx")["sum_click"].sum()
    pre_log = np.zeros(N, dtype=np.float32)
    pre_log[pre.index.to_numpy()] = np.log1p(pre.to_numpy())

    s = s.loc[(s["date"] >= 0) & (s["date"] < 7 * T)].copy()
    s["week"] = (s["date"] // 7).astype(np.int64)

    agg = s.groupby(["idx", "week", "g"])["sum_click"].sum().reset_index()
    clicks = np.zeros((N, T, G), dtype=np.float32)
    np.add.at(clicks, (agg["idx"].to_numpy(), agg["week"].to_numpy(), agg["g"].to_numpy()),
              agg["sum_click"].to_numpy().astype(np.float32))

    d = s[["idx", "date", "week"]].drop_duplicates(["idx", "date"])
    dd = d.groupby(["idx", "week"]).size().reset_index(name="n")
    days = np.zeros((N, T), dtype=np.float32)
    days[dd["idx"].to_numpy(), dd["week"].to_numpy()] = dd["n"].to_numpy()
    return clicks, days, pre_log


def weekly_assessments(assess, sass, enr, T, score_lag_days, use_scores, score_anchor="entrega"):
    """
    Características de evaluaciones continuas (TMA/CMA). El examen final se EXCLUYE
    porque ocurre al final del curso y su nota prácticamente define la etiqueta.

    Todas se acumulan causalmente hasta el final de la semana w:
        due_cum     evaluaciones con fecha límite ya vencida (calendario público -> legal)
        sub_cum     evaluaciones entregadas
        late_cum    entregas tardías
        score_*     notas YA PUBLICADAS (entrega + score_lag_days < fin de semana)
    """
    N = len(enr)
    a = assess.loc[(assess["assessment_type"] != "Exam") & assess["date"].notna(),
                   ["id_assessment", "code_module", "code_presentation", "date"]].copy()
    a["code_module"] = a["code_module"].astype(str)
    a["code_presentation"] = a["code_presentation"].astype(str)

    # --- Calendario: cuántas fechas límite han vencido al final de cada semana ---
    week_end = 7 * (np.arange(T) + 1)
    due_by_pres = {}
    for (m, p), g in a.groupby(["code_module", "code_presentation"]):
        due_by_pres[(m, p)] = (g["date"].to_numpy()[:, None] < week_end[None, :]).sum(0)
    due_cum = np.zeros((N, T), dtype=np.float32)
    mods = enr["code_module"].astype(str).to_numpy()
    pres = enr["code_presentation"].astype(str).to_numpy()
    for i in range(N):
        v = due_by_pres.get((mods[i], pres[i]))
        if v is not None:
            due_cum[i] = v

    # --- Entregas del estudiante ---
    s = sass.merge(a, on="id_assessment", how="inner")          # inner => quita exámenes
    s = s.loc[s["is_banked"] == 0]                               # 'banked' = de un intento previo
    s = _attach_idx(s, enr)
    s["wk_sub"] = np.clip(s["date_submitted"] // 7, 0, None).astype(np.int64)
    s["late"] = (s["date_submitted"] > s["date"]).astype(np.float32)

    sub_w = np.zeros((N, T), dtype=np.float32)
    late_w = np.zeros((N, T), dtype=np.float32)
    m = s["wk_sub"] < T
    np.add.at(sub_w, (s.loc[m, "idx"].to_numpy(), s.loc[m, "wk_sub"].to_numpy()), 1.0)
    np.add.at(late_w, (s.loc[m, "idx"].to_numpy(), s.loc[m, "wk_sub"].to_numpy()),
              s.loc[m, "late"].to_numpy())

    score_sum = np.zeros((N, T), dtype=np.float32)
    score_cnt = np.zeros((N, T), dtype=np.float32)
    if use_scores:
        sc = s.loc[s["score"].notna()].copy()
        base = sc["date_submitted"]
        if score_anchor == "limite":                       # la OU devuelve la nota tras la fecha límite
            base = np.maximum(sc["date_submitted"], sc["date"].fillna(sc["date_submitted"]))
        sc["wk_av"] = ((base + score_lag_days) // 7).clip(lower=0).astype(np.int64)
        sc = sc.loc[sc["wk_av"] < T]
        np.add.at(score_sum, (sc["idx"].to_numpy(), sc["wk_av"].to_numpy()),
                  sc["score"].to_numpy().astype(np.float32))
        np.add.at(score_cnt, (sc["idx"].to_numpy(), sc["wk_av"].to_numpy()), 1.0)

    sub_cum, late_cum = cumulative(sub_w), cumulative(late_w)
    ssum, scnt = cumulative(score_sum), cumulative(score_cnt)
    feats = {
        "assess_due_cum_log": np.log1p(due_cum),
        "assess_sub_cum_log": np.log1p(sub_cum),
        "assess_frac_submitted": np.clip(sub_cum / np.maximum(due_cum, 1.0), 0.0, 1.0),
        "assess_late_frac": late_cum / np.maximum(sub_cum, 1.0),
    }
    if use_scores:
        feats["assess_mean_score"] = (ssum / np.maximum(scnt, 1.0)) / 100.0
        feats["assess_has_score"] = (scnt > 0).astype(np.float32)
    return feats


def static_features(enr: pd.DataFrame, pre_log: np.ndarray, include_module: bool):
    cats = ["gender", "region", "highest_education", "imd_band", "age_band", "disability"]
    if include_module:
        cats.append("code_module")
    df = enr[cats].astype(str).fillna("missing")
    onehot = pd.get_dummies(df, prefix=cats, dtype=np.float32)
    num = pd.DataFrame({
        "num_prev_attempts": enr["num_of_prev_attempts"].astype(np.float32),
        "studied_credits_log": np.log1p(enr["studied_credits"].astype(np.float32)),
        "date_registration": enr["date_registration"].fillna(0).astype(np.float32),
        "date_registration_missing": enr["date_registration"].isna().astype(np.float32),
        "pre_course_clicks_log": pre_log,
    })
    st = pd.concat([num, onehot], axis=1)
    return st.to_numpy(np.float32), ["static_" + c for c in st.columns]


def build_dataset(cfg: DataConfig) -> dict:
    T = cfg.n_weeks
    tb = load_tables(cfg.raw_dir)
    enr = build_enrollments(tb["info"], tb["reg"], T)
    alive = alive_mask(enr["date_unregistration"].to_numpy(), T,
                       enr["date_registration"].to_numpy())

    print("[preprocess] agregando clics semanales ...")
    clicks, days, pre_log = weekly_clicks(tb["svle"], tb["vle"], enr, T)
    total = clicks.sum(-1)                                   # [N,T]
    log_total = np.log1p(total)

    dyn = {f"click_log_{g}": np.log1p(clicks[..., i]) for i, g in enumerate(GROUP_NAMES)}
    dyn["click_log_total"] = log_total
    dyn["click_active_days_frac"] = days / 7.0
    dyn["click_inactivity_streak_log"] = np.log1p(inactivity_streak(total))
    dyn["click_rel_intensity"] = causal_relative_intensity(log_total)

    print("[preprocess] características de evaluaciones ...")
    dyn.update(weekly_assessments(tb["assess"], tb["sass"], enr, T,
                                  cfg.score_lag_days, cfg.use_scores, cfg.score_anchor))

    dyn_names = list(dyn)
    X_dyn = np.stack([dyn[k].astype(np.float32) for k in dyn_names], axis=-1)   # [N,T,F]
    X_dyn[~alive] = 0.0                                      # nada después del retiro

    X_static, static_names = static_features(enr, pre_log, cfg.include_module_onehot)
    out = dict(
        X_dyn=X_dyn, X_static=X_static, alive=alive, y=enr["y"].to_numpy(np.int8),
        dyn_names=np.array(dyn_names, dtype=str), static_names=np.array(static_names, dtype=str),
        meta_code_module=enr["code_module"].astype(str).to_numpy(),
        meta_code_presentation=enr["code_presentation"].astype(str).to_numpy(),
        meta_id_student=enr["id_student"].to_numpy(),
        meta_final_result=enr["final_result"].astype(str).to_numpy(),
        meta_date_registration=enr["date_registration"].to_numpy(np.float64),
        meta_date_unregistration=enr["date_unregistration"].to_numpy(np.float64),
    )
    return out


def save_dataset(d: dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # Texto como unicode de ancho fijo (no 'object') para poder cargar con allow_pickle=False.
    d = {k: (v.astype(str) if v.dtype == object else v) for k, v in d.items()}
    np.savez_compressed(path, **d)
    N, T, F = d["X_dyn"].shape
    summary = {
        "N": int(N), "T": int(T), "F_dyn": int(F), "F_static": int(d["X_static"].shape[1]),
        "pct_en_riesgo": float(d["y"].mean()),
        "pct_alive_por_semana": [round(float(v), 4) for v in d["alive"].mean(0)],
        "dyn_names": d["dyn_names"].tolist(),
    }
    with open(path.replace(".npz", "_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[preprocess] guardado {path}: N={N}, T={T}, F_dyn={F}, "
          f"F_static={summary['F_static']}, en riesgo={summary['pct_en_riesgo']:.3f}")
