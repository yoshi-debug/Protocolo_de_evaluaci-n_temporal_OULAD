"""
build_fuga.py — Construye los 4 conjuntos del experimento factorial de fuga (P0–P3).
===================================================================================

    python scripts/build_fuga.py --raw data/raw --out-dir data/processed

Lee los CSV UNA sola vez y guarda:
    fuga_P0.npz   protocolo completo  (debe ser idéntico a oulad_weekly.npz: se comprueba)
    fuga_P1.npz   fuga de actividad
    fuga_P2.npz   fuga de evaluaciones
    fuga_P3.npz   ambas fugas
Las cuatro variantes comparten cohorte, etiquetas, máscara alive, variables estáticas,
nombres y dimensión de variables. Solo cambia el intervalo de algunos agregados.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cmh.config import DataConfig  # noqa: E402
from cmh.features import alive_mask, causal_relative_intensity, inactivity_streak  # noqa: E402
from cmh.fuga import ACT_LEAK, ASS_LEAK, CONDICIONES, leaky_activity, leaky_assessments  # noqa: E402
from cmh.preprocess import (GROUP_NAMES, _attach_idx, build_enrollments, load_tables,  # noqa: E402
                            save_dataset, static_features, weekly_assessments, weekly_clicks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out-dir", default="data/processed")
    a = ap.parse_args()
    cfg = DataConfig(raw_dir=a.raw)
    T = cfg.n_weeks
    tb = load_tables(cfg.raw_dir)
    enr = build_enrollments(tb["info"], tb["reg"], T)
    alive = alive_mask(enr["date_unregistration"].to_numpy(), T,
                       enr["date_registration"].to_numpy())
    N = len(enr)

    clicks, days, pre_log = weekly_clicks(tb["svle"], tb["vle"], enr, T)
    total = clicks.sum(-1)
    log_total = np.log1p(total)
    dyn = {f"click_log_{g}": np.log1p(clicks[..., i]) for i, g in enumerate(GROUP_NAMES)}
    dyn["click_log_total"] = log_total
    dyn["click_active_days_frac"] = days / 7.0
    dyn["click_inactivity_streak_log"] = np.log1p(inactivity_streak(total))
    dyn["click_rel_intensity"] = causal_relative_intensity(log_total)
    dyn.update(weekly_assessments(tb["assess"], tb["sass"], enr, T, cfg.score_lag_days,
                                  cfg.use_scores, cfg.score_anchor))

    # --- insumos para las versiones con fuga ---
    leak_act = leaky_activity(total, days, alive)
    ass = tb["assess"]
    aa = ass.loc[(ass["assessment_type"] != "Exam") & ass["date"].notna(),
                 ["id_assessment", "code_module", "code_presentation", "date"]].copy()
    aa["code_module"], aa["code_presentation"] = aa["code_module"].astype(str), aa["code_presentation"].astype(str)
    s = tb["sass"].merge(aa, on="id_assessment", how="inner")
    s = s.loc[s["is_banked"] == 0]
    s = _attach_idx(s, enr)
    s["late"] = (s["date_submitted"] > s["date"]).astype(np.float32)
    due_cum = np.expm1(dyn["assess_due_cum_log"])
    leak_ass = leaky_assessments(s, due_cum, N, T, cfg.use_scores)

    X_static, static_names = static_features(enr, pre_log, cfg.include_module_onehot)
    names = list(dyn)
    ref = np.load(os.path.join(a.out_dir, "oulad_weekly.npz"))
    for cond, (fa, fe) in CONDICIONES.items():
        dd = dict(dyn)
        if fa:
            dd.update(leak_act)
        if fe:
            dd.update(leak_ass)
        X = np.stack([dd[k].astype(np.float32) for k in names], axis=-1)
        X[~alive] = 0.0
        out = dict(X_dyn=X, X_static=X_static, alive=alive, y=enr["y"].to_numpy(np.int8),
                   dyn_names=np.array(names, dtype=str), static_names=np.array(static_names, dtype=str),
                   meta_code_module=enr["code_module"].astype(str).to_numpy(),
                   meta_code_presentation=enr["code_presentation"].astype(str).to_numpy(),
                   meta_id_student=enr["id_student"].to_numpy(),
                   meta_final_result=enr["final_result"].astype(str).to_numpy())
        # Comprobaciones de diseño
        assert out["X_dyn"].shape == ref["X_dyn"].shape
        assert list(out["dyn_names"]) == list(ref["dyn_names"])
        cambiadas = [n for i, n in enumerate(names) if not np.allclose(X[..., i], ref["X_dyn"][..., i])]
        print(f"{cond}: variables modificadas respecto del protocolo = {cambiadas}")
        if cond == "P0":
            assert np.array_equal(X, ref["X_dyn"]), "P0 debe ser idéntico al conjunto principal"
        else:
            esperadas = (ACT_LEAK if fa else []) + (ASS_LEAK if fe else [])
            assert set(cambiadas) <= set(esperadas), cambiadas
        save_dataset(out, os.path.join(a.out_dir, f"fuga_{cond}.npz"))


if __name__ == "__main__":
    main()
