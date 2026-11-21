"""
make_synthetic_oulad.py — Genera CSV FALSOS con el mismo esquema que OULAD.
==========================================================================

Sirve SOLO para probar que el pipeline corre de punta a punta sin errores de
forma (shape) ni NaN. Los números que salgan con estos datos NO son resultados
de la tesis y nunca deben reportarse como tales.

    python scripts/make_synthetic_oulad.py --out data/synthetic --n 600
"""
import argparse
import os

import numpy as np
import pandas as pd

TYPES = ["homepage", "oucontent", "resource", "url", "forumng", "quiz", "subpage", "ouwiki"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n", type=int, default=600, help="estudiantes por presentación")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)

    pres_list = [(m, p) for m in ("AAA", "BBB") for p in ("2013J", "2014B", "2014J")]
    info, reg, svle, vle, assess, sass = [], [], [], [], [], []
    site_id, assess_id, stu_id = 1000, 1, 100000
    for m, p in pres_list:
        L = 240
        sites = []
        for t in TYPES:
            for _ in range(3):
                vle.append(dict(id_site=site_id, code_module=m, code_presentation=p,
                                activity_type=t, week_from=np.nan, week_to=np.nan))
                sites.append(site_id)
                site_id += 1
        sites = np.array(sites)
        deadlines = [20, 55, 90, 125, 160, 200]
        ids_a = []
        for dl in deadlines:
            assess.append(dict(code_module=m, code_presentation=p, id_assessment=assess_id,
                               assessment_type="TMA", date=dl, weight=15.0))
            ids_a.append(assess_id)
            assess_id += 1
        assess.append(dict(code_module=m, code_presentation=p, id_assessment=assess_id,
                           assessment_type="Exam", date=np.nan, weight=100.0))
        assess_id += 1

        for _ in range(a.n):
            e = rng.normal()                                          # compromiso latente
            risk = rng.random() < 1 / (1 + np.exp(1.2 * e + 0.1))
            withdrawn = risk and rng.random() < 0.55
            unreg = float(rng.integers(5, 200)) if withdrawn else np.nan
            res = ("Withdrawn" if withdrawn else "Fail") if risk else \
                ("Distinction" if rng.random() < 0.2 else "Pass")
            info.append(dict(code_module=m, code_presentation=p, id_student=stu_id,
                             gender=rng.choice(["M", "F"]),
                             region=rng.choice(["Scotland", "Wales", "London Region"]),
                             highest_education=rng.choice(["A Level or Equivalent",
                                                           "HE Qualification",
                                                           "Lower Than A Level"]),
                             imd_band=rng.choice(["0-10%", "10-20", "50-60%", "?"]),
                             age_band=rng.choice(["0-35", "35-55", "55<="]),
                             num_of_prev_attempts=int(rng.integers(0, 3)),
                             studied_credits=int(rng.choice([30, 60, 120])),
                             disability=rng.choice(["N", "Y"]), final_result=res))
            reg.append(dict(code_module=m, code_presentation=p, id_student=stu_id,
                            date_registration=float(-rng.integers(1, 120)),
                            date_unregistration=unreg))
            days = np.arange(-10, L)
            decline = (days / L) * (2.0 if risk else 0.0)
            pa = 1 / (1 + np.exp(-(0.3 + 0.8 * e - decline)))
            active = rng.random(len(days)) < pa * 0.5
            if withdrawn:
                active &= days < unreg
            for d_ in days[active]:
                k = rng.integers(1, 3)
                for s in rng.choice(sites, k, replace=False):
                    svle.append((m, p, stu_id, s, d_, int(rng.poisson(3) + 1)))
            for aid, dl in zip(ids_a, deadlines):
                if withdrawn and dl > unreg:
                    continue
                if rng.random() < 1 / (1 + np.exp(-(1.0 + e))):
                    ds = dl + int(rng.integers(-5, 6))
                    sass.append(dict(id_assessment=aid, id_student=stu_id, date_submitted=ds,
                                     is_banked=0,
                                     score=float(np.clip(65 + 15 * e + rng.normal(0, 10), 0, 100))))
            stu_id += 1

    pd.DataFrame(info).to_csv(os.path.join(a.out, "studentInfo.csv"), index=False)
    pd.DataFrame(reg).to_csv(os.path.join(a.out, "studentRegistration.csv"), index=False)
    pd.DataFrame(vle).to_csv(os.path.join(a.out, "vle.csv"), index=False)
    pd.DataFrame(assess).to_csv(os.path.join(a.out, "assessments.csv"), index=False)
    pd.DataFrame(sass).to_csv(os.path.join(a.out, "studentAssessment.csv"), index=False)
    pd.DataFrame(svle, columns=["code_module", "code_presentation", "id_student", "id_site",
                                "date", "sum_click"]).to_csv(
        os.path.join(a.out, "studentVle.csv"), index=False)
    print(f"Datos sintéticos en {a.out}: {len(info)} matrículas, {len(svle)} filas VLE")


if __name__ == "__main__":
    main()
