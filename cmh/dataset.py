"""
dataset.py — Carga, selección de características, particiones y normalización.
==============================================================================

Tres esquemas de partición (todos "student-disjoint": un mismo id_student nunca
aparece en dos particiones a la vez, para que el modelo no memorice personas):

    random    estratificado por etiqueta (el esquema habitual, optimista)
    temporal  test = presentación 2014J; train/val = presentaciones anteriores
              -> simula desplegar el modelo en un semestre futuro (realista)
    module    test = un módulo completo (leave-one-module-out) -> transferencia entre cursos

La normalización (media/desv.) se AJUSTA SOLO CON TRAIN y solo sobre semanas
válidas (alive). Ajustarla con todo el dataset sería otra forma de fuga.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split

# Conjuntos de características con nombre, para ablaciones reproducibles.
FEATURE_SETS = {
    # Réplica exacta de los 3 canales del borrador "SAKT Modificado"
    "sakt3": ["click_log_total", "click_rel_intensity", "click_inactivity_streak_log"],
    "clicks": "click_",                      # prefijo: todas las de clics
    "clicks+assess": ("click_", "assess_"),
    "all": ("click_", "assess_"),
    # Control del supuesto de 14 días: sin las variables derivadas de NOTAS
    # (se conservan clics y entregas, cuya fecha sí es conocida).
    "sin_notas": ["click_log_homepage", "click_log_content", "click_log_forum", "click_log_quiz",
                  "click_log_other", "click_log_total", "click_active_days_frac",
                  "click_inactivity_streak_log", "click_rel_intensity", "assess_due_cum_log",
                  "assess_sub_cum_log", "assess_frac_submitted", "assess_late_frac"],
}


def load_processed(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def select_dyn(d: dict, feature_set: str) -> np.ndarray:
    names = list(d["dyn_names"])
    spec = FEATURE_SETS[feature_set]
    if isinstance(spec, list):
        cols = [names.index(c) for c in spec]
    else:
        prefixes = (spec,) if isinstance(spec, str) else spec
        cols = [i for i, n in enumerate(names) if n.startswith(prefixes)]
    return d["X_dyn"][:, :, cols]


@dataclass
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def _student_level_split(ids, y, idx_pool, frac, seed):
    """Separa una fracción de ESTUDIANTES (no filas) de idx_pool, estratificando por etiqueta."""
    sub_ids, sub_y = ids[idx_pool], y[idx_pool]
    uniq, inv = np.unique(sub_ids, return_inverse=True)
    stu_y = np.zeros(len(uniq), dtype=np.int64)
    np.maximum.at(stu_y, inv, sub_y.astype(np.int64))      # en riesgo si lo estuvo en alguna matrícula
    a, b = train_test_split(np.arange(len(uniq)), test_size=frac, stratify=stu_y,
                            random_state=seed)
    b_set = np.zeros(len(uniq), bool)
    b_set[b] = True
    in_b = b_set[inv]
    return idx_pool[~in_b], idx_pool[in_b]


def make_split(d: dict, mode: str, seed: int, val_frac=0.15, test_frac=0.15,
               test_module: str = None) -> Split:
    ids, y = d["meta_id_student"], d["y"]
    all_idx = np.arange(len(y))
    if mode == "random":
        rest, test = _student_level_split(ids, y, all_idx, test_frac, seed)
    elif mode == "temporal":
        is_test = d["meta_code_presentation"] == "2014J"
        test = all_idx[is_test]
        rest = all_idx[~is_test]
        rest = rest[~np.isin(ids[rest], ids[test])]          # student-disjoint estricto
    elif mode == "anual":
        # Protocolo "año anterior -> año siguiente" (Hlosta et al. 2017; KG digital twin 2026):
        # entrena con las presentaciones de 2013 y prueba con todas las de 2014.
        is_test = np.char.startswith(d["meta_code_presentation"].astype(str), "2014")
        test = all_idx[is_test]
        rest = all_idx[~is_test]
        rest = rest[~np.isin(ids[rest], ids[test])]
    elif mode.startswith("crono:"):
        # Validación cronológica estricta: "crono:<prueba>:<ent1>+<ent2>".
        # Solo se entrena con presentaciones TERMINADAS antes de que empiece la de prueba,
        # y se prueba solo en módulos que tienen alguna presentación previa en entrenamiento.
        _, p_test, p_train = mode.split(":")
        p_train = p_train.split("+")
        pres, mods = d["meta_code_presentation"], d["meta_code_module"]
        pool = all_idx[np.isin(pres, p_train)]
        is_test = (pres == p_test) & np.isin(mods, np.unique(mods[pool]))
        test = all_idx[is_test]
        rest = pool[~np.isin(ids[pool], ids[test])]
    elif mode == "module":
        assert test_module is not None, "mode='module' requiere test_module"
        is_test = d["meta_code_module"] == test_module
        test = all_idx[is_test]
        rest = all_idx[~is_test]
        rest = rest[~np.isin(ids[rest], ids[test])]
    else:
        raise ValueError(mode)
    train, val = _student_level_split(ids, y, rest, val_frac / (1 - test_frac), seed + 1000)
    return Split(train, val, test)


class Standardizer:
    """z-score por característica, ajustado solo en (train, semanas alive)."""

    def fit(self, X_dyn, alive, X_static):
        v = X_dyn[alive]                                     # [n_validos, F]
        self.mu_d, self.sd_d = v.mean(0), v.std(0) + 1e-6
        self.mu_s, self.sd_s = X_static.mean(0), X_static.std(0) + 1e-6
        return self

    def transform(self, X_dyn, alive, X_static):
        Xd = (X_dyn - self.mu_d) / self.sd_d
        Xd[~alive] = 0.0                                     # padding después del retiro
        Xs = (X_static - self.mu_s) / self.sd_s
        return Xd.astype(np.float32), Xs.astype(np.float32)


def prepare_arrays(d: dict, split: Split, feature_set: str = "all"):
    """Devuelve dict {'train'|'val'|'test': (X_dyn, X_static, alive, y)} ya normalizado."""
    Xd_all = select_dyn(d, feature_set)
    Xs_all, alive, y = d["X_static"], d["alive"], d["y"]
    tr = split.train
    sc = Standardizer().fit(Xd_all[tr], alive[tr], Xs_all[tr])
    out = {}
    for name, idx in (("train", split.train), ("val", split.val), ("test", split.test)):
        Xd, Xs = sc.transform(Xd_all[idx].copy(), alive[idx], Xs_all[idx])
        out[name] = (Xd, Xs, alive[idx].copy(), y[idx].astype(np.float32))
    return out
