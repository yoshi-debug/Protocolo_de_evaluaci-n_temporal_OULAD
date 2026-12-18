"""
config.py — Configuración central del experimento.
=====================================================

Todas las decisiones experimentales viven aquí (y no "escondidas" en el código),
para que la sección de Metodología de la tesis pueda citarlas una a una.

Convención de tiempo (IMPORTANTE para evitar fuga temporal):
    - El día 0 es el inicio oficial del módulo en OULAD.
    - La semana w (0-indexada) cubre los días [7w, 7w+7).
    - "Predecir en la semana w" significa: al FINAL de la semana w, usando solo
      eventos con fecha < 7(w+1).
"""
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"                  # carpeta con los CSV originales de OULAD
    out_path: str = "data/processed/oulad_weekly.npz"
    n_weeks: int = 32                          # horizonte T (semanas)
    # Las calificaciones de OULAD no traen fecha de publicación. Para no usar una
    # nota que el docente todavía no ha publicado, asumimos que una nota se conoce
    # `score_lag_days` días después de la entrega (supuesto conservador, documentarlo).
    score_lag_days: int = 14
    # 'entrega': nota visible en date_submitted + lag (versión principal de la tesis)
    # 'limite' : nota visible en max(date_submitted, fecha límite) + lag (norma de la OU:
    #            los TMA se devuelven 10 días hábiles después de la fecha límite)
    score_anchor: str = "entrega"
    use_scores: bool = True
    include_module_onehot: bool = True         # poner False en validación leave-one-module-out


@dataclass
class ModelConfig:
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    dropout: float = 0.2
    use_week_embedding: bool = True            # embedding aprendido de "semana del curso"
    use_static: bool = True                    # demografía + matrícula (conocidas en la semana 0)
    rnn_hidden: int = 64                       # para LSTM / GRU


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4                 # AdamW (decaimiento desacoplado)
    epochs: int = 40
    batch_size: int = 128
    patience: int = 6                          # early stopping sobre AUC media de validación
    grad_clip: float = 1.0
    loss_mode: str = "multi_horizon"           # "multi_horizon" | "last_step"
    num_threads: int = 0                       # 0 = lo que decida PyTorch


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    # Semanas de corte en las que se reportan métricas (1-indexadas para el lector:
    # "semana 4" = final de la cuarta semana = índice 3).
    eval_weeks: Tuple[int, ...] = (2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32)
    seeds: Tuple[int, ...] = tuple(range(10))  # >= 6 semillas: con 5, Wilcoxon nunca da p < 0.05
    val_frac: float = 0.15
    test_frac: float = 0.15
