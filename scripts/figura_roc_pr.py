"""Figura didáctica de las curvas ROC y precisión–exhaustividad (CMH, semana 8, 2014J)."""
import glob, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
out = sys.argv[1] if len(sys.argv) > 1 else "tesis/latex/figuras/fig_roc_pr.pdf"
fs = sorted(glob.glob("results_v5/temporal/preds/cmh_transformer_s*.npz"))   # comparación principal (máscara corregida)
z = [np.load(f) for f in fs]
w = 8
al = z[0]["alive"][:, w - 1]; y = z[0]["y"][al]
p = np.mean([q["prob"][al, w - 1] for q in z], 0)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
fpr, tpr, _ = roc_curve(y, p)
axs[0].plot(fpr, tpr, color="#2A78D6", lw=2, label=f"CMH-Transformer (AUC = {roc_auc_score(y, p):.3f})")
axs[0].fill_between(fpr, tpr, color="#2A78D6", alpha=0.12)
axs[0].plot([0, 1], [0, 1], "--", color="#888888", lw=1, label="Azar (AUC = 0.5)")
axs[0].set_xlabel("Tasa de falsos positivos (FPR)"); axs[0].set_ylabel("Tasa de verdaderos positivos (TPR)")
axs[0].set_title("(a) Curva ROC"); axs[0].legend(frameon=False, loc="lower right")
pr, rc, _ = precision_recall_curve(y, p)
axs[1].plot(rc, pr, color="#E0A100", lw=2, label=f"CMH-Transformer (AP = {average_precision_score(y, p):.3f})")
axs[1].fill_between(rc, pr, color="#E0A100", alpha=0.12)
axs[1].axhline(y.mean(), ls="--", color="#888888", lw=1, label=f"Azar = prevalencia ({y.mean():.3f})")
axs[1].set_xlabel("Exhaustividad (recall)"); axs[1].set_ylabel("Precisión")
axs[1].set_ylim(0, 1.02); axs[1].set_title("(b) Curva precisión–exhaustividad"); axs[1].legend(frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig(out, bbox_inches="tight")
print(out, len(fs), round(roc_auc_score(y, p), 3), round(average_precision_score(y, p), 3), round(y.mean(), 3), int(al.sum()))
