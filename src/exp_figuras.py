"""Figuras dos experimentos para o relatorio e os slides.

- results/exp/fig_cv_f1.png: F1 na validacao cruzada (media e IC 95% corrigido)
  dos 10 modelos, ResNet-18 x ViT-B/16 lado a lado por classificador.
- results/exp/fig_mapas_3.png: mapas de 3 videos (acerto e dois erros da
  ResNet), sem o video com rosto em close.
"""
import re
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
EXP = RAIZ / "results" / "exp"
COR = {"resnet18": "#2F6DA3", "vit_b_16": "#C2551F"}  # validadas para daltonismo
NOME_EXT = {"resnet18": "ResNet-18 (CNN)", "vit_b_16": "ViT-B/16 (atenção)"}
NOME_CLF = {"logistica": "Regressão logística", "random_forest": "Random Forest", "lstm": "LSTM",
            "gru": "GRU", "transformer": "Transformer temporal"}
TINTA, SUAVE, FUNDO = "#1C2433", "#5E6878", "#F7F6F2"


def fig_cv():
    r = pd.read_csv(EXP / "cv_violencia_resumo.csv")
    ic = r.f1_ic95.str.extract(r"\[([\d.]+); ([\d.]+)\]").astype(float)
    r["lo"], r["hi"] = ic[0], ic[1]
    fig, ax = plt.subplots(figsize=(9, 5.0), facecolor=FUNDO)
    ax.set_facecolor(FUNDO)
    clfs = list(NOME_CLF)
    for j, e in enumerate(["resnet18", "vit_b_16"]):
        for i, c in enumerate(clfs):
            row = r[(r.extrator == e) & (r.classificador == c)].iloc[0]
            y = len(clfs) - 1 - i + (0.17 if j == 0 else -0.17)
            ax.plot([row.lo, row.hi], [y, y], color=COR[e], lw=2.2, solid_capstyle="round")
            ax.plot(row.f1, y, "o", ms=8, color=COR[e], mec=FUNDO, mew=2,
                    label=NOME_EXT[e] if i == 0 else None)
            ax.text(row.hi + 0.0015, y, f"{row.f1:.3f}", va="center", fontsize=9, color=TINTA)
    ax.set_yticks(range(len(clfs)))
    ax.set_yticklabels([NOME_CLF[c] for c in clfs[::-1]], fontsize=10, color=TINTA)
    ax.set_xlim(0.92, 1.0)
    ax.set_xlabel("F1 na validação cruzada (média de 15 dobras, IC 95% corrigido)", fontsize=9.5, color=SUAVE)
    ax.axvline(0.80, color=SUAVE, lw=0)
    ax.grid(axis="x", color="#D9D6CE", lw=0.8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", colors=SUAVE, labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=9.5)
    ax.set_title("A ViT fica à frente com os 5 classificadores, mas os intervalos se sobrepõem",
                 loc="left", fontsize=11.5, color=TINTA, pad=10)
    fig.tight_layout()
    fig.savefig(EXP / "fig_cv_f1.png", dpi=150, facecolor=FUNDO)
    plt.close(fig)


def fig_mapas():
    pecas = [cv2.imread(str(EXP / "mapas" / f"mapas_{v}.png"))
             for v in ("Violence_V_1", "Violence_V_408", "NonViolence_NV_20")]
    w = max(p.shape[1] for p in pecas)
    pecas = [cv2.copyMakeBorder(p, 0, 0, 0, w - p.shape[1], cv2.BORDER_CONSTANT, value=(242, 246, 247))
             for p in pecas]
    cv2.imwrite(str(EXP / "fig_mapas_3.png"), np.vstack(pecas))


if __name__ == "__main__":
    fig_cv()
    fig_mapas()
    print("ok")
